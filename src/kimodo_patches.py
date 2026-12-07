"""Runtime patches for upstream Kimodo bugs when running inside the container."""

from __future__ import annotations

import functools

_PATCHED = False


def _patch_end_effector_constraint_device() -> None:
    """Ensure EndEffectorConstraintSet index tensors match frame_indices.device.

    Upstream EndEffectorConstraintSet.__init__ creates self.pos_indices and
    self.rot_indices on CPU without a device argument, which causes a device
    mismatch when crop_move() constructs a new constraint from GPU tensors
    (e.g. during multi_prompt=True generation).
    """
    from kimodo.constraints import EndEffectorConstraintSet

    orig_init = EndEffectorConstraintSet.__init__

    @functools.wraps(orig_init)
    def _init_with_device(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        target_device = self.frame_indices.device
        if self.pos_indices.device != target_device:
            self.pos_indices = self.pos_indices.to(target_device)
        if self.rot_indices.device != target_device:
            self.rot_indices = self.rot_indices.to(target_device)

    EndEffectorConstraintSet.__init__ = _init_with_device


def _patch_short_clip_smooth_root() -> None:
    """Avoid singular LU factorization for short clips (<= 4 frames) in smooth_root.

    When N <= 2 (and not looping, pos_weight == 0), the second-order
    acceleration matrix A is zero, making M = 0 and splu(M) fail with
    'Factor is exactly singular'. Additionally, smooth_signal subsamples
    with stepsize >= 2, turning 3- and 4-frame clips into <= 2-frame
    subproblems.
    """
    import numpy as np
    import scipy.sparse as sparse
    from scipy.sparse.linalg import splu

    import kimodo.motion_rep.smooth_root as smooth_root

    orig_smoother_init = smooth_root.TrajectorySmoother.__init__
    orig_smooth_signal = smooth_root.smooth_signal

    @functools.wraps(orig_smoother_init)
    def _smoother_init(
        self,
        margins,
        pos_weight=0.0,
        loop=False,
        admm_iters=100,
        alpha_overrelax=1.0,
        circle_project=False,
    ):
        if len(margins) <= 2 and not loop and pos_weight == 0.0:
            self.pos_weight = pos_weight
            self.admm_iters = admm_iters
            self.alpha_overrelax = alpha_overrelax
            self.circle_project = circle_project
            self.margin_vals = margins
            self.admm_stepsize = 1.0
            self.system_lu = splu(sparse.eye(len(margins), format="csc"))
            return
        orig_smoother_init(
            self,
            margins,
            pos_weight=pos_weight,
            loop=loop,
            admm_iters=admm_iters,
            alpha_overrelax=alpha_overrelax,
            circle_project=circle_project,
        )

    @functools.wraps(orig_smooth_signal)
    def _smooth_signal(
        x,
        margins,
        pos_weight=0,
        alpha_overrelax=1.8,
        admm_iters=500,
        circle_project=False,
    ):
        if len(x) <= 2:
            if circle_project:
                return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1.0e-6)
            return x.copy()
        if len(x) < 5:
            x_smoothed = x.copy()
            x_smoothed[:] = x.mean(axis=0, keepdims=True)
            smoother = smooth_root.TrajectorySmoother(
                margins=margins,
                pos_weight=pos_weight,
                alpha_overrelax=alpha_overrelax,
                admm_iters=admm_iters,
                circle_project=circle_project,
            )
            return smoother.smooth(x, x_smoothed)
        return orig_smooth_signal(
            x,
            margins,
            pos_weight=pos_weight,
            alpha_overrelax=alpha_overrelax,
            admm_iters=admm_iters,
            circle_project=circle_project,
        )

    smooth_root.TrajectorySmoother.__init__ = _smoother_init
    smooth_root.smooth_signal = _smooth_signal


def _patch_empty_constraint_crops() -> None:
    """Make constraint sets with no frames contribute nothing to conditioning.

    In multi_prompt=True generation every constraint is crop_move()d into each
    segment's frame window. A segment that holds none of a constraint's frames
    gets an empty set, whose update_constraints() appends zero-length tensors;
    ConditionWriters.write_frames() then fails with "cannot reshape tensor of
    0 elements into shape [0, -1]". An empty set constrains nothing, so skip it.
    """
    from kimodo.constraints import (
        EndEffectorConstraintSet,
        FullBodyConstraintSet,
        Root2DConstraintSet,
    )

    # Subclasses (Left/Right Hand/Foot) inherit EndEffectorConstraintSet's method.
    for cls in (Root2DConstraintSet, FullBodyConstraintSet, EndEffectorConstraintSet):
        orig_update = cls.update_constraints

        def _make(orig):
            @functools.wraps(orig)
            def _update_constraints(self, data_dict, index_dict):
                if len(self.frame_indices) == 0:
                    return
                orig(self, data_dict, index_dict)

            return _update_constraints

        cls.update_constraints = _make(orig_update)


def _patch_single_frame_velocity() -> None:
    """Return zero velocity for 1-frame motions in compute_vel_xyz.

    Upstream pads the [B, T-1, J, 3] finite differences with velocity[:, 0],
    which raises IndexError when T == 1 (num_frames=1 requests). A single frame
    has no motion, so its velocity is zero. The function is imported by name into
    several modules, so every reference is rebound.
    """
    import importlib
    import sys

    import torch

    import kimodo.motion_rep.feature_utils as feature_utils

    orig = feature_utils.compute_vel_xyz

    @functools.wraps(orig)
    def _compute_vel_xyz(positions, fps, lengths=None):
        # positions: [..., T, J, 3]
        if isinstance(positions, torch.Tensor) and positions.ndim >= 3 and positions.shape[-3] == 1:
            return torch.zeros_like(positions)
        return orig(positions, fps, lengths=lengths)

    for name in (
        "kimodo.motion_rep.reps.base",
        "kimodo.motion_rep.reps.kimodo_motionrep",
        "kimodo.motion_rep.reps.tmr_motionrep",
        "kimodo.motion_rep.reps.ardy_motionrep",
        "kimodo.exports.motion_io",
        "kimodo.metrics.foot_skate",
    ):
        try:
            importlib.import_module(name)
        except ImportError:
            continue
    for module in list(sys.modules.values()):
        if getattr(module, "compute_vel_xyz", None) is orig:
            module.compute_vel_xyz = _compute_vel_xyz


def _patch_llm2vec_from_pretrained() -> None:
    """Fix LLM2Vec loading under transformers 5.1+ and xpu_cuda_shim tensor factory patches.

    1. Suspend xpu_cuda_shim tensor factory patches during model load so
       transformers' meta-device buffer materialization does not leave
       rotary_emb.inv_freq as uninitialized heap garbage / NaNs.
    2. When base_model_name_or_path is a PEFT adapter repo (e.g.
       LLM2Vec-Meta-Llama-3-8B-Instruct-mntp), load the underlying base model
       directly into LlamaBiModel/etc. and apply PeftModel.from_pretrained()
       explicitly instead of relying on transformers' auto-PEFT loader, which
       drops base_model.model.layers.* LoRA weights in transformers 5.1.0.
    """
    import json
    import os

    from huggingface_hub import hf_hub_download
    from peft import PeftModel
    from transformers import AutoConfig, AutoTokenizer

    from kimodo.model.llm2vec.llm2vec import LLM2Vec
    from xpu_cuda_shim import suspend_tensor_factory_patches

    orig_from_pretrained = LLM2Vec.from_pretrained.__func__

    def _read_repo_json(repo_or_dir: str, filename: str, cache_dir: str | None) -> dict | None:
        local_path = os.path.join(repo_or_dir, filename)
        if os.path.isfile(local_path):
            with open(local_path, "r") as f:
                return json.load(f)
        try:
            downloaded = hf_hub_download(repo_or_dir, filename, cache_dir=cache_dir)
        except Exception:
            return None
        with open(downloaded, "r") as f:
            return json.load(f)

    def _from_pretrained(
        cls,
        base_model_name_or_path,
        peft_model_name_or_path=None,
        merge_peft=False,
        enable_bidirectional=True,
        **kwargs,
    ):
        with suspend_tensor_factory_patches():
            cache_dir = kwargs.get("cache_dir")
            adapter_cfg = _read_repo_json(base_model_name_or_path, "adapter_config.json", cache_dir)
            underlying_base = adapter_cfg.get("base_model_name_or_path") if adapter_cfg else None

            if underlying_base:
                keys = ["pooling_mode", "max_length", "doc_max_length", "skip_instruction"]
                encoder_args = {key: kwargs.pop(key, None) for key in keys if kwargs.get(key) is not None}

                tokenizer = AutoTokenizer.from_pretrained(base_model_name_or_path, cache_dir=cache_dir)
                tokenizer.pad_token = tokenizer.eos_token
                tokenizer.padding_side = "left"

                config = kwargs.pop("config", None) or AutoConfig.from_pretrained(
                    base_model_name_or_path, cache_dir=cache_dir
                )
                model_class = cls._get_model_class(
                    config.__class__.__name__, enable_bidirectional=enable_bidirectional
                )
                model = model_class.from_pretrained(underlying_base, config=config, **kwargs)
                model.config._name_or_path = underlying_base

                model = PeftModel.from_pretrained(model, base_model_name_or_path)
                model = model.merge_and_unload()

                if peft_model_name_or_path is not None:
                    model = PeftModel.from_pretrained(model, peft_model_name_or_path)
                    if merge_peft:
                        model = model.merge_and_unload()

                l2v_config = {}
                config_addr = (
                    peft_model_name_or_path if peft_model_name_or_path is not None else base_model_name_or_path
                )
                loaded_l2v_cfg = _read_repo_json(config_addr, "llm2vec_config.json", cache_dir)
                if loaded_l2v_cfg:
                    l2v_config.update(loaded_l2v_cfg)
                for key, value in encoder_args.items():
                    l2v_config[key] = value

                instance = cls(model=model, tokenizer=tokenizer, **l2v_config)
            else:
                instance = orig_from_pretrained(
                    cls,
                    base_model_name_or_path,
                    peft_model_name_or_path=peft_model_name_or_path,
                    merge_peft=merge_peft,
                    enable_bidirectional=enable_bidirectional,
                    **kwargs,
                )

        for name, buf in instance.model.named_buffers():
            if buf.is_floating_point() and (buf.isnan().any() or buf.isinf().any()):
                raise RuntimeError(f"LLM2Vec buffer '{name}' contains NaN/Inf after load")

        return instance

    LLM2Vec.from_pretrained = classmethod(_from_pretrained)


def install_kimodo_patches() -> None:
    """Install all runtime patches for upstream Kimodo bugs (idempotent)."""
    global _PATCHED
    if _PATCHED:
        return
    _patch_end_effector_constraint_device()
    _patch_short_clip_smooth_root()
    _patch_empty_constraint_crops()
    _patch_single_frame_velocity()
    _patch_llm2vec_from_pretrained()
    _PATCHED = True
