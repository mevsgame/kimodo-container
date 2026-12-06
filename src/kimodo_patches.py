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


def install_kimodo_patches() -> None:
    """Install all runtime patches for upstream Kimodo bugs (idempotent)."""
    global _PATCHED
    if _PATCHED:
        return
    _patch_end_effector_constraint_device()
    _patch_short_clip_smooth_root()
    _patch_empty_constraint_crops()
    _patch_single_frame_velocity()
    _PATCHED = True
