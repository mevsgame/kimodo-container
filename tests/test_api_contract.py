"""Contract tests for kimodo-container's motion-api/v1 FastAPI server.

Runs completely offline without GPU or Kimodo weights by stubbing the Kimodo
runtime modules and injecting a deterministic fake model into api_server._STATE.
"""

from __future__ import annotations

import io
import os
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"


# ---------------------------------------------------------------------------
# Lightweight stubs so api_server.py can be imported without GPU / Kimodo
# ---------------------------------------------------------------------------

class _FakeTensor:
    """Minimal tensor wrapper used only when PyTorch is not installed on host."""

    def __init__(self, data: Any, dtype: Any = None, device: str = "cpu"):
        self._arr = np.asarray(data, dtype=dtype if isinstance(dtype, np.dtype) else None)
        self.device = device

    @property
    def shape(self):
        return self._arr.shape

    def to(self, *args, **kwargs):
        return self

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self) -> np.ndarray:
        return self._arr

    def tolist(self):
        return self._arr.tolist()

    def __getitem__(self, item):
        return _FakeTensor(self._arr[item], device=self.device)


def _install_stubs(tmp_output_dir: Path) -> dict[str, Any]:
    """Install mock kimodo + optional torch stubs into sys.modules before importing api_server."""
    os.environ["KIMODO_OUTPUT_DIR"] = str(tmp_output_dir)
    os.environ["KIMODO_INT8_GPU"] = "0"
    os.environ["TEXT_ENCODER_DEVICE"] = "cpu"

    if str(SRC_DIR) not in sys.path:
        sys.path.insert(0, str(SRC_DIR))

    # Stub torch only if not installed in the host test environment
    if "torch" not in sys.modules:
        try:
            import torch as _real_torch  # noqa: F401
        except ImportError:
            fake_torch = types.ModuleType("torch")
            fake_torch.Tensor = _FakeTensor
            fake_torch.float32 = np.dtype(np.float32)
            fake_torch.long = np.dtype(np.int64)
            fake_torch.device = str
            fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
            fake_torch.from_numpy = lambda arr: _FakeTensor(arr)
            fake_torch.tensor = lambda data, dtype=None, device="cpu": _FakeTensor(data, dtype=dtype, device=device)
            fake_torch.stack = lambda tensors, dim=0: _FakeTensor(
                np.stack([t.numpy() if hasattr(t, "numpy") else np.asarray(t) for t in tensors], axis=dim)
            )
            fake_torch.cos = lambda t: _FakeTensor(np.cos(t.numpy()))
            fake_torch.sin = lambda t: _FakeTensor(np.sin(t.numpy()))
            sys.modules["torch"] = fake_torch

    if "uvicorn" not in sys.modules:
        try:
            import uvicorn as _real_uvicorn  # noqa: F401
        except ImportError:
            fake_uvicorn = types.ModuleType("uvicorn")
            fake_uvicorn.run = lambda *a, **kw: None
            sys.modules["uvicorn"] = fake_uvicorn

    # Stub runtime helper modules that import torchao/transformers/kimodo internals
    fake_shim = types.ModuleType("xpu_cuda_shim")
    fake_shim.install_xpu_cuda_shim = lambda: False
    fake_shim.patch_tensor_factories = lambda: None
    sys.modules["xpu_cuda_shim"] = fake_shim

    fake_patches = types.ModuleType("kimodo_patches")
    fake_patches.install_kimodo_patches = lambda: None
    sys.modules["kimodo_patches"] = fake_patches

    fake_int8 = types.ModuleType("int8_text_encoder")
    fake_int8.DEFAULT_INT8_CACHE_DIR = str(tmp_output_dir / "int8_cache")
    fake_int8._default_accelerator = lambda: "cpu"
    fake_int8.install_int8_text_encoder_patch = lambda *a, **kw: False
    fake_int8.int8_cache_exists = lambda *a, **kw: False
    sys.modules["int8_text_encoder"] = fake_int8

    # Build realistic SOMASkeleton77 and SOMASkeleton30 classes
    class FakeSOMASkeleton77:
        def __init__(self):
            self.nbjoints = 77
            self.root_idx = 0
            self.bone_order_names = ["Hips"] + [f"Joint_{i}" for i in range(1, 77)]
            self.bone_index = {name: i for i, name in enumerate(self.bone_order_names)}
            self.joint_parents = np.array([-1] + [i - 1 for i in range(1, 77)], dtype=np.int64)
            self.neutral_joints = types.SimpleNamespace(device="cpu")

        def to(self, _device):
            return self

        def fk(self, local_rot_mats, root_positions):
            arr = local_rot_mats.numpy() if hasattr(local_rot_mats, "numpy") else np.asarray(local_rot_mats)
            n_frames = arr.shape[0]
            global_pos = np.zeros((n_frames, self.nbjoints, 3), dtype=np.float32)
            global_rots = np.broadcast_to(np.eye(3, dtype=np.float32), (n_frames, self.nbjoints, 3, 3)).copy()
            return global_rots, global_pos, None

    FakeSOMASkeleton77.__name__ = "SOMASkeleton77"

    class FakeSOMASkeleton30:
        def __init__(self):
            self.nbjoints = 30
            self.root_idx = 0
            self.bone_order_names = ["Hips", "LeftHand", "RightHand", "LeftFoot", "RightFoot"] + [
                f"Body_{i}" for i in range(5, 30)
            ]
            self.bone_index = {name: i for i, name in enumerate(self.bone_order_names)}
            self.joint_parents = np.array([-1] + [i - 1 for i in range(1, 30)], dtype=np.int64)
            self.neutral_joints = types.SimpleNamespace(device="cpu")
            self.somaskel77 = FakeSOMASkeleton77()

        def to(self, _device):
            return self

        def fk(self, local_rot_mats, root_positions):
            arr = local_rot_mats.numpy() if hasattr(local_rot_mats, "numpy") else np.asarray(local_rot_mats)
            n_frames = arr.shape[0]
            global_pos = np.zeros((n_frames, self.nbjoints, 3), dtype=np.float32)
            global_rots = np.broadcast_to(np.eye(3, dtype=np.float32), (n_frames, self.nbjoints, 3, 3)).copy()
            return global_rots, global_pos, None

    FakeSOMASkeleton30.__name__ = "SOMASkeleton30"

    class _BaseConstraint:
        def __init__(self, skeleton, **kwargs):
            self.skeleton = skeleton
            self.kwargs = kwargs

        def to(self, _device):
            return self

        @classmethod
        def from_dict(cls, skeleton, dico):
            return cls(skeleton, **dico)

    class _LeftHandConstraint(_BaseConstraint):
        joint_names = ["LeftHand"]

    class _RightHandConstraint(_BaseConstraint):
        joint_names = ["RightHand"]

    class _LeftFootConstraint(_BaseConstraint):
        joint_names = ["LeftFoot"]

    class _RightFootConstraint(_BaseConstraint):
        joint_names = ["RightFoot"]

    bvh_calls: list[dict[str, Any]] = []

    def _fake_save_motion_bvh(path, local_rot_mats, root_positions, skeleton=None, fps=30.0, standard_tpose=False):
        bvh_calls.append(
            {
                "path": str(path),
                "fps": fps,
                "standard_tpose": standard_tpose,
                "num_joints": getattr(skeleton, "nbjoints", None),
            }
        )
        Path(path).write_text("HIERARCHY\nROOT Hips\n{\n}\nMOTION\nFrames: 1\nFrame Time: 0.033333\n0 0 0\n")

    def _fake_save_kimodo_npz(path, motion_dict):
        np.savez(path, **{k: np.asarray(v) for k, v in motion_dict.items()})

    def _fake_load_kimodo_npz(path):
        with np.load(path, allow_pickle=False) as npz:
            return {k: np.asarray(npz[k]) for k in npz.files}

    # Populate kimodo package hierarchy in sys.modules
    km = types.ModuleType("kimodo")
    km.AVAILABLE_MODELS = ["kimodo-soma-rp-v1.2", "kimodo-smplx-rp", "kimodo-g1-rp"]
    km.DEFAULT_MODEL = "kimodo-soma-rp-v1.2"
    km.load_model = lambda *a, **kw: (None, "Kimodo-SOMA-RP-v1.2")

    km_constraints = types.ModuleType("kimodo.constraints")
    km_constraints.Root2DConstraintSet = _BaseConstraint
    km_constraints.FullBodyConstraintSet = _BaseConstraint
    km_constraints.EndEffectorConstraintSet = _BaseConstraint
    km_constraints.TYPE_TO_CLASS = {
        "root2d": _BaseConstraint,
        "fullbody": _BaseConstraint,
        "left-hand": _LeftHandConstraint,
        "right-hand": _RightHandConstraint,
        "left-foot": _LeftFootConstraint,
        "right-foot": _RightFootConstraint,
        "end-effector": _BaseConstraint,
    }
    km_constraints._convert_constraint_local_rots_to_skeleton = lambda rots, _skel: rots

    km_exports = types.ModuleType("kimodo.exports")
    km_bvh = types.ModuleType("kimodo.exports.bvh")
    km_bvh.save_motion_bvh = _fake_save_motion_bvh
    km_motion_io = types.ModuleType("kimodo.exports.motion_io")
    km_motion_io.save_kimodo_npz = _fake_save_kimodo_npz
    km_motion_io.load_kimodo_npz = _fake_load_kimodo_npz

    km_skeleton = types.ModuleType("kimodo.skeleton")
    km_skeleton.SOMASkeleton30 = FakeSOMASkeleton30
    km_skeleton.global_rots_to_local_rots = lambda rots, _skel: rots

    km_tools = types.ModuleType("kimodo.tools")
    km_tools.seed_everything = lambda _seed: None

    sys.modules["kimodo"] = km
    sys.modules["kimodo.constraints"] = km_constraints
    sys.modules["kimodo.exports"] = km_exports
    sys.modules["kimodo.exports.bvh"] = km_bvh
    sys.modules["kimodo.exports.motion_io"] = km_motion_io
    sys.modules["kimodo.skeleton"] = km_skeleton
    sys.modules["kimodo.tools"] = km_tools

    return {
        "SOMASkeleton30": FakeSOMASkeleton30,
        "SOMASkeleton77": FakeSOMASkeleton77,
        "bvh_calls": bvh_calls,
    }


_BOOTSTRAP_DIR = Path(tempfile.mkdtemp(prefix="kimodo_api_test_boot_"))
_STUBS = _install_stubs(_BOOTSTRAP_DIR)

import api_server  # noqa: E402


class _FakeKimodoModel:
    """Deterministic fake Kimodo model matching real SOMA30 -> SOMA77 output shape + quirks."""

    def __init__(self, skeleton=None, fps: float = 30.0, include_quirks: bool = True):
        self.skeleton = skeleton if skeleton is not None else _STUBS["SOMASkeleton30"]()
        self.fps = fps
        self.include_quirks = include_quirks
        self.calls: list[dict[str, Any]] = []

    def __call__(self, prompts, num_frames, **kwargs):
        self.calls.append({"prompts": prompts, "num_frames": num_frames, "kwargs": kwargs})
        multi_prompt = kwargs.get("multi_prompt", True)
        if multi_prompt:
            total_frames = sum(num_frames) if isinstance(num_frames, list) else int(num_frames)
            batch_size = int(kwargs.get("num_samples", 1))
        else:
            if isinstance(num_frames, list):
                total_frames = max(num_frames)
                batch_size = len(prompts) if isinstance(prompts, list) else int(kwargs.get("num_samples", 1))
            else:
                total_frames = int(num_frames)
                batch_size = int(kwargs.get("num_samples", 1))

        out_sk = self.skeleton.somaskel77 if hasattr(self.skeleton, "somaskel77") else self.skeleton
        j = int(out_sk.nbjoints)

        posed_joints = np.zeros((batch_size, total_frames, j, 3), dtype=np.float32)
        posed_joints[:, :, 0, 1] = 0.95  # root height
        root_positions = posed_joints[:, :, 0, :].copy()
        eye = np.eye(3, dtype=np.float32)
        local_rot_mats = np.broadcast_to(eye, (batch_size, total_frames, j, 3, 3)).copy()
        global_rot_mats = np.broadcast_to(eye, (batch_size, total_frames, j, 3, 3)).copy()
        foot_contacts = np.zeros((batch_size, total_frames, 6), dtype=np.bool_)
        foot_contacts[:, ::2, 0] = True
        smooth_root_pos = root_positions.copy()
        global_root_heading = np.tile(np.array([1.0, 0.0], dtype=np.float32), (batch_size, total_frames, 1))

        result: dict[str, Any] = {
            "posed_joints": posed_joints,
            "root_positions": root_positions,
            "local_rot_mats": local_rot_mats,
            "global_rot_mats": global_rot_mats,
            "foot_contacts": foot_contacts,
            "smooth_root_pos": smooth_root_pos,
            "global_root_heading": global_root_heading,
        }
        if self.include_quirks and j == 77:
            # Reproduce Kimodo SOMA77's 30-joint mismatch bug and an extraneous string array
            result["posed_joints_norootpos"] = np.zeros((batch_size, total_frames, 30, 3), dtype=np.float32)
            result["debug_label"] = np.array(["kimodo_meta"] * batch_size)
        return result


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    out_dir = tmp_path / "outputs"
    poses_dir = out_dir / "poses"
    out_dir.mkdir(parents=True)
    poses_dir.mkdir(parents=True)

    monkeypatch.setattr(api_server, "OUTPUT_DIR", out_dir)
    monkeypatch.setattr(api_server, "POSES_DIR", poses_dir)

    fake_model = _FakeKimodoModel()
    monkeypatch.setitem(api_server._STATE, "model", fake_model)
    monkeypatch.setitem(api_server._STATE, "resolved_model", "Kimodo-SOMA-RP-v1.2")
    monkeypatch.setitem(api_server._STATE, "device", "cpu")
    _STUBS["bvh_calls"].clear()

    client = TestClient(api_server.app)
    return {
        "client": client,
        "model": fake_model,
        "output_dir": out_dir,
        "poses_dir": poses_dir,
        "bvh_calls": _STUBS["bvh_calls"],
    }


def _assert_uniform_headers(resp, expected_frames: int, expected_skeleton: str = "soma_77"):
    assert "x-generation-time-ms" in resp.headers
    assert float(resp.headers["x-generation-time-ms"]) >= 0.0
    assert resp.headers["x-motion-provider"] == "kimodo"
    assert resp.headers["x-motion-model"] == "Kimodo-SOMA-RP-v1.2"
    assert resp.headers["x-motion-fps"] == "30.0"
    assert resp.headers["x-motion-num-frames"] == str(expected_frames)
    assert resp.headers["x-motion-skeleton"] == expected_skeleton


# ---------------------------------------------------------------------------
# /health & /skeleton
# ---------------------------------------------------------------------------

def test_health_ready_contract_and_joint_count_fix(env):
    resp = env["client"].get("/health")
    assert resp.status_code == 200
    body = resp.json()

    assert body["status"] == "ready"
    assert body["api_version"] == "1.0"
    assert body["provider"] == "kimodo"
    assert body["model"] == "Kimodo-SOMA-RP-v1.2"
    assert isinstance(body["available_models"], list)
    assert body["fps"] == 30.0
    # Must match output SOMASkeleton77 (77), NOT model.skeleton.nbjoints (30)!
    assert body["num_joints"] == 77
    assert isinstance(body["int8_text_encoder"], bool)

    caps = body["capabilities"]
    assert caps == {
        "modes": ["text_to_motion", "pose_conditioned"],
        "default_mode": "text_to_motion",
        "formats": ["npz", "links", "json", "bvh"],
        "supports_prompt": True,
        "supports_multi_prompt": True,
        "supports_seed": True,
        "supports_num_samples": True,
        "supports_steps": True,
        "supports_cfg": True,
        "supports_post_processing": True,
        "supports_poses": True,
        "supports_pose_sequence": False,
        "supports_constraints": True,
        "supports_bvh": True,
        "min_frames": 1,
        "max_frames": 450,
        "default_num_frames": 90,
        "default_steps": 50,
        "extra_params": [
            "cfg_type",
            "root_margin",
            "first_heading_angle",
            "multi_prompt",
            "num_transition_frames",
            "bvh_standard_tpose",
            "include_bvh",
        ],
    }


def test_health_loading_and_skeleton_503(env, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(api_server._STATE, "model", None)
    monkeypatch.setitem(api_server._STATE, "resolved_model", None)

    health_resp = env["client"].get("/health")
    assert health_resp.status_code == 200
    health_body = health_resp.json()
    assert health_body["status"] == "loading"
    assert health_body["api_version"] == "1.0"
    assert health_body["provider"] == "kimodo"
    assert isinstance(health_body["model"], str) and len(health_body["model"]) > 0
    assert health_body["fps"] == 30.0
    assert isinstance(health_body["num_joints"], int) and health_body["num_joints"] == 77
    assert "capabilities" in health_body

    skel_resp = env["client"].get("/skeleton")
    assert skel_resp.status_code == 503

    gen_resp = env["client"].post("/generate", json={"prompt": "walk"})
    assert gen_resp.status_code == 503


def test_skeleton_contract_matches_health(env):
    health = env["client"].get("/health").json()
    resp = env["client"].get("/skeleton")
    assert resp.status_code == 200
    body = resp.json()

    assert body["skeleton_name"] == "soma_77"
    assert body["fps"] == 30.0
    assert body["num_joints"] == 77
    assert body["num_joints"] == health["num_joints"]
    assert body["root_idx"] == 0
    assert len(body["joint_names"]) == 77
    assert len(body["joint_parents"]) == 77
    assert body["coordinate_system"] == {
        "up_axis": "pos_y",
        "forward_axis": "pos_z",
        "handedness": "right",
        "units_to_metres": 1.0,
    }
    assert "root2d" in body["constraint_types"]
    assert "left-hand" in body["end_effector_presets"]


def test_skeleton_name_variants():
    class SMPLXSkeleton:
        nbjoints = 22

    class G1Skeleton:
        nbjoints = 34

    assert api_server._resolve_skeleton_name(SMPLXSkeleton(), "kimodo-smplx-rp") == "smplx"
    assert api_server._resolve_skeleton_name(G1Skeleton(), "kimodo-g1-rp") == "unitree_g1"


# ---------------------------------------------------------------------------
# /generate formats, no auto-BVH, headers, canonical NPZ
# ---------------------------------------------------------------------------

def test_generate_default_format_is_npz_canonical_and_no_bvh(env):
    resp = env["client"].post(
        "/generate",
        json={"prompt": "a person walks forward", "num_frames": 45, "seed": 42},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/octet-stream"
    assert 'filename="motion.npz"' in resp.headers["content-disposition"]
    _assert_uniform_headers(resp, expected_frames=45)

    # NEVER auto-generate BVH for format="npz"
    assert len(env["bvh_calls"]) == 0
    assert list(env["output_dir"].glob("*.bvh")) == []

    # Verify canonical strictly-numeric NPZ schema
    with np.load(io.BytesIO(resp.content), allow_pickle=False) as npz:
        keys = set(npz.files)
        assert {"posed_joints", "root_positions", "local_rot_mats", "global_rot_mats", "foot_contacts"} <= keys
        # Mismatched 30-joint posed_joints_norootpos & non-numeric debug_label must be absent
        assert "posed_joints_norootpos" not in keys
        assert "debug_label" not in keys

        for k in npz.files:
            arr = npz[k]
            assert arr.dtype.kind in ("b", "i", "u", "f"), f"Non-numeric array {k}: {arr.dtype}"
            if arr.ndim >= 3:
                assert arr.shape[1] == 77, f"Joint dim mismatch in {k}: {arr.shape}"

        assert npz["posed_joints"].dtype == np.float32
        assert npz["posed_joints"].shape == (45, 77, 3)
        assert npz["root_positions"].dtype == np.float32
        assert npz["root_positions"].shape == (45, 3)
        assert npz["local_rot_mats"].dtype == np.float32
        assert npz["local_rot_mats"].shape == (45, 77, 3, 3)
        assert npz["global_rot_mats"].dtype == np.float32
        assert npz["global_rot_mats"].shape == (45, 77, 3, 3)
        assert npz["foot_contacts"].dtype == np.bool_
        assert npz["foot_contacts"].shape == (45, 6)


def test_generate_links_no_auto_bvh_by_default(env):
    resp = env["client"].post(
        "/generate",
        json={"prompt": "a person jumps", "num_frames": 30, "format": "links", "filename": "jump_clip"},
    )
    assert resp.status_code == 200
    _assert_uniform_headers(resp, expected_frames=30)
    body = resp.json()

    assert body["id"] == "jump_clip"
    assert body["provider"] == "kimodo"
    assert body["model"] == "Kimodo-SOMA-RP-v1.2"
    assert body["fps"] == 30.0
    assert body["num_frames"] == 30
    assert body["local_npz"] == "jump_clip.npz"
    assert body["npz_url"].endswith("/files/jump_clip.npz")
    assert body["bvh_url"] is None
    assert body["local_bvh"] is None

    assert len(env["bvh_calls"]) == 0
    assert (env["output_dir"] / "jump_clip.npz").is_file()
    assert not (env["output_dir"] / "jump_clip.bvh").exists()

    # Verify /files and /files/{filename} serve the saved canonical NPZ
    files_resp = env["client"].get("/files")
    assert files_resp.status_code == 200
    assert files_resp.json()["files"] == ["jump_clip.npz"]

    dl_resp = env["client"].get("/files/jump_clip.npz")
    assert dl_resp.status_code == 200
    with np.load(io.BytesIO(dl_resp.content), allow_pickle=False) as npz:
        assert "posed_joints_norootpos" not in npz.files
        assert npz["posed_joints"].shape == (30, 77, 3)


def test_generate_links_with_explicit_include_bvh(env):
    resp = env["client"].post(
        "/generate",
        json={
            "prompt": "a person waves",
            "num_frames": 24,
            "format": "links",
            "filename": "wave_clip",
            "options": {"include_bvh": True, "bvh_standard_tpose": True},
        },
    )
    assert resp.status_code == 200
    _assert_uniform_headers(resp, expected_frames=24)
    body = resp.json()

    assert body["local_npz"] == "wave_clip.npz"
    assert body["local_bvh"] == "wave_clip.bvh"
    assert body["bvh_url"].endswith("/files/wave_clip.bvh")
    assert len(env["bvh_calls"]) == 1
    assert env["bvh_calls"][0]["standard_tpose"] is True
    assert (env["output_dir"] / "wave_clip.bvh").is_file()

    bvh_dl = env["client"].get("/files/wave_clip.bvh")
    assert bvh_dl.status_code == 200
    assert "HIERARCHY" in bvh_dl.text


def test_generate_links_batched_no_auto_bvh(env):
    resp = env["client"].post(
        "/generate",
        json={"prompt": "a person dances", "num_frames": 20, "num_samples": 2, "format": "links", "filename": "dance"},
    )
    assert resp.status_code == 200
    _assert_uniform_headers(resp, expected_frames=20)
    body = resp.json()
    assert body["provider"] == "kimodo"
    assert body["model"] == "Kimodo-SOMA-RP-v1.2"
    assert body["num_samples"] == 2
    assert len(body["samples"]) == 2
    assert all(s["bvh_url"] is None and s["local_bvh"] is None for s in body["samples"])
    assert len(env["bvh_calls"]) == 0


def test_generate_json_contract_and_no_bvh(env):
    resp = env["client"].post(
        "/generate",
        json={"prompt": "a person sits down", "num_frames": 12, "format": "json"},
    )
    assert resp.status_code == 200
    _assert_uniform_headers(resp, expected_frames=12)
    assert len(env["bvh_calls"]) == 0

    body = resp.json()
    assert body["id"]
    assert body["provider"] == "kimodo"
    assert body["model"] == "Kimodo-SOMA-RP-v1.2"
    assert body["fps"] == 30.0
    assert body["num_frames"] == 12
    assert len(body["joint_names"]) == 77
    assert len(body["joint_parents"]) == 77
    assert len(body["root_positions"]) == 12
    assert len(body["posed_joints"]) == 12
    assert len(body["local_rot_quats_xyzw"]) == 12
    assert len(body["foot_contacts"]) == 12


def test_generate_json_batched_contract(env):
    resp = env["client"].post(
        "/generate",
        json={"prompt": "a person jumps", "num_frames": 10, "num_samples": 2, "format": "json"},
    )
    assert resp.status_code == 200
    _assert_uniform_headers(resp, expected_frames=10)
    assert len(env["bvh_calls"]) == 0
    body = resp.json()
    assert body["id"]
    assert body["provider"] == "kimodo"
    assert body["model"] == "Kimodo-SOMA-RP-v1.2"
    assert body["num_samples"] == 2
    assert len(body["samples"]) == 2
    assert len(body["joint_names"]) == 77


def test_build_json_sample_defensive_fallbacks():
    posed = np.zeros((1, 4, 77, 3), dtype=np.float32)
    posed[0, :, 0, 1] = 1.25
    eye = np.broadcast_to(np.eye(3, dtype=np.float32), (1, 4, 77, 3, 3)).copy()
    output = {
        "posed_joints": posed,
        "local_rot_mats": eye,
        "foot_contacts": np.array([[[0.0, 1.0], [1.0, 0.0], [0.0, 0.0], [1.0, 1.0]]], dtype=np.float32),
    }
    sample = api_server._build_json_sample(output, 0, root_idx=0)
    assert len(sample["root_positions"]) == 4
    assert sample["root_positions"][0] == [0.0, 1.25, 0.0]
    assert sample["foot_contacts"] == [[False, True], [True, False], [False, False], [True, True]]
    assert all(isinstance(v, bool) for row in sample["foot_contacts"] for v in row)


def test_generate_bvh_explicit_format(env):
    resp = env["client"].post(
        "/generate",
        json={"prompt": "a person runs", "num_frames": 15, "format": "bvh"},
    )
    assert resp.status_code == 200
    _assert_uniform_headers(resp, expected_frames=15)
    assert resp.headers["content-type"].startswith("text/plain")
    assert 'filename="motion.bvh"' in resp.headers["content-disposition"]
    assert "HIERARCHY" in resp.text
    assert len(env["bvh_calls"]) == 1
    assert env["bvh_calls"][0]["standard_tpose"] is False


# ---------------------------------------------------------------------------
# Aliases, options dict, modes, and unsupported feature 400s
# ---------------------------------------------------------------------------

def test_generate_aliases_and_options_dict(env):
    # Uniform v1 fields (steps, cfg_scale, options dict)
    resp = env["client"].post(
        "/generate",
        json={
            "mode": "text_to_motion",
            "prompt": "a person walks",
            "num_frames": 30,
            "steps": 25,
            "cfg_scale": [2.0, 2.5],
            "post_processing": False,
            "options": {
                "cfg_type": "separated",
                "root_margin": 0.1,
                "first_heading_angle": 1.5,
                "multi_prompt": False,
                "num_transition_frames": 8,
            },
        },
    )
    assert resp.status_code == 200
    kw = env["model"].calls[-1]["kwargs"]
    assert kw["num_denoising_steps"] == 25
    assert kw["cfg_type"] == "separated"
    assert kw["cfg_weight"] == [2.0, 2.5]
    assert kw["post_processing"] is False
    assert kw["root_margin"] == pytest.approx(0.1)
    assert kw["multi_prompt"] is False
    assert kw["num_transition_frames"] == 8
    assert "first_heading_angle" in kw

    # Legacy top-level Kimodo fields still accepted
    resp2 = env["client"].post(
        "/generate",
        json={
            "prompt": "a person jogs",
            "num_frames": 30,
            "diffusion_steps": 35,
            "cfg_weight": 3.0,
            "cfg_type": "regular",
            "root_margin": 0.2,
        },
    )
    assert resp2.status_code == 200
    kw2 = env["model"].calls[-1]["kwargs"]
    assert kw2["num_denoising_steps"] == 35
    assert kw2["cfg_type"] == "regular"
    assert kw2["cfg_weight"] == 3.0
    assert kw2["root_margin"] == pytest.approx(0.2)


def test_generate_conflicting_aliases_rejected(env):
    r1 = env["client"].post("/generate", json={"prompt": "walk", "steps": 20, "diffusion_steps": 30})
    assert r1.status_code == 400

    r2 = env["client"].post("/generate", json={"prompt": "walk", "cfg_weight": 2.0, "cfg_scale": 3.0})
    assert r2.status_code == 400


def test_generate_unsupported_mode_format_and_pose_sequence(env):
    r_mode = env["client"].post("/generate", json={"mode": "pose_interpolation", "prompt": "walk"})
    assert r_mode.status_code == 400
    assert r_mode.json()["unsupported_feature"] == "mode"
    assert "detail" in r_mode.json()

    r_fmt = env["client"].post("/generate", json={"prompt": "walk", "format": "fbx"})
    assert r_fmt.status_code == 400
    assert r_fmt.json()["unsupported_feature"] == "format"
    assert "detail" in r_fmt.json()

    r_ctx = env["client"].post("/generate", json={"prompt": "walk", "context_poses": ["idle"]})
    assert r_ctx.status_code == 400
    assert r_ctx.json()["unsupported_feature"] == "pose_sequence"

    r_tgt = env["client"].post("/generate", json={"prompt": "walk", "target_poses": ["idle"]})
    assert r_tgt.status_code == 400
    assert r_tgt.json()["unsupported_feature"] == "pose_sequence"


def test_generate_npz_rejects_batch_gt_1(env):
    resp = env["client"].post("/generate", json={"prompt": "walk", "num_samples": 2, "format": "npz"})
    assert resp.status_code == 400


# ---------------------------------------------------------------------------
# /files & /poses + pose_conditioned mode
# ---------------------------------------------------------------------------

def test_files_security_and_404(env):
    assert env["client"].get("/files/does_not_exist.npz").status_code == 404
    assert env["client"].get("/files/..%2Fsecret.npz").status_code in (400, 404)


def test_poses_lifecycle_and_pose_conditioned_generate(env):
    # 1. Generate a clip via format="links" so we have an output .npz
    gen = env["client"].post(
        "/generate",
        json={"prompt": "idle breathing", "num_frames": 10, "format": "links", "filename": "idle_src"},
    )
    assert gen.status_code == 200

    # 2. Save a named pose from output .npz
    save = env["client"].post("/poses", json={"name": "idle_pose", "file": "idle_src.npz", "frame": 0})
    assert save.status_code == 200
    assert save.json()["name"] == "idle_pose"
    assert save.json()["num_joints"] == 77

    # 3. Upload a pose via multipart form
    buf = io.BytesIO()
    np.savez(
        buf,
        local_rot_mats=np.broadcast_to(np.eye(3, dtype=np.float32), (4, 77, 3, 3)).copy(),
        root_positions=np.zeros((4, 3), dtype=np.float32),
    )
    upload = env["client"].post(
        "/poses/upload",
        data={"name": "uploaded_pose", "frame": "-1"},
        files={"file": ("pose.npz", buf.getvalue(), "application/octet-stream")},
    )
    assert upload.status_code == 200
    assert upload.json()["name"] == "uploaded_pose"
    assert upload.json()["num_joints"] == 77

    # 4. List poses
    listed = env["client"].get("/poses")
    assert listed.status_code == 200
    names = [p["name"] for p in listed.json()["poses"]]
    assert names == ["idle_pose", "uploaded_pose"]

    # 5. Generate using mode="pose_conditioned" + start_pose + end_pose
    cond_gen = env["client"].post(
        "/generate",
        json={
            "mode": "pose_conditioned",
            "prompt": "wave right hand",
            "num_frames": 20,
            "start_pose": "idle_pose",
            "end_pose": "uploaded_pose",
        },
    )
    assert cond_gen.status_code == 200
    _assert_uniform_headers(cond_gen, expected_frames=20)
    assert len(env["model"].calls[-1]["kwargs"]["constraint_lst"]) == 1
    assert len(env["bvh_calls"]) == 0

    # 6. Delete pose and verify removal
    deleted = env["client"].delete("/poses/idle_pose")
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": "idle_pose"}
    assert env["client"].delete("/poses/idle_pose").status_code == 404
