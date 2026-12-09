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

    torch_mod = sys.modules["torch"]

    # Build realistic SOMASkeleton77 and SOMASkeleton30 classes
    class FakeSOMASkeleton77:
        def __init__(self):
            self.nbjoints = 77
            self.root_idx = 0
            self.bone_order_names = ["Hips"] + [f"Joint_{i}" for i in range(1, 77)]
            self.bone_index = {name: i for i, name in enumerate(self.bone_order_names)}
            self.joint_parents = np.array([-1] + [i - 1 for i in range(1, 77)], dtype=np.int64)
            nj = np.zeros((77, 3), dtype=np.float32)
            nj[0] = [0.0, 0.95, 0.0]
            self.neutral_joints = torch_mod.tensor(nj, dtype=torch_mod.float32, device="cpu")

        def to(self, _device):
            return self

        def fk(self, local_rot_mats, root_positions):
            arr = local_rot_mats.detach().cpu().numpy() if hasattr(local_rot_mats, "detach") else np.asarray(local_rot_mats, dtype=np.float32)
            rp = root_positions.detach().cpu().numpy() if hasattr(root_positions, "detach") else np.asarray(root_positions, dtype=np.float32)
            nj = self.neutral_joints.detach().cpu().numpy()
            offsets = nj - nj[self.root_idx]
            global_pos = rp[:, None, :] + np.einsum("nij,kj->nki", arr[:, self.root_idx], offsets)
            global_rots = arr.copy()
            return (
                torch_mod.from_numpy(global_rots.astype(np.float32)),
                torch_mod.from_numpy(global_pos.astype(np.float32)),
                None,
            )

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
            nj = np.zeros((30, 3), dtype=np.float32)
            nj[0] = [0.0, 0.95, 0.0]       # Hips
            nj[1] = [-0.45, 1.30, 0.05]    # LeftHand
            nj[2] = [0.45, 1.30, 0.05]     # RightHand
            nj[3] = [-0.12, 0.05, 0.0]     # LeftFoot
            nj[4] = [0.12, 0.05, 0.0]      # RightFoot
            for i in range(5, 30):
                nj[i] = [0.0, 0.50 + 0.02 * i, 0.0]
            self.neutral_joints = torch_mod.tensor(nj, dtype=torch_mod.float32, device="cpu")
            self.somaskel77 = FakeSOMASkeleton77()

        def to(self, _device):
            return self

        def fk(self, local_rot_mats, root_positions):
            arr = local_rot_mats.detach().cpu().numpy() if hasattr(local_rot_mats, "detach") else np.asarray(local_rot_mats, dtype=np.float32)
            rp = root_positions.detach().cpu().numpy() if hasattr(root_positions, "detach") else np.asarray(root_positions, dtype=np.float32)
            nj = self.neutral_joints.detach().cpu().numpy()
            offsets = nj - nj[self.root_idx]
            global_pos = rp[:, None, :] + np.einsum("nij,kj->nki", arr[:, self.root_idx], offsets)
            global_rots = arr.copy()
            return (
                torch_mod.from_numpy(global_rots.astype(np.float32)),
                torch_mod.from_numpy(global_pos.astype(np.float32)),
                None,
            )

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
    def _fake_convert_rots(rots, skel):
        if rots.shape[1] == skel.nbjoints:
            return rots
        if rots.shape[1] == 77 and skel.nbjoints == 30:
            return rots[:, :30]
        raise ValueError(f"Unsupported joint count {rots.shape[1]} for skeleton with {skel.nbjoints} joints.")

    km_constraints._convert_constraint_local_rots_to_skeleton = _fake_convert_rots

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


def test_poses_upload_frame_count(env):
    buf = io.BytesIO()
    n_frames = 6
    lrm = np.broadcast_to(np.eye(3, dtype=np.float32), (n_frames, 77, 3, 3)).copy()
    rp = np.stack([np.array([0.1 * i, 0.95, 0.2 * i], dtype=np.float32) for i in range(n_frames)], axis=0)
    np.savez(buf, local_rot_mats=lrm, root_positions=rp)
    payload_bytes = buf.getvalue()

    # Default frame_count=1 (backward compatible)
    r_default = env["client"].post(
        "/poses/upload",
        data={"name": "slice_default", "frame": "2"},
        files={"file": ("clip.npz", payload_bytes, "application/octet-stream")},
    )
    assert r_default.status_code == 200
    assert r_default.json()["frame_count"] == 1
    with np.load(env["poses_dir"] / "slice_default.npz", allow_pickle=False) as npz:
        assert npz["local_rot_mats"].shape == (1, 77, 3, 3)
        np.testing.assert_allclose(npz["root_positions"][0], rp[2])

    # Explicit multi-frame slice (frame_count=3)
    r_multi = env["client"].post(
        "/poses/upload",
        data={"name": "slice_three", "frame": "1", "frame_count": "3"},
        files={"file": ("clip.npz", payload_bytes, "application/octet-stream")},
    )
    assert r_multi.status_code == 200
    assert r_multi.json()["frame_count"] == 3
    with np.load(env["poses_dir"] / "slice_three.npz", allow_pickle=False) as npz:
        assert npz["local_rot_mats"].shape == (3, 77, 3, 3)
        np.testing.assert_allclose(npz["root_positions"], rp[1:4])

    # Invalid frame_count < 1 -> 400
    r_zero = env["client"].post(
        "/poses/upload",
        data={"name": "slice_bad", "frame": "0", "frame_count": "0"},
        files={"file": ("clip.npz", payload_bytes, "application/octet-stream")},
    )
    assert r_zero.status_code == 400

    # frame_count exceeding remaining frames -> 400
    r_overflow = env["client"].post(
        "/poses/upload",
        data={"name": "slice_overflow", "frame": "4", "frame_count": "3"},
        files={"file": ("clip.npz", payload_bytes, "application/octet-stream")},
    )
    assert r_overflow.status_code == 400


# ---------------------------------------------------------------------------
# Constraints: root2d, fullbody, end-effector (target_position w/ & w/o pose)
# ---------------------------------------------------------------------------

def _upload_test_pose(client: TestClient, name: str, root_xyz: list[float], root_yaw_rad: float = 0.0):
    c, s = float(np.cos(root_yaw_rad)), float(np.sin(root_yaw_rad))
    yaw_mat = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
    lrm = np.broadcast_to(np.eye(3, dtype=np.float32), (1, 77, 3, 3)).copy()
    lrm[0, 0] = yaw_mat
    rp = np.array([root_xyz], dtype=np.float32)
    buf = io.BytesIO()
    np.savez(buf, local_rot_mats=lrm, root_positions=rp)
    resp = client.post(
        "/poses/upload",
        data={"name": name, "frame": "0"},
        files={"file": (f"{name}.npz", buf.getvalue(), "application/octet-stream")},
    )
    assert resp.status_code == 200
    return yaw_mat


def _to_np(val: Any) -> np.ndarray:
    if hasattr(val, "detach"):
        return val.detach().cpu().numpy()
    if hasattr(val, "numpy"):
        return val.numpy()
    return np.asarray(val)


def test_constraint_root2d_trajectory(env):
    resp = env["client"].post(
        "/generate",
        json={
            "mode": "text_to_motion",
            "prompt": "a person walks along a curved path",
            "num_frames": 90,
            "format": "npz",
            "constraints": [
                {
                    "type": "root2d",
                    "frame_indices": [0, 30, 60, -1],
                    "smooth_root_2d": [[0.0, 0.0], [0.5, 1.0], [1.0, 2.0], [1.5, 3.0]],
                    "heading_angles": [0.0, 0.25, 0.5, 0.75],
                }
            ],
        },
    )
    assert resp.status_code == 200
    _assert_uniform_headers(resp, expected_frames=90)
    assert len(env["bvh_calls"]) == 0

    constraints = env["model"].calls[-1]["kwargs"]["constraint_lst"]
    assert len(constraints) == 1
    c = constraints[0]
    np.testing.assert_array_equal(_to_np(c.kwargs["frame_indices"]), [0, 30, 60, 89])
    np.testing.assert_allclose(
        _to_np(c.kwargs["smooth_root_2d"]),
        [[0.0, 0.0], [0.5, 1.0], [1.0, 2.0], [1.5, 3.0]],
        atol=1e-5,
    )
    expected_heading = np.stack(
        [np.cos([0.0, 0.25, 0.5, 0.75]), np.sin([0.0, 0.25, 0.5, 0.75])], axis=-1
    ).astype(np.float32)
    np.testing.assert_allclose(_to_np(c.kwargs["global_root_heading"]), expected_heading, atol=1e-5)


def test_constraint_fullbody_mid_clip_keyframe(env):
    yaw_mat = _upload_test_pose(env["client"], "crouch_pose", [0.4, 0.65, 1.2], root_yaw_rad=0.4)

    resp = env["client"].post(
        "/generate",
        json={
            "mode": "pose_conditioned",
            "prompt": "a person crouches mid-walk",
            "num_frames": 60,
            "format": "npz",
            "constraints": [
                {
                    "type": "fullbody",
                    "keyframes": [
                        {"frame": 30, "pose": "crouch_pose", "smooth_root_2d": [0.4, 1.2]},
                        {"frame": -1, "pose": "crouch_pose"},
                    ],
                }
            ],
        },
    )
    assert resp.status_code == 200
    _assert_uniform_headers(resp, expected_frames=60)

    constraints = env["model"].calls[-1]["kwargs"]["constraint_lst"]
    assert len(constraints) == 1
    c = constraints[0]
    np.testing.assert_array_equal(_to_np(c.kwargs["frame_indices"]), [30, 59])
    gpos = _to_np(c.kwargs["global_joints_positions"])
    grots = _to_np(c.kwargs["global_joints_rots"])
    assert gpos.shape == (2, 30, 3)
    assert grots.shape == (2, 30, 3, 3)
    np.testing.assert_allclose(gpos[0, 0], [0.4, 0.65, 1.2], atol=1e-5)
    np.testing.assert_allclose(grots[0, 0], yaw_mat, atol=1e-5)
    np.testing.assert_allclose(_to_np(c.kwargs["smooth_root_2d"]), [[0.4, 1.2], [0.4, 1.2]], atol=1e-5)


def test_constraint_end_effector_target_position_without_pose(env):
    sk = env["model"].skeleton
    neutral = _to_np(sk.neutral_joints)
    left_hand_idx = sk.bone_index["LeftHand"]
    right_foot_idx = sk.bone_index["RightFoot"]

    lh_target = [-0.2, 1.65, 0.75]
    rf_target = [0.35, 0.25, 1.10]
    custom_target = [0.60, 1.50, 0.40]

    resp = env["client"].post(
        "/generate",
        json={
            "mode": "pose_conditioned",
            "prompt": "a person reaches and steps onto targets",
            "num_frames": 60,
            "format": "npz",
            "constraints": [
                {
                    "type": "left-hand",
                    "keyframes": [{"frame": 20, "target_position": lh_target}],
                },
                {
                    "type": "right-foot",
                    "keyframes": [{"frame": 40, "target_position": rf_target}],
                },
                {
                    "type": "end-effector",
                    "joint_names": ["RightHand", "LeftHand"],
                    "keyframes": [{"frame": -1, "target_position": custom_target}],
                },
            ],
        },
    )
    assert resp.status_code == 200
    _assert_uniform_headers(resp, expected_frames=60)

    constraints = env["model"].calls[-1]["kwargs"]["constraint_lst"]
    assert len(constraints) == 3

    # 1. left-hand without pose: neutral pose translated so LeftHand == lh_target
    lh_pos = _to_np(constraints[0].kwargs["global_joints_positions"])
    lh_rot = _to_np(constraints[0].kwargs["global_joints_rots"])
    lh_delta = np.asarray(lh_target, dtype=np.float32) - neutral[left_hand_idx]
    np.testing.assert_allclose(lh_pos[0, left_hand_idx], lh_target, atol=1e-5)
    np.testing.assert_allclose(lh_pos[0, 0], neutral[0] + lh_delta, atol=1e-5)
    np.testing.assert_allclose(lh_rot[0, 0], np.eye(3, dtype=np.float32), atol=1e-5)

    # 2. right-foot without pose: neutral pose translated so RightFoot == rf_target
    rf_pos = _to_np(constraints[1].kwargs["global_joints_positions"])
    rf_delta = np.asarray(rf_target, dtype=np.float32) - neutral[right_foot_idx]
    np.testing.assert_allclose(rf_pos[0, right_foot_idx], rf_target, atol=1e-5)
    np.testing.assert_allclose(rf_pos[0, 0], neutral[0] + rf_delta, atol=1e-5)

    # 3. custom end-effector with joint_names=["RightHand", "LeftHand"]: primary joint is RightHand
    right_hand_idx = sk.bone_index["RightHand"]
    ee_c = constraints[2]
    assert ee_c.kwargs["joint_names"] == ["RightHand", "LeftHand"]
    np.testing.assert_array_equal(_to_np(ee_c.kwargs["frame_indices"]), [59])
    ee_pos = _to_np(ee_c.kwargs["global_joints_positions"])
    ee_delta = np.asarray(custom_target, dtype=np.float32) - neutral[right_hand_idx]
    np.testing.assert_allclose(ee_pos[0, right_hand_idx], custom_target, atol=1e-5)
    np.testing.assert_allclose(ee_pos[0, 0], neutral[0] + ee_delta, atol=1e-5)
    # Relative pose between LeftHand and RightHand preserved
    np.testing.assert_allclose(
        ee_pos[0, left_hand_idx] - ee_pos[0, right_hand_idx],
        neutral[left_hand_idx] - neutral[right_hand_idx],
        atol=1e-5,
    )


def test_constraint_end_effector_target_position_with_pose_and_mixed_keyframes(env):
    sk = env["model"].skeleton
    neutral = _to_np(sk.neutral_joints)
    left_hand_idx = sk.bone_index["LeftHand"]
    right_foot_idx = sk.bone_index["RightFoot"]

    yaw_rad = float(np.pi / 2.0)
    pose_root = [1.0, 0.90, 2.0]
    yaw_mat = _upload_test_pose(env["client"], "rotated_pose", pose_root, root_yaw_rad=yaw_rad)

    lh_target = [0.25, 1.75, 1.50]
    rf_target = [1.40, 0.15, 2.30]
    neutral_lh_target = [-0.10, 1.40, 0.80]

    resp = env["client"].post(
        "/generate",
        json={
            "mode": "pose_conditioned",
            "prompt": "a person reaches and steps with pose-guided targets",
            "num_frames": 60,
            "format": "npz",
            "constraints": [
                {
                    "type": "left-hand",
                    "keyframes": [
                        {"frame": 15, "pose": "rotated_pose", "target_position": lh_target},
                        {"frame": 45, "target_position": neutral_lh_target},
                    ],
                },
                {
                    "type": "right-foot",
                    "keyframes": [
                        {"frame": 30, "pose": "rotated_pose", "target_position": rf_target},
                    ],
                },
                {
                    "type": "end-effector",
                    "joint_names": ["LeftHand"],
                    "keyframes": [
                        {"frame": 50, "pose": "rotated_pose", "target_position": [0.8, 1.6, 0.9]},
                    ],
                },
            ],
        },
    )
    assert resp.status_code == 200
    constraints = env["model"].calls[-1]["kwargs"]["constraint_lst"]
    assert len(constraints) == 3

    # Verify rotated pose FK + rigid translation for left-hand keyframe 0, and neutral pose for keyframe 1
    rotated_lh_offset = yaw_mat @ (neutral[left_hand_idx] - neutral[0])
    pre_lh_pos = np.asarray(pose_root, dtype=np.float32) + rotated_lh_offset
    expected_delta = np.asarray(lh_target, dtype=np.float32) - pre_lh_pos

    lh_pos = _to_np(constraints[0].kwargs["global_joints_positions"])
    lh_rot = _to_np(constraints[0].kwargs["global_joints_rots"])
    assert lh_pos.shape == (2, 30, 3)
    np.testing.assert_allclose(lh_pos[0, left_hand_idx], lh_target, atol=1e-5)
    np.testing.assert_allclose(lh_pos[0, 0], np.asarray(pose_root, dtype=np.float32) + expected_delta, atol=1e-5)
    np.testing.assert_allclose(lh_rot[0, 0], yaw_mat, atol=1e-5)
    # Keyframe 1 had pose=None -> neutral rotations and LeftHand at neutral_lh_target
    np.testing.assert_allclose(lh_pos[1, left_hand_idx], neutral_lh_target, atol=1e-5)
    np.testing.assert_allclose(lh_rot[1, 0], np.eye(3, dtype=np.float32), atol=1e-5)

    # Verify right-foot with pose + target_position
    rotated_rf_offset = yaw_mat @ (neutral[right_foot_idx] - neutral[0])
    pre_rf_pos = np.asarray(pose_root, dtype=np.float32) + rotated_rf_offset
    rf_delta = np.asarray(rf_target, dtype=np.float32) - pre_rf_pos
    rf_pos = _to_np(constraints[1].kwargs["global_joints_positions"])
    rf_rot = _to_np(constraints[1].kwargs["global_joints_rots"])
    np.testing.assert_allclose(rf_pos[0, right_foot_idx], rf_target, atol=1e-5)
    np.testing.assert_allclose(rf_pos[0, 0], np.asarray(pose_root, dtype=np.float32) + rf_delta, atol=1e-5)
    np.testing.assert_allclose(rf_rot[0, 0], yaw_mat, atol=1e-5)

    # Verify custom end-effector with pose + target_position
    ee_pos = _to_np(constraints[2].kwargs["global_joints_positions"])
    ee_rot = _to_np(constraints[2].kwargs["global_joints_rots"])
    np.testing.assert_allclose(ee_pos[0, left_hand_idx], [0.8, 1.6, 0.9], atol=1e-5)
    np.testing.assert_allclose(ee_rot[0, 0], yaw_mat, atol=1e-5)


def test_constraint_keyframe_validation_errors(env):
    _upload_test_pose(env["client"], "valid_pose", [0.0, 0.95, 0.0])

    # 1. End-effector missing both pose and target_position -> 400
    r_missing = env["client"].post(
        "/generate",
        json={
            "prompt": "reach",
            "num_frames": 30,
            "constraints": [{"type": "left-hand", "keyframes": [{"frame": 10}]}],
        },
    )
    assert r_missing.status_code == 400

    # 2. target_position bad length (2 elements) -> 400
    r_short = env["client"].post(
        "/generate",
        json={
            "prompt": "reach",
            "num_frames": 30,
            "constraints": [
                {"type": "left-hand", "keyframes": [{"frame": 10, "target_position": [0.1, 1.2]}]}
            ],
        },
    )
    assert r_short.status_code == 400

    # 3. target_position bad length (4 elements) -> 400
    r_long = env["client"].post(
        "/generate",
        json={
            "prompt": "reach",
            "num_frames": 30,
            "constraints": [
                {"type": "right-foot", "keyframes": [{"frame": 10, "target_position": [0.1, 0.2, 0.3, 0.4]}]}
            ],
        },
    )
    assert r_long.status_code == 400

    # 4. target_position non-finite float (NaN / Inf) -> 400
    r_nan = env["client"].post(
        "/generate",
        content='{"prompt": "reach", "num_frames": 30, "constraints": [{"type": "left-hand", "keyframes": [{"frame": 10, "target_position": [0.1, NaN, 0.3]}]}]}',
        headers={"Content-Type": "application/json"},
    )
    assert r_nan.status_code == 400
    assert "target_position" in r_nan.json()["detail"]

    r_inf = env["client"].post(
        "/generate",
        content='{"prompt": "reach", "num_frames": 30, "constraints": [{"type": "left-hand", "keyframes": [{"frame": 10, "target_position": [0.1, Infinity, 0.3]}]}]}',
        headers={"Content-Type": "application/json"},
    )
    assert r_inf.status_code == 400
    assert "target_position" in r_inf.json()["detail"]

    # 5. fullbody without pose -> 400
    r_fb_no_pose = env["client"].post(
        "/generate",
        json={
            "prompt": "crouch",
            "num_frames": 30,
            "constraints": [{"type": "fullbody", "keyframes": [{"frame": 15}]}],
        },
    )
    assert r_fb_no_pose.status_code == 400

    # 6. fullbody with target_position instead of pose -> 400
    r_fb_target_only = env["client"].post(
        "/generate",
        json={
            "prompt": "crouch",
            "num_frames": 30,
            "constraints": [
                {"type": "fullbody", "keyframes": [{"frame": 15, "target_position": [0.0, 1.0, 0.0]}]}
            ],
        },
    )
    assert r_fb_target_only.status_code == 400

    # 7. fullbody with both pose and target_position -> 400
    r_fb_with_target = env["client"].post(
        "/generate",
        json={
            "prompt": "crouch",
            "num_frames": 30,
            "constraints": [
                {
                    "type": "fullbody",
                    "keyframes": [{"frame": 15, "pose": "valid_pose", "target_position": [0.0, 1.0, 0.0]}],
                }
            ],
        },
    )
    assert r_fb_with_target.status_code == 400

    # 8. Custom end-effector with unknown joint name -> 400
    r_bad_joint = env["client"].post(
        "/generate",
        json={
            "prompt": "reach",
            "num_frames": 30,
            "constraints": [
                {
                    "type": "end-effector",
                    "joint_names": ["NotARealJoint"],
                    "keyframes": [{"frame": 10, "target_position": [0.0, 1.0, 0.0]}],
                }
            ],
        },
    )
    assert r_bad_joint.status_code == 400


# ---------------------------------------------------------------------------
# Multi-prompt stitching + Kimodo conditioning options
# ---------------------------------------------------------------------------

def test_generate_multi_prompt_with_all_options_and_npz(env):
    resp = env["client"].post(
        "/generate",
        json={
            "mode": "text_to_motion",
            "prompts": ["a person walks forward", "a person jumps and lands", "a person waves"],
            "num_frames": [45, 30, 40],
            "steps": 30,
            "cfg_weight": [2.2, 2.8],
            "post_processing": True,
            "seed": 123,
            "format": "npz",
            "options": {
                "multi_prompt": True,
                "num_transition_frames": 8,
                "first_heading_angle": 1.25,
                "cfg_type": "separated",
                "root_margin": 0.06,
            },
            "constraints": [
                {
                    "type": "left-hand",
                    "keyframes": [{"frame": -1, "target_position": [-0.3, 1.8, 0.4]}],
                }
            ],
        },
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/octet-stream"
    _assert_uniform_headers(resp, expected_frames=115)
    assert len(env["bvh_calls"]) == 0

    call = env["model"].calls[-1]
    assert call["prompts"] == ["a person walks forward", "a person jumps and lands", "a person waves"]
    assert call["num_frames"] == [45, 30, 40]
    kw = call["kwargs"]
    assert kw["multi_prompt"] is True
    assert kw["num_transition_frames"] == 8
    assert kw["num_denoising_steps"] == 30
    assert kw["cfg_type"] == "separated"
    assert kw["cfg_weight"] == [2.2, 2.8]
    assert kw["root_margin"] == pytest.approx(0.06)
    assert float(_to_np(kw["first_heading_angle"])) == pytest.approx(1.25)
    assert len(kw["constraint_lst"]) == 1
    np.testing.assert_array_equal(_to_np(kw["constraint_lst"][0].kwargs["frame_indices"]), [114])

    with np.load(io.BytesIO(resp.content), allow_pickle=False) as npz:
        assert npz["posed_joints"].shape == (115, 77, 3)
        assert npz["root_positions"].shape == (115, 3)
        assert npz["local_rot_mats"].shape == (115, 77, 3, 3)
        assert npz["global_rot_mats"].shape == (115, 77, 3, 3)

    # Also verify nocfg and regular cfg_type work cleanly
    r_nocfg = env["client"].post(
        "/generate",
        json={
            "mode": "pose_conditioned",
            "prompts": ["walk", "stop"],
            "num_frames": [20, 20],
            "format": "npz",
            "options": {"cfg_type": "nocfg", "num_transition_frames": 4, "root_margin": 0.02},
        },
    )
    assert r_nocfg.status_code == 200
    _assert_uniform_headers(r_nocfg, expected_frames=40)
    kw_nocfg = env["model"].calls[-1]["kwargs"]
    assert kw_nocfg["cfg_type"] == "nocfg"
    assert "cfg_weight" not in kw_nocfg
    assert kw_nocfg["root_margin"] == pytest.approx(0.02)


def test_health_startup_heartbeat_states(env):
    srv = api_server
    h_ready = env["client"].get("/health").json()
    assert h_ready["status"] == "ready"
    assert h_ready["startup"]["stage"] == "ready"

    orig_model = srv._STATE["model"]
    try:
        srv._STATE["model"] = None
        srv._set_startup("quantizing", "Building TorchAO INT8 text encoder cache...")
        h_load = env["client"].get("/health").json()
        assert h_load["status"] == "loading"
        assert h_load["startup"]["stage"] == "quantizing"
        assert "INT8" in h_load["startup"]["message"]

        srv._set_startup("error", "Startup failed: oom", error="oom")
        h_err = env["client"].get("/health").json()
        assert h_err["status"] == "error"
        assert h_err["startup"]["error"] == "oom"
    finally:
        srv._STATE["model"] = orig_model
        srv._set_startup("ready", "Ready")


def test_int8_cache_exists_rejects_truncated_zip_without_data0(tmp_path):
    import importlib.util
    import zipfile
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "_real_int8_text_encoder",
        Path(__file__).resolve().parent.parent / "src" / "int8_text_encoder.py",
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / mod.META_FILENAME).write_text("{}", encoding="utf-8")
    sd_path = tmp_path / mod.STATE_DICT_FILENAME

    # Non-zip or truncated zip missing data/0 must return False
    sd_path.write_bytes(b"not a zip")
    assert not mod.int8_cache_exists(tmp_path)

    with zipfile.ZipFile(sd_path, "w") as zf:
        zf.writestr("int8_state_dict/data.pkl", b"header-only")
    assert not mod.int8_cache_exists(tmp_path)

    with zipfile.ZipFile(sd_path, "w") as zf:
        zf.writestr("int8_state_dict/data.pkl", b"header")
        zf.writestr("int8_state_dict/data/0", b"tensor-bytes")
    assert mod.int8_cache_exists(tmp_path)


def test_auto_deduced_mode_and_promptless_pose_conditioned(env):
    # Upload a pose for promptless pose-conditioned generation.
    buf = io.BytesIO()
    np.savez(
        buf,
        posed_joints=np.zeros((1, 77, 3), dtype=np.float32),
        root_positions=np.zeros((1, 3), dtype=np.float32),
        local_rot_mats=np.broadcast_to(np.eye(3, dtype=np.float32), (1, 77, 3, 3)).copy(),
    )
    up = env["client"].post(
        "/poses/upload",
        data={"name": "promptless_pose", "frame": "0"},
        files={"file": ("pose.npz", buf.getvalue(), "application/octet-stream")},
    )
    assert up.status_code == 200

    # 1. Explicit pose_conditioned without prompt succeeds and zeroes text_cfg under separated CFG.
    r_explicit = env["client"].post(
        "/generate",
        json={
            "mode": "pose_conditioned",
            "num_frames": 30,
            "start_pose": "promptless_pose",
            "end_pose": "promptless_pose",
            "cfg_type": "separated",
            "cfg_weight": [2.0, 3.5],
            "format": "npz",
        },
    )
    assert r_explicit.status_code == 200
    _assert_uniform_headers(r_explicit, expected_frames=30)
    call_explicit = env["model"].calls[-1]
    assert call_explicit["prompts"] == ""
    assert call_explicit["num_frames"] == 30
    assert call_explicit["kwargs"]["cfg_type"] == "separated"
    assert call_explicit["kwargs"]["cfg_weight"] == [0.0, 3.5]

    # 2. Omitted mode with constraints deduces pose_conditioned and allows promptless generation.
    r_deduced = env["client"].post(
        "/generate",
        json={
            "num_frames": 25,
            "constraints": [
                {
                    "type": "root2d",
                    "frame_indices": [0, 24],
                    "smooth_root_2d": [[0.0, 0.0], [0.0, 2.0]],
                }
            ],
            "cfg_type": "separated",
            "cfg_weight": [2.5, 1.5],
            "format": "npz",
        },
    )
    assert r_deduced.status_code == 200
    _assert_uniform_headers(r_deduced, expected_frames=25)
    call_deduced = env["model"].calls[-1]
    assert call_deduced["prompts"] == ""
    assert call_deduced["kwargs"]["cfg_weight"] == [0.0, 1.5]

    # 3. Promptless request without conditioning is rejected (400).
    r_no_cond = env["client"].post(
        "/generate",
        json={"num_frames": 30, "format": "npz"},
    )
    assert r_no_cond.status_code == 400

    # 4. Explicit text_to_motion without prompt is rejected even when poses are provided.
    r_t2m = env["client"].post(
        "/generate",
        json={
            "mode": "text_to_motion",
            "num_frames": 30,
            "start_pose": "promptless_pose",
            "format": "npz",
        },
    )
    assert r_t2m.status_code == 400


def test_generate_empties_device_cache(env, monkeypatch):
    emptied: list[str] = []

    monkeypatch.setattr(api_server, "_empty_cache", lambda dev: emptied.append(dev))

    r_ok = env["client"].post(
        "/generate",
        json={"prompt": "a person walks forward", "num_frames": 20, "format": "npz"},
    )
    assert r_ok.status_code == 200
    assert emptied == [api_server._STATE["device"]]

    # Also verify cache cleanup still runs if model inference raises.
    def _boom(*_args, **_kwargs):
        raise RuntimeError("simulated device error")

    monkeypatch.setattr(type(env["model"]), "__call__", _boom)
    with pytest.raises(RuntimeError, match="simulated device error"):
        env["client"].post(
            "/generate",
            json={"prompt": "a person jumps", "num_frames": 20, "format": "npz"},
        )
    assert len(emptied) == 2

