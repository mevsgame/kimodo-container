"""FastAPI server keeping Kimodo + INT8 LLM2Vec warm on GPU (Intel XPU or NVIDIA CUDA)."""

from __future__ import annotations

import gc
import io
import math
import os
import re
import sys
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from typing import Annotated, Any, Literal, Optional, Union

# Prevent any CWD/mount containing a bare `kimodo/` git-clone folder from shadowing the installed package.
sys.path = [
    p for p in sys.path
    if not (os.path.isdir(os.path.join(p or ".", "kimodo")) and not os.path.isfile(os.path.join(p or ".", "kimodo", "__init__.py")))
]

from xpu_cuda_shim import install_xpu_cuda_shim, patch_tensor_factories

_xpu_active = install_xpu_cuda_shim()
import kimodo  # noqa: E402, F401
patch_tensor_factories()
from kimodo_patches import install_kimodo_patches  # noqa: E402
install_kimodo_patches()

from int8_text_encoder import (  # noqa: E402
    DEFAULT_INT8_CACHE_DIR,
    _default_accelerator,
    install_int8_text_encoder_patch,
    int8_cache_exists,
)

_MOTION_QUANT = (os.environ.get("MOTION_QUANT") or "").strip().lower()
_MOTION_BACKEND = (os.environ.get("MOTION_BACKEND") or "").strip().lower()

if _MOTION_QUANT == "cpu":
    os.environ["KIMODO_INT8_GPU"] = "0"
    os.environ["TEXT_ENCODER_DEVICE"] = "cpu"
elif _MOTION_QUANT == "bf16":
    os.environ["KIMODO_INT8_GPU"] = "0"
    os.environ["TEXT_ENCODER_DEVICE"] = "gpu"
elif _MOTION_QUANT == "int8":
    os.environ["KIMODO_INT8_GPU"] = "1"
    os.environ["TEXT_ENCODER_DEVICE"] = _default_accelerator()
elif _MOTION_QUANT == "int4":
    raise RuntimeError(
        "Kimodo text encoder does not support MOTION_QUANT=int4; use 'int8', 'bf16', or 'cpu'."
    )
elif _MOTION_QUANT:
    raise ValueError(
        f"Unsupported MOTION_QUANT={_MOTION_QUANT!r} for Kimodo. Expected 'bf16', 'int8', or 'cpu'."
    )

_use_int8_gpu = (
    os.environ.get("KIMODO_INT8_GPU", os.environ.get("KIMODO_INT8_XPU", "1")) != "0"
    and os.environ.get("TEXT_ENCODER_DEVICE", "").lower() != "cpu"
    and int8_cache_exists(DEFAULT_INT8_CACHE_DIR)
)
_active_quant = _MOTION_QUANT or (
    "int8" if _use_int8_gpu else ("cpu" if os.environ.get("TEXT_ENCODER_DEVICE", "").lower() == "cpu" else "bf16")
)
if _use_int8_gpu:
    os.environ.setdefault("TEXT_ENCODER_DEVICE", _default_accelerator())
else:
    os.environ.setdefault("TEXT_ENCODER_DEVICE", "cpu")
os.environ.setdefault("TEXT_ENCODER_MODE", "local")

if _use_int8_gpu:
    install_int8_text_encoder_patch(DEFAULT_INT8_CACHE_DIR, device=_default_accelerator())

import numpy as np  # noqa: E402
import torch  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from kimodo import AVAILABLE_MODELS, DEFAULT_MODEL, load_model  # noqa: E402
from kimodo.constraints import (  # noqa: E402
    TYPE_TO_CLASS,
    EndEffectorConstraintSet,
    FullBodyConstraintSet,
    Root2DConstraintSet,
    _convert_constraint_local_rots_to_skeleton,
)
from kimodo.exports.bvh import save_motion_bvh  # noqa: E402
from kimodo.exports.motion_io import load_kimodo_npz, save_kimodo_npz  # noqa: E402
from kimodo.skeleton import SOMASkeleton30, global_rots_to_local_rots  # noqa: E402
from kimodo.tools import seed_everything  # noqa: E402

API_VERSION = "1.0"
PROVIDER_ID = "kimodo"
COORDINATE_SYSTEM: dict[str, Any] = {
    "up_axis": "pos_y",
    "forward_axis": "pos_z",
    "handedness": "right",
    "units_to_metres": 1.0,
}
CAPABILITIES: dict[str, Any] = {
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

OUTPUT_DIR = Path(os.environ.get("KIMODO_OUTPUT_DIR") or "/data/outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
POSES_DIR = OUTPUT_DIR / "poses"
POSES_DIR.mkdir(parents=True, exist_ok=True)

_STATE: dict = {
    "model": None,
    "resolved_model": None,
    "device": None,
    "lock": threading.Lock(),
}


def _sync_device(device: str) -> None:
    if device.startswith("xpu") and hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.synchronize()
    elif device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _inference_ctx():
    if hasattr(torch, "no_grad"):
        return torch.no_grad()
    return nullcontext()


def _empty_cache(device: Optional[str]) -> None:
    if not device:
        return
    try:
        if device.startswith("xpu") and hasattr(torch, "xpu") and torch.xpu.is_available():
            torch.xpu.empty_cache()
        elif device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except RuntimeError:
        pass


def _vram_stats(device: str) -> tuple[float, float, str]:
    if device.startswith("xpu") and hasattr(torch, "xpu") and torch.xpu.is_available():
        alloc = torch.xpu.memory_allocated() / (1024**2)
        total = torch.xpu.get_device_properties(0).total_memory / (1024**2)
        name = torch.xpu.get_device_name(0)
        return alloc, total, name
    if device.startswith("cuda") and torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / (1024**2)
        total = torch.cuda.get_device_properties(0).total_memory / (1024**2)
        name = torch.cuda.get_device_name(0)
        return alloc, total, name
    return 0.0, 0.0, "cpu"


_STARTUP_LOCK = threading.Lock()
_STARTUP: dict[str, Any] = {
    "stage": "initializing",
    "message": "Starting server...",
    "started_at": time.monotonic(),
    "error": None,
}


def _set_startup(stage: str, message: str, error: Optional[str] = None) -> None:
    with _STARTUP_LOCK:
        _STARTUP["stage"] = stage
        _STARTUP["message"] = message
        _STARTUP["error"] = error


def _startup_snapshot() -> dict[str, Any]:
    with _STARTUP_LOCK:
        return {
            "stage": _STARTUP["stage"],
            "message": _STARTUP["message"],
            "elapsed_secs": round(max(0.0, time.monotonic() - float(_STARTUP["started_at"])), 1),
            "error": _STARTUP["error"],
        }


def _background_load_model() -> None:
    global _use_int8_gpu, _active_quant
    try:
        t0 = time.perf_counter()
        if _MOTION_QUANT == "int8" and not int8_cache_exists(DEFAULT_INT8_CACHE_DIR):
            from int8_text_encoder import build_and_save_int8_cache  # noqa: E402

            _set_startup("quantizing", "Building TorchAO INT8 text encoder cache (one-time)...")
            build_and_save_int8_cache(DEFAULT_INT8_CACHE_DIR)
            _use_int8_gpu = True
            _active_quant = "int8"
            install_int8_text_encoder_patch(DEFAULT_INT8_CACHE_DIR, device=_default_accelerator())

        model_name = os.environ.get("KIMODO_MODEL") or DEFAULT_MODEL
        device = _default_accelerator()
        _set_startup("loading_model", f"Loading {model_name} on {device}...")
        model, resolved = load_model(
            model_name,
            device=device,
            default_family="Kimodo",
            return_resolved_name=True,
        )
        _sync_device(device)
        gc.collect()
        _empty_cache(device)
        _STATE["model"] = model
        _STATE["resolved_model"] = resolved
        _STATE["device"] = device
        _set_startup("ready", "Ready")
        print(f"[kimodo-api] Loaded {resolved} on {device} in {time.perf_counter() - t0:.2f}s", flush=True)
    except Exception as exc:
        _set_startup("error", f"Startup failed: {exc}", error=str(exc))
        print(f"[kimodo-api] Startup failed: {exc}", flush=True)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.environ.get("KIMODO_SKIP_LOAD", "0") == "1" or _STATE["model"] is not None:
        if _STATE["model"] is not None:
            _set_startup("ready", "Ready")
        yield
        return

    with _STARTUP_LOCK:
        _STARTUP["started_at"] = time.monotonic()
    _set_startup("initializing", "Starting Kimodo background loader...")
    loader = threading.Thread(target=_background_load_model, name="kimodo-loader", daemon=True)
    loader.start()
    yield


app = FastAPI(
    title="Kimodo Motion Generation API",
    version="1.0.0",
    lifespan=lifespan,
)


class UnsupportedFeatureError(Exception):
    def __init__(self, feature: str, detail: str, status_code: int = 400):
        super().__init__(detail)
        self.feature = feature
        self.detail = detail
        self.status_code = status_code


@app.exception_handler(UnsupportedFeatureError)
async def _unsupported_feature_handler(_request: Request, exc: UnsupportedFeatureError):
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail, "unsupported_feature": exc.feature},
    )


class PoseRef(BaseModel):
    file: str = Field(..., min_length=1, description="Filename of an existing .npz in /data/outputs.")
    frame: int = Field(0, description="Frame index to extract (supports negative indices like -1).")


class SavePoseRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=64, description="Pose name (alphanumeric, _, -).")
    file: str = Field(..., min_length=1, description="Filename of an existing .npz in /data/outputs.")
    frame: int = Field(0, description="Frame index to extract (supports negative indices like -1).")


class PoseKeyframe(BaseModel):
    frame: int = Field(..., description="Frame index for this keyframe (supports negative indices like -1).")
    pose: Optional[Union[str, PoseRef]] = Field(
        None,
        description=(
            "Saved pose name (from /poses) or {file, frame} in /data/outputs. "
            "Required for fullbody constraints; optional for end-effector constraints when target_position is provided."
        ),
    )
    target_position: Optional[list[float]] = Field(
        None,
        description=(
            "Optional [x, y, z] 3D target position in generator meters for the primary constrained "
            "end-effector joint (end-effector constraints only)."
        ),
    )
    smooth_root_2d: Optional[list[float]] = Field(
        None,
        description="Optional [x, z] root position override in meters.",
    )


class Root2DConstraint(BaseModel):
    type: Literal["root2d"]
    frame_indices: list[int] = Field(..., min_length=1, description="Frame indices along the trajectory.")
    smooth_root_2d: list[list[float]] = Field(
        ...,
        min_length=1,
        description="2D root positions [[x, z], ...] in meters (xz ground plane).",
    )
    global_root_heading: Optional[list[list[float]]] = Field(
        None,
        description="Optional per-frame heading vectors [[cos(theta), sin(theta)], ...].",
    )
    heading_angles: Optional[list[float]] = Field(
        None,
        description="Optional per-frame heading angles in radians (alternative to global_root_heading).",
    )


class FullBodyConstraint(BaseModel):
    type: Literal["fullbody"]
    frame_indices: Optional[list[int]] = Field(None, description="Frame indices for native constraint mode.")
    local_joints_rot: Optional[list[list[list[float]]]] = Field(
        None,
        description="Axis-angle local joint rotations [N, J, 3] for native constraint mode.",
    )
    root_positions: Optional[list[list[float]]] = Field(
        None,
        description="Root positions [N, 3] in meters for native constraint mode.",
    )
    smooth_root_2d: Optional[list[list[float]]] = Field(
        None,
        description="Optional 2D root positions [N, 2] in meters.",
    )
    keyframes: Optional[list[PoseKeyframe]] = Field(
        None,
        description="Ergonomic keyframe list referencing saved poses or output .npz frames.",
    )


class EndEffectorConstraint(BaseModel):
    type: Literal["left-hand", "right-hand", "left-foot", "right-foot", "end-effector"]
    frame_indices: Optional[list[int]] = Field(None, description="Frame indices for native constraint mode.")
    local_joints_rot: Optional[list[list[list[float]]]] = Field(
        None,
        description="Axis-angle local joint rotations [N, J, 3] for native constraint mode.",
    )
    root_positions: Optional[list[list[float]]] = Field(
        None,
        description="Root positions [N, 3] in meters for native constraint mode.",
    )
    smooth_root_2d: Optional[list[list[float]]] = Field(
        None,
        description="Optional 2D root positions [N, 2] in meters.",
    )
    keyframes: Optional[list[PoseKeyframe]] = Field(
        None,
        description="Ergonomic keyframe list referencing saved poses or output .npz frames.",
    )
    joint_names: Optional[list[str]] = Field(
        None,
        description="Joint names to constrain (required when type='end-effector').",
    )


ConstraintInput = Annotated[
    Union[Root2DConstraint, FullBodyConstraint, EndEffectorConstraint],
    Field(discriminator="type"),
]


class GenerateRequest(BaseModel):
    mode: Optional[str] = Field(
        None,
        description="Generation mode (default: 'text_to_motion'; supported: 'text_to_motion', 'pose_conditioned').",
    )
    prompt: Optional[str] = Field(None, min_length=1, description="Single text prompt describing the motion.")
    prompts: Optional[list[str]] = Field(
        None,
        min_length=1,
        description="List of text prompts (sequential segments if multi_prompt=True, or batch if multi_prompt=False).",
    )
    duration: Optional[float] = Field(None, ge=0.5, le=15.0, description="Duration in seconds (0.5 - 15.0; default 3.0).")
    durations: Optional[list[float]] = Field(
        None,
        min_length=1,
        description="Per-prompt durations in seconds (each 0.5 - 15.0).",
    )
    num_frames: Optional[Union[int, list[int]]] = Field(
        None,
        description="Exact frame count or per-prompt list of frame counts (1 - 450).",
    )
    num_samples: int = Field(1, ge=1, le=16, description="Number of motion samples to generate.")
    seed: Optional[int] = Field(None, description="Optional RNG seed.")
    steps: Optional[int] = Field(None, ge=5, le=200, description="Number of denoising steps (default 50).")
    diffusion_steps: Optional[int] = Field(
        None,
        ge=5,
        le=200,
        description="Legacy alias for 'steps' (number of denoising steps).",
    )
    cfg_weight: Optional[Union[float, list[float]]] = Field(
        None,
        description="CFG scale(s): single float for regular, or [text_weight, constraint_weight] for separated.",
    )
    cfg_scale: Optional[Union[float, list[float]]] = Field(
        None,
        description="Alias for 'cfg_weight'.",
    )
    post_processing: Optional[bool] = Field(None, description="Apply foot-skating post-processing (default True).")
    start_pose: Optional[Union[str, PoseRef]] = Field(
        None,
        description="Saved pose name (from /poses) or {file, frame} in /data/outputs to pin at frame 0.",
    )
    end_pose: Optional[Union[str, PoseRef]] = Field(
        None,
        description="Saved pose name (from /poses) or {file, frame} in /data/outputs to pin at the final frame.",
    )
    context_poses: Optional[list[Union[str, PoseRef]]] = Field(
        None,
        description="Multi-frame context pose sequence (unsupported by Kimodo; returns HTTP 400).",
    )
    target_poses: Optional[list[Union[str, PoseRef]]] = Field(
        None,
        description="Multi-frame target pose sequence (unsupported by Kimodo; returns HTTP 400).",
    )
    constraints: Optional[list[ConstraintInput]] = Field(
        None,
        description="List of Kimodo kinematic constraints (root2d, fullbody, left-hand, right-hand, left-foot, right-foot, end-effector).",
    )
    options: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Provider-specific extras: cfg_type, root_margin, first_heading_angle, "
            "multi_prompt, num_transition_frames, bvh_standard_tpose, include_bvh."
        ),
    )
    format: str = Field(
        "npz",
        description="Output format: npz (default), links, json, or bvh.",
    )
    filename: Optional[str] = Field(None, description="Optional filename stem when format='links'.")
    # Legacy top-level Kimodo options (still accepted for backward compatibility)
    multi_prompt: Optional[bool] = Field(
        None,
        description="Legacy top-level alias for options.multi_prompt (default True).",
    )
    num_transition_frames: Optional[int] = Field(
        None,
        ge=1,
        le=60,
        description="Legacy top-level alias for options.num_transition_frames (default 5).",
    )
    root_margin: Optional[float] = Field(
        None,
        ge=0.0,
        le=2.0,
        description="Legacy top-level alias for options.root_margin (default 0.04).",
    )
    first_heading_angle: Optional[Union[float, list[float]]] = Field(
        None,
        description="Legacy top-level alias for options.first_heading_angle (default None).",
    )
    bvh_standard_tpose: Optional[bool] = Field(
        None,
        description="Legacy top-level alias for options.bvh_standard_tpose (default False).",
    )
    cfg_type: Optional[Literal["separated", "regular", "nocfg"]] = Field(
        None,
        description="Legacy top-level alias for options.cfg_type ('separated', 'regular', or 'nocfg').",
    )
    include_bvh: Optional[bool] = Field(
        None,
        description="Optional alias for options.include_bvh (generate .bvh alongside .npz for format='links').",
    )


def _validate_pose_name(name: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name):
        raise HTTPException(
            status_code=400,
            detail="Invalid pose name: use 1-64 characters from [a-zA-Z0-9_-].",
        )
    return name


def _validate_output_npz(filename: str) -> Path:
    if "/" in filename or "\\" in filename or ".." in filename or not filename.endswith(".npz"):
        raise HTTPException(status_code=400, detail="Invalid .npz filename.")
    target = (OUTPUT_DIR / filename).resolve()
    if target.parent != OUTPUT_DIR.resolve() or not target.is_file():
        raise HTTPException(status_code=404, detail=f"File not found in outputs: {filename}")
    return target


def _extract_frames(raw: dict[str, np.ndarray], frame: int, frame_count: int = 1) -> dict[str, np.ndarray]:
    if frame_count < 1:
        raise HTTPException(status_code=400, detail=f"frame_count must be >= 1, got {frame_count}.")
    if "local_rot_mats" not in raw or "root_positions" not in raw:
        raise HTTPException(
            status_code=400,
            detail="Pose .npz must contain 'local_rot_mats' and 'root_positions'.",
        )
    local_rot_mats = np.asarray(raw["local_rot_mats"])
    root_positions = np.asarray(raw["root_positions"])

    if local_rot_mats.ndim == 5 and root_positions.ndim == 3 and local_rot_mats.shape[0] == 1 and root_positions.shape[0] == 1:
        local_rot_mats = local_rot_mats[0]
        root_positions = root_positions[0]

    if (
        local_rot_mats.ndim != 4
        or local_rot_mats.shape[-2:] != (3, 3)
        or root_positions.ndim != 2
        or root_positions.shape[-1] != 3
        or local_rot_mats.shape[0] < 1
        or local_rot_mats.shape[0] != root_positions.shape[0]
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Invalid pose array shapes: local_rot_mats={local_rot_mats.shape}, "
                f"root_positions={root_positions.shape}."
            ),
        )

    num_frames = int(local_rot_mats.shape[0])
    resolved_frame = frame + num_frames if frame < 0 else frame
    if resolved_frame < 0 or resolved_frame >= num_frames:
        raise HTTPException(
            status_code=400,
            detail=f"Frame index {frame} out of range for motion with {num_frames} frames.",
        )
    if resolved_frame + frame_count > num_frames:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Requested frame_count={frame_count} starting at frame {frame} "
                f"(resolved {resolved_frame}) exceeds motion with {num_frames} frames."
            ),
        )

    end_frame = resolved_frame + frame_count
    result: dict[str, np.ndarray] = {
        "local_rot_mats": local_rot_mats[resolved_frame:end_frame].astype(np.float32),
        "root_positions": root_positions[resolved_frame:end_frame].astype(np.float32),
    }
    for key in ("posed_joints", "global_rot_mats"):
        if key in raw:
            arr = np.asarray(raw[key])
            if arr.ndim >= 2 and arr.shape[0] == 1 and local_rot_mats is not raw["local_rot_mats"]:
                arr = arr[0]
            if arr.ndim >= 1 and arr.shape[0] == num_frames:
                result[key] = arr[resolved_frame:end_frame].astype(np.float32)
    return result


def _extract_single_frame(raw: dict[str, np.ndarray], frame: int) -> dict[str, np.ndarray]:
    return _extract_frames(raw, frame, frame_count=1)


def _load_pose_ref(ref: Union[str, PoseRef]) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(ref, str):
        name = _validate_pose_name(ref)
        pose_path = (POSES_DIR / f"{name}.npz").resolve()
        if pose_path.parent != POSES_DIR.resolve() or not pose_path.is_file():
            raise HTTPException(status_code=404, detail=f"Saved pose not found: {name}")
        raw = load_kimodo_npz(str(pose_path))
        single = _extract_single_frame(raw, 0)
    else:
        target = _validate_output_npz(ref.file)
        raw = load_kimodo_npz(str(target))
        single = _extract_single_frame(raw, ref.frame)
    return single["local_rot_mats"], single["root_positions"]


def _resolve_frame_indices(indices: list[int], total_frames: int) -> list[int]:
    resolved: list[int] = []
    for idx in indices:
        r = idx + total_frames if idx < 0 else idx
        if r < 0 or r >= total_frames:
            raise HTTPException(
                status_code=400,
                detail=f"Constraint frame index {idx} out of range for motion with {total_frames} frames.",
            )
        resolved.append(r)
    return resolved


def _resolve_generate_options(req: GenerateRequest) -> dict[str, Any]:
    opts = req.options or {}
    first_heading_angle = (
        req.first_heading_angle if req.first_heading_angle is not None else opts.get("first_heading_angle")
    )
    has_conditioning = (
        req.start_pose is not None
        or req.end_pose is not None
        or bool(req.constraints)
        or (first_heading_angle is not None)
    )

    if req.mode is not None:
        mode = req.mode
    elif has_conditioning:
        mode = "pose_conditioned"
    else:
        mode = CAPABILITIES["default_mode"]

    if mode not in CAPABILITIES["modes"]:
        raise UnsupportedFeatureError(
            "mode",
            f"Unsupported mode '{mode}'. Supported modes: {CAPABILITIES['modes']}.",
        )

    if req.format not in CAPABILITIES["formats"]:
        raise UnsupportedFeatureError(
            "format",
            f"Unsupported format '{req.format}'. Supported formats: {CAPABILITIES['formats']}.",
        )

    if req.context_poses or req.target_poses:
        raise UnsupportedFeatureError(
            "pose_sequence",
            "Pose sequences ('context_poses'/'target_poses') are not supported by Kimodo; "
            "use 'start_pose', 'end_pose', or 'constraints'.",
        )

    if req.steps is not None and req.diffusion_steps is not None and req.steps != req.diffusion_steps:
        raise HTTPException(
            status_code=400,
            detail="Conflicting values for 'steps' and 'diffusion_steps'.",
        )
    steps = (
        req.steps
        if req.steps is not None
        else (req.diffusion_steps if req.diffusion_steps is not None else CAPABILITIES["default_steps"])
    )

    if req.cfg_weight is not None and req.cfg_scale is not None and req.cfg_weight != req.cfg_scale:
        raise HTTPException(
            status_code=400,
            detail="Conflicting values for 'cfg_weight' and 'cfg_scale'.",
        )
    cfg_weight = req.cfg_weight if req.cfg_weight is not None else req.cfg_scale
    post_processing = True if req.post_processing is None else req.post_processing

    cfg_type = req.cfg_type if req.cfg_type is not None else opts.get("cfg_type")
    if cfg_type is not None and cfg_type not in ("separated", "regular", "nocfg"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid cfg_type '{cfg_type}'; expected 'separated', 'regular', or 'nocfg'.",
        )

    raw_root_margin = req.root_margin if req.root_margin is not None else opts.get("root_margin", 0.04)
    if isinstance(raw_root_margin, bool) or not isinstance(raw_root_margin, (int, float)):
        raise HTTPException(status_code=400, detail="root_margin must be a float between 0.0 and 2.0.")
    root_margin = float(raw_root_margin)
    if root_margin < 0.0 or root_margin > 2.0:
        raise HTTPException(status_code=400, detail=f"root_margin must be between 0.0 and 2.0, got {root_margin}.")

    multi_prompt = req.multi_prompt if req.multi_prompt is not None else opts.get("multi_prompt", True)
    if not isinstance(multi_prompt, bool):
        raise HTTPException(status_code=400, detail="multi_prompt must be a boolean.")

    raw_transition = (
        req.num_transition_frames
        if req.num_transition_frames is not None
        else opts.get("num_transition_frames", 5)
    )
    if isinstance(raw_transition, bool) or not isinstance(raw_transition, int):
        raise HTTPException(status_code=400, detail="num_transition_frames must be an integer between 1 and 60.")
    if raw_transition < 1 or raw_transition > 60:
        raise HTTPException(
            status_code=400,
            detail=f"num_transition_frames must be between 1 and 60, got {raw_transition}.",
        )

    bvh_standard_tpose = (
        req.bvh_standard_tpose if req.bvh_standard_tpose is not None else opts.get("bvh_standard_tpose", False)
    )
    if not isinstance(bvh_standard_tpose, bool):
        raise HTTPException(status_code=400, detail="bvh_standard_tpose must be a boolean.")

    include_bvh = req.include_bvh if req.include_bvh is not None else opts.get("include_bvh", False)
    if not isinstance(include_bvh, bool):
        raise HTTPException(status_code=400, detail="include_bvh must be a boolean.")

    return {
        "mode": mode,
        "has_conditioning": has_conditioning,
        "steps": steps,
        "cfg_type": cfg_type,
        "cfg_weight": cfg_weight,
        "post_processing": post_processing,
        "root_margin": root_margin,
        "first_heading_angle": first_heading_angle,
        "multi_prompt": multi_prompt,
        "num_transition_frames": raw_transition,
        "bvh_standard_tpose": bvh_standard_tpose,
        "include_bvh": include_bvh,
    }


def _resolve_prompts_and_frames(
    req: GenerateRequest,
    fps: float,
    *,
    multi_prompt: bool = True,
    num_transition_frames: int = 5,
    mode: str = "text_to_motion",
    has_conditioning: bool = False,
) -> tuple[list[str], list[int], int, int, bool]:
    if req.prompt is not None and req.prompts is not None:
        raise HTTPException(status_code=400, detail="Provide at most one of 'prompt' or 'prompts'.")

    is_promptless = False
    if req.prompt is None and req.prompts is None:
        if mode == "pose_conditioned" and has_conditioning:
            prompt_list = [""]
            is_promptless = True
        else:
            raise HTTPException(
                status_code=400,
                detail="Provide 'prompt' or 'prompts' (or poses/constraints for pose_conditioned generation).",
            )
    else:
        raw_prompts = [req.prompt] if req.prompt is not None else list(req.prompts or [])
        prompt_list = [p.strip() for p in raw_prompts]
        if not prompt_list or any(not p for p in prompt_list):
            raise HTTPException(status_code=400, detail="All prompts must be non-empty strings.")

    duration_specs = sum(x is not None for x in (req.duration, req.durations, req.num_frames))
    if duration_specs > 1:
        raise HTTPException(
            status_code=400,
            detail="Provide at most one of 'duration', 'durations', or 'num_frames'.",
        )

    if req.num_frames is not None:
        if isinstance(req.num_frames, int):
            frame_list = [req.num_frames] * len(prompt_list)
        else:
            frame_list = list(req.num_frames)
            if len(frame_list) != len(prompt_list):
                raise HTTPException(
                    status_code=400,
                    detail=f"len(num_frames)={len(frame_list)} must match len(prompts)={len(prompt_list)}.",
                )
        for f in frame_list:
            if f < 1 or f > 450:
                raise HTTPException(status_code=400, detail=f"Each frame count must be between 1 and 450, got {f}.")
    elif req.durations is not None:
        if len(req.durations) != len(prompt_list):
            raise HTTPException(
                status_code=400,
                detail=f"len(durations)={len(req.durations)} must match len(prompts)={len(prompt_list)}.",
            )
        for d in req.durations:
            if d < 0.5 or d > 15.0:
                raise HTTPException(status_code=400, detail=f"Each duration must be between 0.5 and 15.0s, got {d}.")
        frame_list = [max(1, int(round(d * fps))) for d in req.durations]
    else:
        d = req.duration if req.duration is not None else 3.0
        frame_list = [max(1, int(round(d * fps)))] * len(prompt_list)

    if multi_prompt:
        if len(prompt_list) > 1 and num_transition_frames >= min(frame_list):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"num_transition_frames ({num_transition_frames}) must be less than "
                    f"the shortest segment ({min(frame_list)} frames)."
                ),
            )
        total_frames = sum(frame_list)
        expected_batch = req.num_samples
    else:
        if len(prompt_list) > 1 and req.num_samples not in (1, len(prompt_list)):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"With multi_prompt=False and {len(prompt_list)} prompts, Kimodo generates one sample per prompt; "
                    f"omit num_samples or set num_samples={len(prompt_list)}."
                ),
            )
        total_frames = max(frame_list)
        expected_batch = len(prompt_list) if len(prompt_list) > 1 else req.num_samples

    return prompt_list, frame_list, total_frames, expected_batch, is_promptless


def _resolve_cfg(
    cfg_type: Optional[str],
    cfg_weight: Optional[Union[float, list[float]]],
    *,
    is_promptless: bool = False,
) -> dict[str, Any]:
    if cfg_type == "nocfg":
        if cfg_weight is not None:
            raise HTTPException(status_code=400, detail="cfg_weight cannot be set when cfg_type='nocfg'.")
        return {"cfg_type": "nocfg"}

    if cfg_type == "regular":
        if isinstance(cfg_weight, list):
            if len(cfg_weight) != 1:
                raise HTTPException(status_code=400, detail="cfg_type='regular' requires a single float cfg_weight.")
            weight = float(cfg_weight[0])
        elif cfg_weight is not None:
            weight = float(cfg_weight)
        else:
            raise HTTPException(status_code=400, detail="cfg_type='regular' requires cfg_weight.")
        return {"cfg_type": "regular", "cfg_weight": weight}

    if cfg_type == "separated":
        if cfg_weight is None:
            weights = [2.0, 2.0]
        elif not isinstance(cfg_weight, list) or len(cfg_weight) != 2:
            raise HTTPException(
                status_code=400,
                detail="cfg_type='separated' requires a 2-element list [text_weight, constraint_weight].",
            )
        else:
            weights = [float(cfg_weight[0]), float(cfg_weight[1])]
        if is_promptless:
            weights[0] = 0.0
        return {"cfg_type": "separated", "cfg_weight": weights}

    if cfg_weight is None:
        return {}
    if isinstance(cfg_weight, (int, float)):
        return {"cfg_type": "regular", "cfg_weight": float(cfg_weight)}
    if isinstance(cfg_weight, list):
        if len(cfg_weight) == 1:
            return {"cfg_type": "regular", "cfg_weight": float(cfg_weight[0])}
        if len(cfg_weight) == 2:
            weights = [float(cfg_weight[0]), float(cfg_weight[1])]
            if is_promptless:
                weights[0] = 0.0
            return {"cfg_type": "separated", "cfg_weight": weights}
    raise HTTPException(
        status_code=400,
        detail="cfg_weight must be a float (regular) or 2-element list [text_weight, constraint_weight] (separated).",
    )


def _neutral_pose_arrays(skeleton) -> tuple[np.ndarray, np.ndarray]:
    nbjoints = int(skeleton.nbjoints)
    root_idx = int(getattr(skeleton, "root_idx", 0))
    local_rot_mats = np.broadcast_to(np.eye(3, dtype=np.float32), (1, nbjoints, 3, 3)).copy()
    root_positions = np.zeros((1, 3), dtype=np.float32)

    neutral = getattr(skeleton, "neutral_joints", None)
    if neutral is not None:
        if hasattr(neutral, "detach"):
            neutral_np = neutral.detach().cpu().numpy()
        elif hasattr(neutral, "numpy"):
            neutral_np = neutral.numpy()
        elif isinstance(neutral, np.ndarray):
            neutral_np = neutral
        else:
            neutral_np = None

        if neutral_np is not None:
            neutral_arr = np.asarray(neutral_np, dtype=np.float32)
            if neutral_arr.ndim == 2 and neutral_arr.shape[0] > root_idx and neutral_arr.shape[1] == 3:
                root_positions = neutral_arr[root_idx : root_idx + 1].copy()
            elif neutral_arr.ndim == 3 and neutral_arr.shape[1] > root_idx and neutral_arr.shape[2] == 3:
                root_positions = neutral_arr[0, root_idx : root_idx + 1].copy()

    return local_rot_mats, root_positions


def _validate_target_position(target_position: list[float], constraint_type: str) -> list[float]:
    if not isinstance(target_position, list) or len(target_position) != 3:
        raise HTTPException(
            status_code=400,
            detail=f"{constraint_type}: keyframe target_position must be a 3-element list [x, y, z].",
        )
    coords: list[float] = []
    for val in target_position:
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise HTTPException(
                status_code=400,
                detail=f"{constraint_type}: keyframe target_position must contain 3 finite floats [x, y, z].",
            )
        coords.append(float(val))
    return coords


def _resolve_primary_ee_joint_idx(
    skeleton,
    constraint_type: str,
    constraint_cls: Any,
    joint_names: Optional[list[str]],
) -> int:
    bone_index = getattr(skeleton, "bone_index", {}) or {}
    candidates = list(joint_names) if joint_names else list(getattr(constraint_cls, "joint_names", []) or [])
    for name in candidates:
        if name in bone_index:
            return int(bone_index[name])

    attr_prefix = constraint_type.replace("-", "_")
    for attr in (f"{attr_prefix}_idx", f"{attr_prefix}_joint_idx"):
        idx = getattr(skeleton, attr, None)
        if isinstance(idx, int):
            return idx

    raise HTTPException(
        status_code=400,
        detail=f"{constraint_type}: could not resolve primary end-effector joint on skeleton.",
    )


def _fk_from_pose_entries(
    model,
    device: str,
    entries: list[tuple[int, np.ndarray, np.ndarray]],
) -> tuple[torch.device | str, torch.Tensor, torch.Tensor, torch.Tensor]:
    skel_device = model.skeleton.neutral_joints.device if hasattr(model.skeleton, "neutral_joints") else device
    indices = torch.tensor([e[0] for e in entries], dtype=torch.long, device=skel_device)

    converted_lrms = []
    for _, lrm_np, _ in entries:
        lrm_t = torch.from_numpy(lrm_np).to(device=skel_device, dtype=torch.float32)
        try:
            lrm_t = _convert_constraint_local_rots_to_skeleton(lrm_t, model.skeleton)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        converted_lrms.append(lrm_t[0])

    local_rot_mats_t = torch.stack(converted_lrms, dim=0)
    root_positions_np = np.concatenate([e[2] for e in entries], axis=0)
    root_positions_t = torch.from_numpy(root_positions_np).to(device=skel_device, dtype=torch.float32)

    global_rots, global_pos, _ = model.skeleton.fk(local_rot_mats_t, root_positions_t)
    return skel_device, indices, global_pos, global_rots


def _build_constraints(
    model,
    device: str,
    total_frames: int,
    start_pose: Optional[Union[str, PoseRef]],
    end_pose: Optional[Union[str, PoseRef]],
    constraints: Optional[list[ConstraintInput]],
) -> list:
    result: list = []

    if start_pose is not None or end_pose is not None:
        entries: list[tuple[int, np.ndarray, np.ndarray]] = []
        if start_pose is not None:
            lrm, rp = _load_pose_ref(start_pose)
            entries.append((0, lrm, rp))
        if end_pose is not None:
            end_idx = total_frames - 1
            if start_pose is not None and end_idx == 0:
                raise HTTPException(status_code=400, detail="Cannot pin both start_pose and end_pose on a 1-frame motion.")
            lrm, rp = _load_pose_ref(end_pose)
            entries.append((end_idx, lrm, rp))

        _, indices, global_pos, global_rots = _fk_from_pose_entries(model, device, entries)
        result.append(
            FullBodyConstraintSet(
                model.skeleton,
                frame_indices=indices,
                global_joints_positions=global_pos,
                global_joints_rots=global_rots,
            ).to(device)
        )

    skel_device = model.skeleton.neutral_joints.device if hasattr(model.skeleton, "neutral_joints") else device
    for item in constraints or []:
        if isinstance(item, Root2DConstraint):
            resolved = _resolve_frame_indices(item.frame_indices, total_frames)
            if len(item.smooth_root_2d) != len(resolved):
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"root2d: len(smooth_root_2d)={len(item.smooth_root_2d)} "
                        f"must match len(frame_indices)={len(resolved)}."
                    ),
                )
            for pt in item.smooth_root_2d:
                if len(pt) not in (2, 3):
                    raise HTTPException(status_code=400, detail="root2d: each smooth_root_2d point must have 2 or 3 values.")
            if item.global_root_heading is not None and item.heading_angles is not None:
                raise HTTPException(
                    status_code=400,
                    detail="root2d: provide either 'global_root_heading' or 'heading_angles', not both.",
                )

            heading_t = None
            if item.heading_angles is not None:
                if len(item.heading_angles) != len(resolved):
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"root2d: len(heading_angles)={len(item.heading_angles)} "
                            f"must match len(frame_indices)={len(resolved)}."
                        ),
                    )
                angles_t = torch.tensor(item.heading_angles, dtype=torch.float32, device=skel_device)
                heading_t = torch.stack([torch.cos(angles_t), torch.sin(angles_t)], dim=-1)
            elif item.global_root_heading is not None:
                if len(item.global_root_heading) != len(resolved):
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"root2d: len(global_root_heading)={len(item.global_root_heading)} "
                            f"must match len(frame_indices)={len(resolved)}."
                        ),
                    )
                for vec in item.global_root_heading:
                    if len(vec) != 2:
                        raise HTTPException(
                            status_code=400,
                            detail="root2d: each global_root_heading entry must be [cos(theta), sin(theta)].",
                        )
                heading_t = torch.tensor(item.global_root_heading, dtype=torch.float32, device=skel_device)

            result.append(
                Root2DConstraintSet(
                    model.skeleton,
                    frame_indices=torch.tensor(resolved, dtype=torch.long, device=skel_device),
                    smooth_root_2d=torch.tensor(item.smooth_root_2d, dtype=torch.float32, device=skel_device),
                    global_root_heading=heading_t,
                ).to(device)
            )
            continue

        # FullBodyConstraint or EndEffectorConstraint
        extra_kwargs: dict[str, Any] = {}
        if item.type == "end-effector":
            if not item.joint_names:
                raise HTTPException(status_code=400, detail="end-effector constraint requires non-empty 'joint_names'.")
            unknown = [j for j in item.joint_names if j not in model.skeleton.bone_index]
            if unknown:
                raise HTTPException(status_code=400, detail=f"Unknown joint_names for skeleton: {unknown}")
            extra_kwargs["joint_names"] = item.joint_names

        has_keyframes = item.keyframes is not None
        has_native = (
            item.frame_indices is not None
            and item.local_joints_rot is not None
            and item.root_positions is not None
        )
        if has_keyframes == has_native:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"{item.type}: provide either 'keyframes' OR native "
                    "('frame_indices', 'local_joints_rot', 'root_positions')."
                ),
            )

        cls = TYPE_TO_CLASS[item.type]
        is_fullbody = isinstance(item, FullBodyConstraint)
        if has_keyframes:
            if not item.keyframes:
                raise HTTPException(status_code=400, detail=f"{item.type}: 'keyframes' must not be empty.")
            resolved = _resolve_frame_indices([kf.frame for kf in item.keyframes], total_frames)
            entries = []
            validated_targets: list[Optional[list[float]]] = []
            for frame_idx, kf in zip(resolved, item.keyframes):
                if is_fullbody:
                    if kf.pose is None:
                        raise HTTPException(
                            status_code=400,
                            detail="fullbody: every keyframe must provide 'pose'.",
                        )
                    if kf.target_position is not None:
                        raise HTTPException(
                            status_code=400,
                            detail="fullbody: 'target_position' is only supported on end-effector constraints.",
                        )
                    lrm, rp = _load_pose_ref(kf.pose)
                    validated_targets.append(None)
                else:
                    if kf.pose is None and kf.target_position is None:
                        raise HTTPException(
                            status_code=400,
                            detail=f"{item.type}: keyframe must provide at least one of 'pose' or 'target_position'.",
                        )
                    target_xyz = (
                        _validate_target_position(kf.target_position, item.type)
                        if kf.target_position is not None
                        else None
                    )
                    validated_targets.append(target_xyz)
                    if kf.pose is not None:
                        lrm, rp = _load_pose_ref(kf.pose)
                    else:
                        lrm, rp = _neutral_pose_arrays(model.skeleton)
                entries.append((frame_idx, lrm, rp))

            _, indices_t, global_pos, global_rots = _fk_from_pose_entries(model, device, entries)

            if not is_fullbody and any(t is not None for t in validated_targets):
                primary_ee_joint_idx = _resolve_primary_ee_joint_idx(
                    model.skeleton,
                    item.type,
                    cls,
                    item.joint_names if isinstance(item, EndEffectorConstraint) else None,
                )
                global_pos_np = np.array(
                    global_pos.detach().cpu().numpy() if hasattr(global_pos, "detach") else global_pos,
                    dtype=np.float32,
                    copy=True,
                )
                for idx, target_xyz in enumerate(validated_targets):
                    if target_xyz is not None:
                        target_arr = np.asarray(target_xyz, dtype=np.float32)
                        delta = target_arr - global_pos_np[idx, primary_ee_joint_idx]
                        global_pos_np[idx] = global_pos_np[idx] + delta
                global_pos = torch.from_numpy(global_pos_np).to(device=skel_device, dtype=torch.float32)

            smooth_root_2d_t = None
            if any(kf.smooth_root_2d is not None for kf in item.keyframes):
                fallback_root = global_pos[:, model.skeleton.root_idx, [0, 2]]
                rows = []
                for idx, kf in enumerate(item.keyframes):
                    if kf.smooth_root_2d is not None:
                        if len(kf.smooth_root_2d) != 2:
                            raise HTTPException(
                                status_code=400,
                                detail=f"{item.type}: keyframe smooth_root_2d must have 2 values [x, z].",
                            )
                        rows.append(torch.tensor(kf.smooth_root_2d, dtype=torch.float32, device=skel_device))
                    else:
                        rows.append(fallback_root[idx])
                smooth_root_2d_t = torch.stack(rows, dim=0)

            try:
                c_obj = cls(
                    model.skeleton,
                    frame_indices=indices_t,
                    global_joints_positions=global_pos,
                    global_joints_rots=global_rots,
                    smooth_root_2d=smooth_root_2d_t,
                    **extra_kwargs,
                ).to(device)
            except (ValueError, RuntimeError, AssertionError) as exc:
                raise HTTPException(status_code=400, detail=f"{item.type}: {exc}") from exc
            result.append(c_obj)
        else:
            assert item.frame_indices is not None
            assert item.local_joints_rot is not None
            assert item.root_positions is not None
            resolved = _resolve_frame_indices(item.frame_indices, total_frames)
            if len(item.local_joints_rot) != len(resolved) or len(item.root_positions) != len(resolved):
                raise HTTPException(
                    status_code=400,
                    detail=f"{item.type}: local_joints_rot and root_positions lengths must match frame_indices.",
                )
            if item.smooth_root_2d is not None and len(item.smooth_root_2d) != len(resolved):
                raise HTTPException(
                    status_code=400,
                    detail=f"{item.type}: smooth_root_2d length must match frame_indices.",
                )
            dico: dict[str, Any] = {
                "type": item.type,
                "frame_indices": resolved,
                "local_joints_rot": item.local_joints_rot,
                "root_positions": item.root_positions,
            }
            if item.smooth_root_2d is not None:
                dico["smooth_root_2d"] = item.smooth_root_2d
            if item.type == "end-effector":
                dico["joint_names"] = item.joint_names
            try:
                c_obj = cls.from_dict(model.skeleton, dico).to(device)
            except (ValueError, RuntimeError, KeyError, AssertionError) as exc:
                raise HTTPException(status_code=400, detail=f"{item.type}: {exc}") from exc
            result.append(c_obj)

    return result


def _get_output_skeleton(model, device: str):
    sk = model.skeleton
    if isinstance(sk, SOMASkeleton30):
        sk77 = sk.somaskel77
        target = torch.device(device) if device else None
        nj = getattr(sk77, "neutral_joints", None)
        if target is not None and (nj is None or nj.device != target):
            sk77 = sk77.to(device)
        return sk77
    return sk


def _resolve_skeleton_name(sk, resolved_model: Optional[str] = None) -> str:
    cls_name = type(sk).__name__.lower()
    nbjoints = int(getattr(sk, "nbjoints", 0))
    model_lower = (resolved_model or "").lower()
    if "soma" in cls_name or "soma" in model_lower:
        if nbjoints == 77 or "77" in cls_name:
            return "soma_77"
        if nbjoints == 30 or "30" in cls_name:
            return "soma_30"
        return f"soma_{nbjoints}" if nbjoints else "soma"
    if "smplx" in cls_name or "smplx" in model_lower:
        return "smplx"
    if "smplh" in cls_name or "smplh" in model_lower:
        return f"smplh_{nbjoints}" if nbjoints else "smplh"
    if "g1" in cls_name or "g1" in model_lower:
        return "unitree_g1"
    return f"{cls_name}_{nbjoints}" if nbjoints else cls_name


def _infer_default_num_joints(model_name: str) -> int:
    lower = (model_name or "").lower()
    if "soma" in lower:
        return 77
    if "smplx" in lower:
        return 22
    if "g1" in lower:
        return 34
    return 0


@app.get("/health")
def health():
    model = _STATE["model"]
    device = _STATE["device"] or _default_accelerator()
    alloc_mb, total_mb, gpu_name = _vram_stats(device)
    output_sk = _get_output_skeleton(model, device) if model is not None else None
    active_model = _STATE["resolved_model"] or os.environ.get("KIMODO_MODEL") or DEFAULT_MODEL
    startup = _startup_snapshot()
    if model is not None:
        status = "ready"
        startup_out = {
            "stage": "ready",
            "message": "Ready",
            "elapsed_secs": startup["elapsed_secs"],
            "error": None,
        }
    elif startup["error"] is not None:
        status = "error"
        startup_out = startup
    else:
        status = "loading"
        startup_out = startup

    return {
        "status": status,
        "api_version": API_VERSION,
        "provider": PROVIDER_ID,
        "model": active_model,
        "available_models": list(AVAILABLE_MODELS),
        "device": device,
        "backend": "xpu" if _xpu_active else ("cuda" if device.startswith("cuda") else "cpu"),
        "gpu": gpu_name,
        "int8_text_encoder": _use_int8_gpu,
        "quantization": _active_quant,
        "fps": float(model.fps) if model is not None else 30.0,
        "num_joints": int(output_sk.nbjoints) if output_sk is not None else _infer_default_num_joints(active_model),
        "vram_allocated_mb": round(alloc_mb, 1),
        "vram_total_mb": round(total_mb, 1),
        "startup": startup_out,
        "capabilities": dict(CAPABILITIES),
    }


@app.get("/skeleton")
def skeleton_info():
    model = _STATE["model"]
    if model is None:
        startup = _startup_snapshot()
        detail = (
            f"Startup failed: {startup['error']}"
            if startup["error"] is not None
            else f"Model is still loading ({startup['stage']}): {startup['message']}"
        )
        raise HTTPException(status_code=503, detail=detail)
    sk = _get_output_skeleton(model, _STATE["device"])
    joint_names = list(getattr(sk, "bone_order_names", []))
    joint_parents = [int(p) for p in sk.joint_parents.tolist()]
    return {
        "skeleton_name": _resolve_skeleton_name(sk, _STATE["resolved_model"]),
        "fps": float(model.fps),
        "num_joints": int(sk.nbjoints),
        "root_idx": int(sk.root_idx),
        "joint_names": joint_names,
        "joint_parents": joint_parents,
        "coordinate_system": dict(COORDINATE_SYSTEM),
        "constraint_types": list(TYPE_TO_CLASS.keys()),
        "end_effector_presets": {
            k: list(cls.joint_names)
            for k, cls in TYPE_TO_CLASS.items()
            if hasattr(cls, "joint_names")
        },
    }


@app.get("/files")
def list_files():
    files = sorted(
        (p.name for p in OUTPUT_DIR.iterdir() if p.is_file() and p.suffix in (".bvh", ".npz")),
    )
    return {"output_dir": str(OUTPUT_DIR), "files": files}


@app.get("/files/{filename}")
def download_file(filename: str):
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    target = (OUTPUT_DIR / filename).resolve()
    if target.parent != OUTPUT_DIR.resolve() or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    media_type = "text/plain; charset=utf-8" if target.suffix == ".bvh" else "application/octet-stream"
    return FileResponse(path=target, media_type=media_type, filename=target.name)


@app.get("/poses")
def list_poses():
    poses = [
        {"name": p.stem, "file": p.name}
        for p in sorted(POSES_DIR.iterdir(), key=lambda path: path.stem)
        if p.is_file() and p.suffix == ".npz"
    ]
    return {"poses_dir": str(POSES_DIR), "poses": poses}


@app.post("/poses")
def save_pose(req: SavePoseRequest):
    name = _validate_pose_name(req.name)
    source_path = _validate_output_npz(req.file)
    raw = load_kimodo_npz(str(source_path))
    single = _extract_single_frame(raw, req.frame)
    target = POSES_DIR / f"{name}.npz"
    save_kimodo_npz(str(target), single)
    return {
        "name": name,
        "file": target.name,
        "source_file": req.file,
        "frame": req.frame,
        "num_joints": int(single["local_rot_mats"].shape[1]),
    }


@app.post("/poses/upload")
async def upload_pose(
    name: str = Form(...),
    file: UploadFile = File(...),
    frame: int = Form(0),
    frame_count: int = Form(1),
):
    valid_name = _validate_pose_name(name)
    if frame_count < 1:
        raise HTTPException(status_code=400, detail=f"frame_count must be >= 1, got {frame_count}.")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as npz:
            raw = {k: np.asarray(npz[k]) for k in npz.files}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid .npz file: {exc}") from exc

    sliced = _extract_frames(raw, frame, frame_count=frame_count)
    target = POSES_DIR / f"{valid_name}.npz"
    save_kimodo_npz(str(target), sliced)
    return {
        "name": valid_name,
        "file": target.name,
        "frame": frame,
        "frame_count": int(sliced["local_rot_mats"].shape[0]),
        "num_joints": int(sliced["local_rot_mats"].shape[1]),
    }


@app.delete("/poses/{name}")
def delete_pose(name: str):
    valid_name = _validate_pose_name(name)
    target = (POSES_DIR / f"{valid_name}.npz").resolve()
    if target.parent != POSES_DIR.resolve() or not target.is_file():
        raise HTTPException(status_code=404, detail=f"Saved pose not found: {valid_name}")
    target.unlink()
    return {"deleted": valid_name}


def _slice_sample(output: dict[str, Any], index: int, batch_size: int) -> dict[str, Any]:
    return {
        k: (v[index] if hasattr(v, "shape") and len(v.shape) > 0 and v.shape[0] == batch_size else v)
        for k, v in output.items()
    }


def _canonicalize_npz_sample(
    output: dict[str, Any],
    index: int,
    batch_size: int,
    expected_num_joints: int,
    root_idx: int = 0,
) -> dict[str, np.ndarray]:
    sliced = _slice_sample(output, index, batch_size)
    canonical: dict[str, np.ndarray] = {}
    for key, value in sliced.items():
        arr = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
        if arr.dtype.kind not in ("b", "i", "u", "f"):
            continue
        # Drop joint-indexed arrays whose joint count mismatches the output skeleton
        # (e.g. Kimodo SOMA77's posed_joints_norootpos which stays at 30 joints).
        if arr.ndim >= 3 and arr.shape[1] != expected_num_joints:
            continue
        if key == "foot_contacts":
            canonical[key] = arr.astype(np.bool_, copy=False)
        elif arr.dtype.kind == "f":
            canonical[key] = arr.astype(np.float32, copy=False)
        else:
            canonical[key] = arr

    if "root_positions" not in canonical and "posed_joints" in canonical:
        canonical["root_positions"] = canonical["posed_joints"][:, root_idx, :].astype(np.float32, copy=False)

    for float_key in ("posed_joints", "root_positions", "local_rot_mats", "global_rot_mats"):
        if float_key in canonical:
            canonical[float_key] = canonical[float_key].astype(np.float32, copy=False)

    return canonical


def _save_sample_files(
    output: dict[str, Any],
    index: int,
    batch_size: int,
    stem: str,
    model,
    sk,
    device: str,
    standard_tpose: bool,
    *,
    include_bvh: bool = False,
) -> tuple[Optional[str], str]:
    npz_name = f"{stem}.npz"
    canonical = _canonicalize_npz_sample(
        output,
        index,
        batch_size,
        expected_num_joints=int(sk.nbjoints),
        root_idx=int(sk.root_idx),
    )
    save_kimodo_npz(str(OUTPUT_DIR / npz_name), canonical)

    bvh_name: Optional[str] = None
    if include_bvh:
        bvh_name = f"{stem}.bvh"
        with _STATE["lock"]:
            try:
                with _inference_ctx():
                    joints_pos = torch.from_numpy(output["posed_joints"][index]).to(device)
                    joints_rot = torch.from_numpy(output["global_rot_mats"][index]).to(device)
                    local_rot_mats = global_rots_to_local_rots(joints_rot, sk)
                    root_positions = joints_pos[:, sk.root_idx, :]
                    save_motion_bvh(
                        str(OUTPUT_DIR / bvh_name),
                        local_rot_mats,
                        root_positions,
                        skeleton=sk,
                        fps=model.fps,
                        standard_tpose=standard_tpose,
                    )
            finally:
                _empty_cache(device)
    return bvh_name, npz_name


def _build_json_sample(output: dict[str, Any], index: int, root_idx: int = 0) -> dict[str, Any]:
    local_rots = output["local_rot_mats"][index]
    posed_joints = output["posed_joints"][index]
    root_positions = (
        output["root_positions"][index]
        if "root_positions" in output
        else posed_joints[:, root_idx, :]
    )
    quats_xyzw = Rotation.from_matrix(local_rots.reshape(-1, 3, 3)).as_quat().reshape(
        local_rots.shape[0], local_rots.shape[1], 4
    )
    sample: dict[str, Any] = {
        "num_frames": int(local_rots.shape[0]),
        "root_positions": np.round(root_positions, 5).tolist(),
        "posed_joints": np.round(posed_joints, 5).tolist(),
        "local_rot_quats_xyzw": np.round(quats_xyzw, 5).tolist(),
    }
    if "foot_contacts" in output:
        sample["foot_contacts"] = np.asarray(output["foot_contacts"][index], dtype=np.bool_).tolist()
    if "smooth_root_pos" in output:
        sample["smooth_root_pos"] = np.round(output["smooth_root_pos"][index], 5).tolist()
    if "global_root_heading" in output:
        sample["global_root_heading"] = np.round(output["global_root_heading"][index], 5).tolist()
    return sample


@app.post("/generate")
def generate(req: GenerateRequest, request: Request):
    model = _STATE["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Model is still loading.")

    opts = _resolve_generate_options(req)
    device = _STATE["device"]
    prompt_list, frame_list, total_frames, expected_batch, is_promptless = _resolve_prompts_and_frames(
        req,
        float(model.fps),
        multi_prompt=opts["multi_prompt"],
        num_transition_frames=opts["num_transition_frames"],
        mode=opts["mode"],
        has_conditioning=opts["has_conditioning"],
    )
    cfg_kwargs = _resolve_cfg(opts["cfg_type"], opts["cfg_weight"], is_promptless=is_promptless)

    if expected_batch > 1 and req.format in ("bvh", "npz"):
        raise HTTPException(
            status_code=400,
            detail="Use format='links' or format='json' when generating multiple samples.",
        )

    first_heading_angle = opts["first_heading_angle"]
    if isinstance(first_heading_angle, list) and len(first_heading_angle) != expected_batch:
        raise HTTPException(
            status_code=400,
            detail=f"len(first_heading_angle)={len(first_heading_angle)} must match batch size {expected_batch}.",
        )

    with _STATE["lock"]:
        first_heading_t = None
        constraint_lst = None
        try:
            with _inference_ctx():
                if first_heading_angle is not None:
                    if isinstance(first_heading_angle, list):
                        first_heading_t = torch.tensor(first_heading_angle, dtype=torch.float32, device=device)
                    else:
                        first_heading_t = torch.tensor(float(first_heading_angle), dtype=torch.float32, device=device)

                constraint_lst = _build_constraints(
                    model,
                    device,
                    total_frames,
                    req.start_pose,
                    req.end_pose,
                    req.constraints,
                )
                t0 = time.perf_counter()
                if req.seed is not None:
                    seed_everything(req.seed)

                use_postprocess = False if "g1" in (_STATE["resolved_model"] or "") else opts["post_processing"]
                model_kwargs: dict[str, Any] = {
                    "constraint_lst": constraint_lst,
                    "num_denoising_steps": opts["steps"],
                    "num_transition_frames": opts["num_transition_frames"],
                    "post_processing": use_postprocess,
                    "root_margin": opts["root_margin"],
                    "return_numpy": True,
                    **cfg_kwargs,
                }
                if first_heading_t is not None:
                    model_kwargs["first_heading_angle"] = first_heading_t

                if is_promptless:
                    model_kwargs["multi_prompt"] = False
                    model_kwargs["num_samples"] = req.num_samples
                    call_prompts = ""
                    call_frames = frame_list[0]
                elif opts["multi_prompt"]:
                    model_kwargs["multi_prompt"] = True
                    model_kwargs["num_samples"] = req.num_samples
                    call_prompts: Union[str, list[str]] = prompt_list
                    call_frames: Union[int, list[int]] = frame_list
                elif len(prompt_list) == 1:
                    model_kwargs["multi_prompt"] = False
                    model_kwargs["num_samples"] = req.num_samples
                    call_prompts = prompt_list[0]
                    call_frames = frame_list[0]
                else:
                    model_kwargs["multi_prompt"] = False
                    call_prompts = prompt_list
                    call_frames = frame_list

                output = model(
                    call_prompts,
                    call_frames,
                    **model_kwargs,
                )
                _sync_device(device)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
        finally:
            constraint_lst = None
            first_heading_t = None
            gc.collect()
            _empty_cache(device)

    sk = _get_output_skeleton(model, device)
    resolved_model = _STATE["resolved_model"]
    skeleton_name = _resolve_skeleton_name(sk, resolved_model)
    batch_size = int(output["posed_joints"].shape[0])
    num_frames_out = int(output["posed_joints"].shape[1])
    primary_prompt = prompt_list[0] if len(prompt_list) == 1 else " | ".join(prompt_list)
    headers = {
        "X-Generation-Time-Ms": f"{elapsed_ms:.1f}",
        "X-Motion-Provider": PROVIDER_ID,
        "X-Motion-Model": str(resolved_model or ""),
        "X-Motion-Fps": str(float(model.fps)),
        "X-Motion-Num-Frames": str(num_frames_out),
        "X-Motion-Skeleton": skeleton_name,
    }

    stem = re.sub(r"[^a-zA-Z0-9_-]", "_", req.filename) if req.filename else ""
    if not stem:
        stem = f"motion_{int(time.time())}_{uuid.uuid4().hex[:6]}"

    if req.format == "links":
        base = str(request.base_url).rstrip("/")
        include_bvh = opts["include_bvh"]

        if batch_size == 1:
            bvh_name, npz_name = _save_sample_files(
                output,
                0,
                batch_size,
                stem,
                model,
                sk,
                device,
                opts["bvh_standard_tpose"],
                include_bvh=include_bvh,
            )
            payload = {
                "id": stem,
                "provider": PROVIDER_ID,
                "model": resolved_model,
                "prompt": primary_prompt,
                "fps": float(model.fps),
                "num_frames": num_frames_out,
                "generation_time_ms": round(elapsed_ms, 1),
                "npz_url": f"{base}/files/{npz_name}",
                "local_npz": npz_name,
                "bvh_url": f"{base}/files/{bvh_name}" if bvh_name is not None else None,
                "local_bvh": bvh_name,
            }
            return JSONResponse(content=payload, headers=headers)

        samples = []
        for idx in range(batch_size):
            sample_stem = f"{stem}_{idx}"
            bvh_name, npz_name = _save_sample_files(
                output,
                idx,
                batch_size,
                sample_stem,
                model,
                sk,
                device,
                opts["bvh_standard_tpose"],
                include_bvh=include_bvh,
            )
            samples.append(
                {
                    "sample_index": idx,
                    "id": sample_stem,
                    "num_frames": num_frames_out,
                    "npz_url": f"{base}/files/{npz_name}",
                    "local_npz": npz_name,
                    "bvh_url": f"{base}/files/{bvh_name}" if bvh_name is not None else None,
                    "local_bvh": bvh_name,
                }
            )
        payload = {
            "id": stem,
            "provider": PROVIDER_ID,
            "model": resolved_model,
            "prompts": prompt_list,
            "fps": float(model.fps),
            "num_samples": batch_size,
            "generation_time_ms": round(elapsed_ms, 1),
            "samples": samples,
        }
        return JSONResponse(content=payload, headers=headers)

    if req.format == "bvh":
        with tempfile.NamedTemporaryFile(suffix=".bvh", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            with _STATE["lock"]:
                try:
                    with _inference_ctx():
                        joints_pos = torch.from_numpy(output["posed_joints"][0]).to(device)
                        joints_rot = torch.from_numpy(output["global_rot_mats"][0]).to(device)
                        local_rot_mats = global_rots_to_local_rots(joints_rot, sk)
                        root_positions = joints_pos[:, sk.root_idx, :]
                        save_motion_bvh(
                            tmp_path,
                            local_rot_mats,
                            root_positions,
                            skeleton=sk,
                            fps=model.fps,
                            standard_tpose=opts["bvh_standard_tpose"],
                        )
                finally:
                    _empty_cache(device)
            with open(tmp_path, "rb") as f:
                data = f.read()
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        headers["Content-Disposition"] = 'attachment; filename="motion.bvh"'
        return Response(content=data, media_type="text/plain; charset=utf-8", headers=headers)

    if req.format == "npz":
        canonical = _canonicalize_npz_sample(
            output,
            0,
            batch_size,
            expected_num_joints=int(sk.nbjoints),
            root_idx=int(sk.root_idx),
        )
        buf = io.BytesIO()
        np.savez(buf, **canonical)
        headers["Content-Disposition"] = 'attachment; filename="motion.npz"'
        return Response(content=buf.getvalue(), media_type="application/octet-stream", headers=headers)

    joint_names = list(getattr(sk, "bone_order_names", []))
    joint_parents = [int(p) for p in sk.joint_parents.tolist()]
    root_idx = int(sk.root_idx)
    if batch_size == 1:
        sample = _build_json_sample(output, 0, root_idx=root_idx)
        payload = {
            "id": stem,
            "provider": PROVIDER_ID,
            "model": resolved_model,
            "prompt": primary_prompt,
            "fps": float(model.fps),
            "generation_time_ms": round(elapsed_ms, 1),
            "joint_names": joint_names,
            "joint_parents": joint_parents,
            **sample,
        }
        return JSONResponse(content=payload, headers=headers)

    payload = {
        "id": stem,
        "provider": PROVIDER_ID,
        "model": resolved_model,
        "prompts": prompt_list,
        "fps": float(model.fps),
        "num_samples": batch_size,
        "generation_time_ms": round(elapsed_ms, 1),
        "joint_names": joint_names,
        "joint_parents": joint_parents,
        "samples": [
            {"sample_index": idx, **_build_json_sample(output, idx, root_idx=root_idx)}
            for idx in range(batch_size)
        ],
    }
    return JSONResponse(content=payload, headers=headers)


if __name__ == "__main__":
    host = os.environ.get("KIMODO_HOST") or "0.0.0.0"
    port = int(os.environ.get("KIMODO_PORT") or "8000")
    uvicorn.run(app, host=host, port=port, log_level="info")
