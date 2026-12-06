"""FastAPI server keeping Kimodo + INT8 LLM2Vec warm on GPU (Intel XPU or NVIDIA CUDA)."""

from __future__ import annotations

import os
import re
import sys
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

# Prevent any CWD/mount containing a bare `kimodo/` git-clone folder from shadowing the installed package.
sys.path = [
    p for p in sys.path
    if not (os.path.isdir(os.path.join(p or ".", "kimodo")) and not os.path.isfile(os.path.join(p or ".", "kimodo", "__init__.py")))
]

from xpu_cuda_shim import install_xpu_cuda_shim, patch_tensor_factories

_xpu_active = install_xpu_cuda_shim()
import kimodo  # noqa: E402, F401
patch_tensor_factories()

from int8_text_encoder import (  # noqa: E402
    DEFAULT_INT8_CACHE_DIR,
    _default_accelerator,
    install_int8_text_encoder_patch,
    int8_cache_exists,
)

_use_int8_gpu = (
    os.environ.get("KIMODO_INT8_GPU", os.environ.get("KIMODO_INT8_XPU", "1")) != "0"
    and os.environ.get("TEXT_ENCODER_DEVICE", "").lower() != "cpu"
    and int8_cache_exists(DEFAULT_INT8_CACHE_DIR)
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
from fastapi import FastAPI, HTTPException, Request, Response  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from kimodo import DEFAULT_MODEL, load_model  # noqa: E402
from kimodo.exports.bvh import save_motion_bvh  # noqa: E402
from kimodo.exports.motion_io import save_kimodo_npz  # noqa: E402
from kimodo.skeleton import SOMASkeleton30, global_rots_to_local_rots  # noqa: E402
from kimodo.tools import seed_everything  # noqa: E402

OUTPUT_DIR = Path(os.environ.get("KIMODO_OUTPUT_DIR", "/data/outputs"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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


@asynccontextmanager
async def lifespan(_app: FastAPI):
    model_name = os.environ.get("KIMODO_MODEL", DEFAULT_MODEL)
    device = _default_accelerator()
    t0 = time.perf_counter()
    model, resolved = load_model(
        model_name,
        device=device,
        default_family="Kimodo",
        return_resolved_name=True,
    )
    _sync_device(device)
    _STATE["model"] = model
    _STATE["resolved_model"] = resolved
    _STATE["device"] = device
    print(f"[kimodo-api] Loaded {resolved} on {device} in {time.perf_counter() - t0:.2f}s", flush=True)
    yield
    _STATE["model"] = None


app = FastAPI(
    title="Kimodo Motion Generation API",
    version="1.0.0",
    lifespan=lifespan,
)


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="Text prompt describing the motion.")
    duration: float = Field(3.0, ge=0.5, le=15.0, description="Duration in seconds (0.5 - 15.0).")
    diffusion_steps: int = Field(50, ge=5, le=200, description="Number of denoising steps.")
    seed: Optional[int] = Field(None, description="Optional RNG seed.")
    post_processing: bool = Field(True, description="Apply foot-skating post-processing.")
    format: Literal["links", "bvh", "json", "npz"] = Field(
        "links",
        description="Output mode: links (saves .bvh + .npz and returns download URLs), bvh, json, or npz.",
    )
    filename: Optional[str] = Field(None, description="Optional filename stem when format='links'.")
    bvh_standard_tpose: bool = Field(False, description="Use standard T-pose rest pose for BVH.")


def _get_output_skeleton(model, device: str):
    sk = model.skeleton
    if isinstance(sk, SOMASkeleton30):
        sk = sk.somaskel77.to(device)
    return sk


@app.get("/health")
def health():
    model = _STATE["model"]
    device = _STATE["device"] or _default_accelerator()
    alloc_mb, total_mb, gpu_name = _vram_stats(device)
    return {
        "status": "ready" if model is not None else "loading",
        "model": _STATE["resolved_model"],
        "device": device,
        "backend": "xpu" if _xpu_active else ("cuda" if device.startswith("cuda") else "cpu"),
        "gpu": gpu_name,
        "int8_text_encoder": _use_int8_gpu,
        "fps": float(model.fps) if model is not None else None,
        "num_joints": int(model.skeleton.nbjoints) if model is not None else None,
        "vram_allocated_mb": round(alloc_mb, 1),
        "vram_total_mb": round(total_mb, 1),
    }


@app.get("/skeleton")
def skeleton_info():
    model = _STATE["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Model is still loading.")
    sk = _get_output_skeleton(model, _STATE["device"])
    joint_names = list(getattr(sk, "bone_order_names", []))
    joint_parents = [int(p) for p in sk.joint_parents.tolist()]
    return {
        "fps": float(model.fps),
        "num_joints": int(sk.nbjoints),
        "root_idx": int(sk.root_idx),
        "joint_names": joint_names,
        "joint_parents": joint_parents,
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


@app.post("/generate")
def generate(req: GenerateRequest, request: Request):
    model = _STATE["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Model is still loading.")

    device = _STATE["device"]
    num_frames = [max(1, int(round(req.duration * model.fps)))]

    with _STATE["lock"]:
        t0 = time.perf_counter()
        if req.seed is not None:
            seed_everything(req.seed)

        use_postprocess = False if "g1" in (_STATE["resolved_model"] or "") else req.post_processing
        output = model(
            [req.prompt],
            num_frames,
            constraint_lst=[],
            num_denoising_steps=req.diffusion_steps,
            num_samples=1,
            multi_prompt=True,
            num_transition_frames=5,
            post_processing=use_postprocess,
            return_numpy=True,
        )
        _sync_device(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    headers = {"X-Generation-Time-Ms": f"{elapsed_ms:.1f}"}

    if req.format == "links":
        stem = re.sub(r"[^a-zA-Z0-9_-]", "_", req.filename) if req.filename else ""
        if not stem:
            stem = f"motion_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        bvh_name = f"{stem}.bvh"
        npz_name = f"{stem}.npz"
        bvh_path = OUTPUT_DIR / bvh_name
        npz_path = OUTPUT_DIR / npz_name

        sk = _get_output_skeleton(model, device)
        joints_pos = torch.from_numpy(output["posed_joints"][0]).to(device)
        joints_rot = torch.from_numpy(output["global_rot_mats"][0]).to(device)
        local_rot_mats = global_rots_to_local_rots(joints_rot, sk)
        root_positions = joints_pos[:, sk.root_idx, :]
        save_motion_bvh(
            str(bvh_path),
            local_rot_mats,
            root_positions,
            skeleton=sk,
            fps=model.fps,
            standard_tpose=req.bvh_standard_tpose,
        )
        single = {
            k: (v[0] if hasattr(v, "shape") and len(v.shape) > 0 and v.shape[0] == 1 else v)
            for k, v in output.items()
        }
        save_kimodo_npz(str(npz_path), single)

        base = str(request.base_url).rstrip("/")
        return {
            "id": stem,
            "prompt": req.prompt,
            "fps": float(model.fps),
            "num_frames": int(output["posed_joints"].shape[1]),
            "generation_time_ms": round(elapsed_ms, 1),
            "bvh_url": f"{base}/files/{bvh_name}",
            "npz_url": f"{base}/files/{npz_name}",
            "local_bvh": bvh_name,
            "local_npz": npz_name,
        }

    if req.format == "bvh":
        sk = _get_output_skeleton(model, device)
        joints_pos = torch.from_numpy(output["posed_joints"][0]).to(device)
        joints_rot = torch.from_numpy(output["global_rot_mats"][0]).to(device)
        local_rot_mats = global_rots_to_local_rots(joints_rot, sk)
        root_positions = joints_pos[:, sk.root_idx, :]
        with tempfile.NamedTemporaryFile(suffix=".bvh", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            save_motion_bvh(
                tmp_path,
                local_rot_mats,
                root_positions,
                skeleton=sk,
                fps=model.fps,
                standard_tpose=req.bvh_standard_tpose,
            )
            with open(tmp_path, "rb") as f:
                data = f.read()
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        headers["Content-Disposition"] = 'attachment; filename="motion.bvh"'
        return Response(content=data, media_type="text/plain; charset=utf-8", headers=headers)

    if req.format == "npz":
        single = {
            k: (v[0] if hasattr(v, "shape") and len(v.shape) > 0 and v.shape[0] == 1 else v)
            for k, v in output.items()
        }
        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            save_kimodo_npz(tmp_path, single)
            with open(tmp_path, "rb") as f:
                data = f.read()
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        headers["Content-Disposition"] = 'attachment; filename="motion.npz"'
        return Response(content=data, media_type="application/octet-stream", headers=headers)

    sk = _get_output_skeleton(model, device)
    local_rots = output["local_rot_mats"][0]
    quats_xyzw = Rotation.from_matrix(local_rots.reshape(-1, 3, 3)).as_quat().reshape(
        local_rots.shape[0], local_rots.shape[1], 4
    )
    joint_names = list(getattr(sk, "bone_order_names", []))
    return {
        "prompt": req.prompt,
        "fps": float(model.fps),
        "num_frames": int(local_rots.shape[0]),
        "generation_time_ms": round(elapsed_ms, 1),
        "joint_names": joint_names,
        "joint_parents": [int(p) for p in sk.joint_parents.tolist()],
        "root_positions": np.round(output["root_positions"][0], 5).tolist(),
        "posed_joints": np.round(output["posed_joints"][0], 5).tolist(),
        "local_rot_quats_xyzw": np.round(quats_xyzw, 5).tolist(),
        "foot_contacts": output["foot_contacts"][0].tolist(),
    }


if __name__ == "__main__":
    host = os.environ.get("KIMODO_HOST", "0.0.0.0")
    port = int(os.environ.get("KIMODO_PORT", "8000"))
    uvicorn.run(app, host=host, port=port, log_level="info")
