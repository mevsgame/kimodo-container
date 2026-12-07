# kimodo-container

Containerized **NVIDIA Kimodo** (`nv-tlabs/kimodo`) motion generation **FastAPI server (`motion-api/v1`) & CLI** with **TorchAO INT8** text-encoder quantization.

- **No host Python / `uv` / `hf` CLI required** — everything runs inside Podman or Docker.
- **Intel Arc (XPU) on Linux** via `Containerfile.xpu` + a lightweight PyTorch CUDA-to-XPU shim (`src/xpu_cuda_shim.py`).
- **NVIDIA (CUDA) on Windows (Docker Desktop / WSL2) or Linux** via `Containerfile.cuda`.
- **Fits in 12 GB VRAM** (~8.7 GiB total for INT8 `LLM2Vec-Llama-3-8B` + `Kimodo-SOMA-RP-v1.2`), generating a 3-second animation in **~2–3 seconds** once warm.

---

## 1. Hugging Face License & Token (One-Time Prerequisite)

Kimodo's text encoder (`LLM2Vec`) uses **`meta-llama/Meta-Llama-3-8B-Instruct`**, which is a gated model on Hugging Face:

1. Create or sign in to your Hugging Face account.
2. Open **[meta-llama/Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct)**, expand the license form, accept the Meta Llama 3 Community License, and wait for access approval (usually granted within a few minutes).
3. Create an access token at **[huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)** (if using a fine-grained token, enable **Read access to contents of all public gated repos you can access**).

---

## 2. Quickstart: Intel Arc (Linux + Podman)

**Prerequisites:** Linux kernel 6.12+, Resizable BAR enabled in BIOS, `podman`, `git`, and your user in the `render` / `video` groups.

```bash
git clone https://github.com/mevsgame/kimodo-container.git
cd kimodo-container

# 1. Build the Intel XPU container
./kimodo-ctl build xpu

# 2. Log in to Hugging Face (stored in ./data/huggingface)
./kimodo-ctl hf-login

# 3. One-time: download & quantize LLM2Vec-Llama-3-8B to INT8 (~7.5 GiB in ./data/int8_cache)
./kimodo-ctl build-int8

# 4. Start the FastAPI server on http://127.0.0.1:8000
./kimodo-ctl serve
```

> **8 GB VRAM Intel GPUs (e.g. Arc A750 / A580) or Intel Core Ultra iGPUs:**
> Skip `./kimodo-ctl build-int8` and run with `KIMODO_INT8_GPU=0 TEXT_ENCODER_DEVICE=cpu ./kimodo-ctl serve` to keep the text encoder in system RAM (~1.14 GiB VRAM used).

---

## 3. Quickstart: NVIDIA (Windows Docker Desktop / WSL2 or Linux)

The same codebase runs natively on NVIDIA GPUs via `Containerfile.cuda` (with **Docker Desktop + WSL2** on Windows, or Docker/Podman on Linux).

### Using `docker compose` (PowerShell / Windows Terminal or Linux)

```powershell
git clone https://github.com/mevsgame/kimodo-container.git
cd kimodo-container
mkdir data\huggingface, data\int8_cache, data\outputs

# 1. Build the NVIDIA CUDA image
docker compose --profile cuda build

# 2. Log in to Hugging Face (paste your token when prompted)
docker run --rm -it -v "${PWD}\data:/data" --entrypoint /app/.venv/bin/hf kimodo-container:cuda auth login

# 3. (Recommended for 12 GB GPUs) Build the INT8 text encoder cache (~7.5 GiB)
docker run --rm -v "${PWD}\data:/data" --entrypoint /app/.venv/bin/python kimodo-container:cuda /app/int8_text_encoder.py

# 4. Start the FastAPI server on http://127.0.0.1:8000
docker compose --profile cuda up
```

*(On Linux with Docker or Podman + NVIDIA Container Toolkit, `./kimodo-ctl` auto-detects `nvidia-smi` and runs the `cuda` profile automatically.)*

> **8 GB VRAM NVIDIA GPUs:**
> Set `KIMODO_INT8_GPU=0` and `TEXT_ENCODER_DEVICE=cpu` in your environment before starting the server to offload the text encoder to host RAM.

---

## 4. Using the Web API

> **Full API Reference:** See **[API.md](API.md)** for complete schemas and examples covering 2D root trajectories (`root2d`), arbitrary-frame full-body & limb keyframes, multi-prompt stitching, batch sampling, and classifier-free guidance modes.

Once `./kimodo-ctl serve` (or `docker compose --profile cuda up`) is running:

- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **Health & VRAM:** `GET http://127.0.0.1:8000/health`
- **Skeleton & constraint metadata:** `GET http://127.0.0.1:8000/skeleton`
- **List generated files:** `GET http://127.0.0.1:8000/files`
- **Download a generated file:** `GET http://127.0.0.1:8000/files/<filename>`
- **List / save / upload / delete reference poses:** `GET /poses`, `POST /poses`, `POST /poses/upload`, `DELETE /poses/{name}`

### Generate Motion (`POST /generate`)

By default (`"format": "npz"`), `/generate` returns a canonical strictly-numeric `.npz` binary directly in one HTTP request (without generating `.bvh`):

```bash
curl -s -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "a person walks forward and waves", "duration": 3.0, "steps": 50}' \
  -o motion.npz
```

To save `.npz` into `./data/outputs` and receive download links, pass `"format": "links"` (add `"options": {"include_bvh": true}` if you also want a `.bvh` file):

```bash
curl -s -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "a person walks forward and waves", "duration": 3.0, "steps": 50, "format": "links"}'
```

Example response (`"format": "links"`):
```json
{
  "id": "motion_1796551200_a1b2c3",
  "provider": "kimodo",
  "model": "Kimodo-SOMA-RP-v1.2",
  "prompt": "a person walks forward and waves",
  "fps": 30.0,
  "num_frames": 90,
  "generation_time_ms": 3042.1,
  "npz_url": "http://127.0.0.1:8000/files/motion_1796551200_a1b2c3.npz",
  "local_npz": "motion_1796551200_a1b2c3.npz",
  "bvh_url": null,
  "local_bvh": null
}
```

Supported `"format"` values:
- `"npz"` *(default)* — returns the canonical `.npz` file directly in the response body (no `.bvh` generated).
- `"links"` — saves `.npz` (and `.bvh` only if `"options": {"include_bvh": true}`) and returns JSON with `npz_url` / `bvh_url`.
- `"json"` — returns `joint_names`, `joint_parents`, `root_positions`, `posed_joints`, `local_rot_quats_xyzw`, and `foot_contacts` inline.
- `"bvh"` — explicitly generates and returns the `.bvh` file directly in the response body.

Every successful `/generate` response attaches `X-Generation-Time-Ms`, `X-Motion-Provider`, `X-Motion-Model`, `X-Motion-Fps`, `X-Motion-Num-Frames`, and `X-Motion-Skeleton` headers.

### Importing into Blender
Generate with `"format": "bvh"` (or `"format": "links"` with `"options": {"include_bvh": true}`), then open Blender → **File → Import → Motion Capture (.bvh)** → select the `.bvh` (30 fps).

### Start / End Reference Poses
You can pin a canonical idle pose at frame `0` (`start_pose`) and/or the final frame (`end_pose`) of `/generate`:

1. **Save a pose from an existing generated `.npz`** in `./data/outputs`:
   ```bash
   curl -s -X POST http://127.0.0.1:8000/poses \
     -H "Content-Type: application/json" \
     -d '{"name": "relaxed_idle", "file": "motion_1796551200_a1b2c3.npz", "frame": 15}'
   ```
2. **Or upload a `.npz` pose from another machine**:
   ```bash
   curl -s -X POST http://127.0.0.1:8000/poses/upload \
     -F "name=relaxed_idle" \
     -F "frame=0" \
     -F "file=@relaxed_idle.npz"
   ```
3. **Generate with `start_pose` / `end_pose`** (by saved name, or inline `{"file": "...", "frame": 15}`):
   ```bash
   curl -s -X POST http://127.0.0.1:8000/generate \
     -H "Content-Type: application/json" \
     -d '{
       "prompt": "a person waves with their right hand",
       "duration": 3.0,
       "start_pose": "relaxed_idle",
       "end_pose": "relaxed_idle"
     }'
   ```
   Optionally pass `"cfg_weight": [2.0, 2.5]` to tune `[text_weight, constraint_weight]`.

---

## 5. CLI Usage & Contract Tests

```bash
./kimodo-ctl generate "a person jumps and lands" --duration 3.0 --bvh --output /data/outputs/jump
```

Outputs are written to `./data/outputs/jump.npz` and `./data/outputs/jump.bvh`.

Run the offline `motion-api/v1` contract test suite (no GPU or model weights required):

```bash
uv run --with pytest --with fastapi --with uvicorn --with httpx --with numpy --with scipy --with python-multipart pytest
```

---

## Credits & Licenses
- Wrapper & shim code in this repository: **Apache-2.0**
- Upstream motion model: **[nv-tlabs/kimodo](https://github.com/nv-tlabs/kimodo)** (Apache-2.0; model weights subject to NVIDIA's model license on Hugging Face)
- Text encoder base: **[meta-llama/Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct)** (Meta Llama 3 Community License) & **[McGill-NLP/LLM2Vec](https://github.com/McGill-NLP/llm2vec)**
