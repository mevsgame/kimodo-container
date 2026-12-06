# Kimodo Motion Generation API Reference

Base URL (default): `http://127.0.0.1:8000`  
Interactive OpenAPI / Swagger UI: `http://127.0.0.1:8000/docs`

---

## Coordinate System & Conventions

- **Up axis:** `+Y` (Y-up, right-handed)
- **Ground plane:** `XZ` (`[x, z]` in meters)
- **Default forward heading:** `+Z` (`first_heading_angle = 0.0` radians)
- **Heading representation:**
  - `heading_angles`: angle in radians (e.g., `0.0` = `+Z`, `π/2 ≈ 1.5708` = `+X` / left depending on right-handed Y-up convention)
  - `global_root_heading`: unit 2D vector `[cos(θ), sin(θ)]`
- **Frame rate:** `30.0` fps (`fps` is returned by `GET /health` and `GET /skeleton`)
- **Negative frame indices:** Supported in `frame_indices`, `keyframes[].frame`, and `PoseRef.frame` (e.g., `-1` = final frame).

---

## Endpoints Overview

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Server readiness, loaded model, device/backend, VRAM stats, `available_models` |
| `GET` | `/skeleton` | Output skeleton metadata (`fps`, `num_joints`, `joint_names`, `joint_parents`, `constraint_types`, `end_effector_presets`) |
| `GET` | `/files` | List generated `.bvh` and `.npz` files in `/data/outputs` |
| `GET` | `/files/{filename}` | Download a generated `.bvh` or `.npz` file |
| `GET` | `/poses` | List saved reference poses in `/data/outputs/poses` |
| `POST` | `/poses` | Save a single frame from an existing output `.npz` as a named pose |
| `POST` | `/poses/upload` | Upload a `.npz` file (multipart form) and save a frame as a named pose |
| `DELETE` | `/poses/{name}` | Delete a saved reference pose |
| `POST` | `/generate` | Generate motion from text prompt(s) and optional trajectory/pose/end-effector constraints |

---

## `GET /health`

Returns server status, hardware/VRAM telemetry, and available Kimodo models.

```json
{
  "status": "ready",
  "model": "Kimodo-SOMA-RP-v1.2",
  "device": "xpu:0",
  "backend": "xpu",
  "gpu": "Intel(R) Arc(TM) B580 Graphics",
  "int8_text_encoder": true,
  "fps": 30.0,
  "num_joints": 30,
  "vram_allocated_mb": 8712.4,
  "vram_total_mb": 12288.0,
  "available_models": ["kimodo-soma-rp-v1", "..."]
}
```

---

## `GET /skeleton`

Returns skeleton joint hierarchy and supported constraint metadata.

```json
{
  "fps": 30.0,
  "num_joints": 77,
  "root_idx": 0,
  "joint_names": ["Hips", "Spine1", "..."],
  "joint_parents": [-1, 0, "..."],
  "constraint_types": [
    "root2d",
    "fullbody",
    "left-hand",
    "right-hand",
    "left-foot",
    "right-foot",
    "end-effector"
  ],
  "end_effector_presets": {
    "left-hand": ["LeftHand"],
    "right-hand": ["RightHand"],
    "left-foot": ["LeftFoot"],
    "right-foot": ["RightFoot"]
  }
}
```

---

## Reference Poses (`/poses`)

### `POST /poses`
Extract a frame from an existing `.npz` in `/data/outputs` and save it under a reusable name (`[a-zA-Z0-9_-]{1,64}`):

```bash
curl -s -X POST http://127.0.0.1:8000/poses \
  -H "Content-Type: application/json" \
  -d '{"name": "relaxed_idle", "file": "motion_1796551200_a1b2c3.npz", "frame": 15}'
```

### `POST /poses/upload`
Upload a `.npz` file directly:

```bash
curl -s -X POST http://127.0.0.1:8000/poses/upload \
  -F "name=relaxed_idle" \
  -F "frame=0" \
  -F "file=@relaxed_idle.npz"
```

### `GET /poses` & `DELETE /poses/{name}`
List all saved poses or delete one by name.

---

## `POST /generate`

### Request Parameters

| Field | Type | Default | Description |
|---|---|---|---|
| `prompt` | `string` | `null` | Single text prompt (provide either `prompt` or `prompts`) |
| `prompts` | `string[]` | `null` | Multiple prompts (sequential segments if `multi_prompt=true`, or independent batch if `multi_prompt=false`) |
| `duration` | `float` (`0.5–15.0`) | `3.0` | Duration in seconds (provide at most one of `duration`, `durations`, `num_frames`) |
| `durations` | `float[]` | `null` | Per-prompt durations in seconds (length must match `prompts`) |
| `num_frames` | `int \| int[]` (`1–450`) | `null` | Exact frame count or per-prompt frame counts |
| `multi_prompt` | `bool` | `true` | Stitch `prompts` sequentially (`true`) or generate independent batch samples (`false`) |
| `num_transition_frames` | `int` (`1–60`) | `5` | Overlapping blend frames between consecutive segments in `multi_prompt=true` mode |
| `diffusion_steps` | `int` (`5–200`) | `50` | Number of DDIM denoising steps |
| `num_samples` | `int` (`1–16`) | `1` | Number of samples to generate |
| `seed` | `int` | `null` | Optional RNG seed |
| `post_processing` | `bool` | `true` | Apply foot-skating cleanup & root constraint enforcement (disabled automatically for `g1` models) |
| `root_margin` | `float` (`0.0–2.0`) | `0.04` | Horizontal root deviation margin (meters) before post-processing corrects root motion |
| `first_heading_angle` | `float \| float[]` | `null` | Initial body heading in radians (`0.0` = `+Z`), scalar or per-sample list |
| `format` | `"links" \| "bvh" \| "json" \| "npz"` | `"links"` | Output format (`"bvh"` and `"npz"` require `batch_size == 1`) |
| `filename` | `string` | `null` | Optional filename stem when `format="links"` |
| `bvh_standard_tpose` | `bool` | `false` | Export BVH with standard T-pose rest pose |
| `start_pose` | `string \| {file, frame}` | `null` | Shorthand to pin a full-body pose at frame `0` |
| `end_pose` | `string \| {file, frame}` | `null` | Shorthand to pin a full-body pose at frame `-1` |
| `constraints` | `Constraint[]` | `null` | List of kinematic constraints (see below) |
| `cfg_type` | `"separated" \| "regular" \| "nocfg"` | `null` | Classifier-free guidance strategy |
| `cfg_weight` | `float \| [float, float]` | `null` | CFG scale (`float` for `regular`, `[text_weight, constraint_weight]` for `separated`) |

---

## Kinematic Constraints (`constraints`)

`constraints` accepts a list of constraint objects discriminated by `"type"`. You can combine multiple constraints (e.g., a `root2d` trajectory + `start_pose` + `right-hand` keyframes) in a single request.

### 1. 2D Root Trajectory (`"root2d"`)

Constrains the smoothed 2D root position `[x, z]` (in meters on the ground plane) at arbitrary `frame_indices`, with optional heading control.

- `type`: `"root2d"`
- `frame_indices`: `int[]` (supports negative indices like `-1`)
- `smooth_root_2d`: `float[N][2]` (or `[N][3]`, using first 2 elements `[x, z]`)
- `heading_angles` *(optional)*: `float[N]` in radians
- `global_root_heading` *(optional)*: `float[N][2]` unit vectors `[[cos(θ), sin(θ)], ...]`

*(Provide at most one of `heading_angles` or `global_root_heading`.)*

**Example — Walk along a curved path with heading:**
```bash
curl -s -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "a person walks briskly",
    "duration": 4.0,
    "constraints": [
      {
        "type": "root2d",
        "frame_indices": [0, 30, 60, 90, -1],
        "smooth_root_2d": [
          [0.0, 0.0],
          [0.4, 1.0],
          [1.0, 2.0],
          [1.0, 3.0],
          [0.5, 4.0]
        ],
        "heading_angles": [0.0, 0.35, 0.2, -0.2, -0.5]
      }
    ]
  }'
```

### 2. Full-Body Keyframes (`"fullbody"`)

Pin full-body poses at **any** frame indices (not just `start_pose`/`end_pose`). Supports two input modes:

#### Mode A: Ergonomic `keyframes` (referencing `/poses` or `/data/outputs/*.npz`)
```bash
curl -s -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "a person walks forward, crouches, then stands up",
    "duration": 4.0,
    "constraints": [
      {
        "type": "fullbody",
        "keyframes": [
          {"frame": 0, "pose": "relaxed_idle"},
          {"frame": 60, "pose": {"file": "crouch.npz", "frame": 10}, "smooth_root_2d": [0.0, 1.5]},
          {"frame": -1, "pose": "relaxed_idle"}
        ]
      }
    ]
  }'
```

#### Mode B: Native Kimodo `constraints.json` schema
Pass `frame_indices`, `local_joints_rot` (`[N, J, 3]` axis-angle rotations), `root_positions` (`[N, 3]`), and optional `smooth_root_2d` (`[N, 2]`).

### 3. Limb & Custom End-Effector Constraints

Constrain specific limbs or arbitrary skeleton joints along a trajectory of keyframes:

- Preset types: `"left-hand"`, `"right-hand"`, `"left-foot"`, `"right-foot"`
- Custom type: `"end-effector"` with required `"joint_names": [...]` (use `GET /skeleton` to list valid `joint_names`)

Both `keyframes` mode and native `constraints.json` mode are supported:

```bash
curl -s -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "a person walks and reaches up with their right hand",
    "duration": 3.0,
    "constraints": [
      {
        "type": "right-hand",
        "keyframes": [
          {"frame": 45, "pose": {"file": "reach_up.npz", "frame": 20}}
        ]
      }
    ]
  }'
```

Custom joints with `"end-effector"` (valid `joint_names` for SOMA: `"LeftHand"`, `"RightHand"`, `"LeftFoot"`, `"RightFoot"`, `"Hips"`):
```json
{
  "type": "end-effector",
  "joint_names": ["LeftHand", "RightHand"],
  "keyframes": [
    {"frame": 30, "pose": "look_and_reach"}
  ]
}
```

---

## Multi-Prompt & Batch Generation

### Sequential Multi-Prompt Stitching (`multi_prompt: true`)
Concatenates prompts into a single continuous motion with `num_transition_frames` overlapping blend frames:

```bash
curl -s -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompts": ["a person walks forward", "a person jumps and lands"],
    "durations": [2.0, 2.5],
    "multi_prompt": true,
    "num_transition_frames": 6
  }'
```

### Independent Batch (`multi_prompt: false` or `num_samples > 1`)
Generate multiple variations for one prompt (`num_samples: 4`) or one sample per prompt (`multi_prompt: false` with `prompts: [...]`):

```bash
curl -s -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "a person dances",
    "duration": 3.0,
    "num_samples": 3,
    "format": "links"
  }'
```

---

## Classifier-Free Guidance & Heading

- **Separated CFG (default):** `"cfg_type": "separated"`, `"cfg_weight": [2.0, 2.5]` (`[text_weight, constraint_weight]`)
- **Regular CFG:** `"cfg_type": "regular"`, `"cfg_weight": 2.0`
- **No CFG:** `"cfg_type": "nocfg"` (omit `cfg_weight`)
- **Initial heading:** `"first_heading_angle": 1.5708` (radians)
- **Root post-processing margin:** `"root_margin": 0.04` (meters)

---

## Response Formats

### `"format": "links"` (default)
- **Single sample (`batch_size == 1`):**
  ```json
  {
    "id": "motion_1796551200_a1b2c3",
    "prompt": "a person walks briskly",
    "fps": 30.0,
    "num_frames": 120,
    "generation_time_ms": 3042.1,
    "bvh_url": "http://127.0.0.1:8000/files/motion_1796551200_a1b2c3.bvh",
    "npz_url": "http://127.0.0.1:8000/files/motion_1796551200_a1b2c3.npz",
    "local_bvh": "motion_1796551200_a1b2c3.bvh",
    "local_npz": "motion_1796551200_a1b2c3.npz"
  }
  ```
- **Multiple samples (`batch_size > 1`):**
  Returns `id`, `prompts`, `fps`, `num_samples`, `generation_time_ms`, and `samples: [{sample_index, id, num_frames, bvh_url, npz_url, local_bvh, local_npz}, ...]`.

### `"format": "json"`
- **Single sample:** Returns `prompt`, `fps`, `num_frames`, `generation_time_ms`, `joint_names`, `joint_parents`, `root_positions`, `posed_joints`, `local_rot_quats_xyzw`, `foot_contacts`, `smooth_root_pos`, and `global_root_heading`.
- **Multiple samples:** Returns `prompts`, `fps`, `num_samples`, `generation_time_ms`, `joint_names`, `joint_parents`, and `samples: [{sample_index, ...}, ...]`.

### `"format": "bvh"` / `"format": "npz"`
Returns the binary `.npz` or text `.bvh` file directly with `Content-Disposition: attachment` (supported for single-sample requests).
