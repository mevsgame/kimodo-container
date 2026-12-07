# Kimodo Motion Generation API Reference (`motion-api/v1`)

Implements the uniform `motion-api/v1` container wire contract.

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
| `GET` | `/health` | Server readiness, `api_version`, `provider`, loaded model, device/backend, VRAM stats, `capabilities`, `available_models` |
| `GET` | `/skeleton` | Output skeleton metadata (`skeleton_name`, `fps`, `num_joints`, `joint_names`, `joint_parents`, `coordinate_system`, `constraint_types`, `end_effector_presets`) |
| `GET` | `/files` | List generated `.bvh` and `.npz` files in `/data/outputs` |
| `GET` | `/files/{filename}` | Download a generated `.bvh` or `.npz` file |
| `GET` | `/poses` | List saved reference poses in `/data/outputs/poses` |
| `POST` | `/poses` | Save a single frame from an existing output `.npz` as a named pose |
| `POST` | `/poses/upload` | Upload a `.npz` file (multipart form) and save a frame as a named pose |
| `DELETE` | `/poses/{name}` | Delete a saved reference pose |
| `POST` | `/generate` | Generate motion from text prompt(s) and optional trajectory/pose/end-effector constraints |

---

## `GET /health`

Returns server status, `motion-api/v1` provider & capability metadata, hardware/VRAM telemetry, and available Kimodo models. `num_joints` matches the output skeleton reported by `GET /skeleton` (e.g. `77` for SOMA-77).

```json
{
  "status": "ready",
  "api_version": "1.0",
  "provider": "kimodo",
  "model": "Kimodo-SOMA-RP-v1.2",
  "available_models": ["kimodo-soma-rp-v1", "..."],
  "device": "xpu:0",
  "backend": "xpu",
  "gpu": "Intel(R) Arc(TM) B580 Graphics",
  "int8_text_encoder": true,
  "fps": 30.0,
  "num_joints": 77,
  "vram_allocated_mb": 8712.4,
  "vram_total_mb": 12288.0,
  "capabilities": {
    "modes": ["text_to_motion", "pose_conditioned"],
    "default_mode": "text_to_motion",
    "formats": ["npz", "links", "json", "bvh"],
    "supports_prompt": true,
    "supports_multi_prompt": true,
    "supports_seed": true,
    "supports_num_samples": true,
    "supports_steps": true,
    "supports_cfg": true,
    "supports_post_processing": true,
    "supports_poses": true,
    "supports_pose_sequence": false,
    "supports_constraints": true,
    "supports_bvh": true,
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
      "include_bvh"
    ]
  }
}
```

---

## `GET /skeleton`

Returns output skeleton identifier, coordinate system, joint hierarchy, and supported constraint metadata.

```json
{
  "skeleton_name": "soma_77",
  "fps": 30.0,
  "num_joints": 77,
  "root_idx": 0,
  "joint_names": ["Hips", "Spine1", "..."],
  "joint_parents": [-1, 0, "..."],
  "coordinate_system": {
    "up_axis": "pos_y",
    "forward_axis": "pos_z",
    "handedness": "right",
    "units_to_metres": 1.0
  },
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
| `mode` | `"text_to_motion" \| "pose_conditioned"` | `"text_to_motion"` | Generation mode (unsupported modes return HTTP `400` with `unsupported_feature: "mode"`) |
| `prompt` | `string` | `null` | Single text prompt (provide either `prompt` or `prompts`) |
| `prompts` | `string[]` | `null` | Multiple prompts (sequential segments if `multi_prompt=true`, or independent batch if `multi_prompt=false`) |
| `duration` | `float` (`0.5–15.0`) | `3.0` | Duration in seconds (provide at most one of `duration`, `durations`, `num_frames`) |
| `durations` | `float[]` | `null` | Per-prompt durations in seconds (length must match `prompts`) |
| `num_frames` | `int \| int[]` (`1–450`) | `null` | Exact frame count or per-prompt frame counts |
| `num_samples` | `int` (`1–16`) | `1` | Number of samples to generate |
| `seed` | `int` | `null` | Optional RNG seed |
| `steps` | `int` (`5–200`) | `50` | Number of DDIM denoising steps (legacy alias `diffusion_steps` also accepted) |
| `cfg_weight` | `float \| [float, float]` | `null` | CFG scale (`float` for `regular`, `[text_weight, constraint_weight]` for `separated`; alias `cfg_scale` also accepted) |
| `post_processing` | `bool` | `true` | Apply foot-skating cleanup & root constraint enforcement (disabled automatically for `g1` models) |
| `start_pose` | `string \| {file, frame}` | `null` | Shorthand to pin a full-body pose at frame `0` |
| `end_pose` | `string \| {file, frame}` | `null` | Shorthand to pin a full-body pose at frame `-1` |
| `context_poses` | `(string \| {file, frame})[]` | `null` | Unsupported by Kimodo (`supports_pose_sequence: false`); returns HTTP `400` with `unsupported_feature: "pose_sequence"` |
| `target_poses` | `(string \| {file, frame})[]` | `null` | Unsupported by Kimodo (`supports_pose_sequence: false`); returns HTTP `400` with `unsupported_feature: "pose_sequence"` |
| `constraints` | `Constraint[]` | `null` | List of kinematic constraints (see below) |
| `options` | `object` | `{}` | Provider-specific extras: `cfg_type`, `root_margin`, `first_heading_angle`, `multi_prompt`, `num_transition_frames`, `bvh_standard_tpose`, `include_bvh` |
| `format` | `"npz" \| "links" \| "json" \| "bvh"` | `"npz"` | Output format (`"npz"` and `"bvh"` require `batch_size == 1`) |
| `filename` | `string` | `null` | Optional filename stem when `format="links"` |

Legacy top-level Kimodo parameters (`diffusion_steps`, `cfg_type`, `root_margin`, `first_heading_angle`, `multi_prompt`, `num_transition_frames`, `bvh_standard_tpose`) remain accepted alongside `options` for backward compatibility.

### Error Responses

- Unsupported `mode`, `format`, or feature (`context_poses`/`target_poses`): HTTP `400` JSON `{"detail": "...", "unsupported_feature": "<name>"}`
- Validation error: HTTP `400` or `422`
- Model still loading: HTTP `503`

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

## Response Headers & Formats

Every successful `POST /generate` response (`npz`, `links`, `json`, `bvh`) includes the following `motion-api/v1` response headers:

- `X-Generation-Time-Ms` — inference time in milliseconds
- `X-Motion-Provider` — `"kimodo"`
- `X-Motion-Model` — resolved model id (e.g. `"Kimodo-SOMA-RP-v1.2"`)
- `X-Motion-Fps` — frame rate (e.g. `"30.0"`)
- `X-Motion-Num-Frames` — output frame count
- `X-Motion-Skeleton` — skeleton identifier (e.g. `"soma_77"`)

### `"format": "npz"` (default)
Returns the binary `.npz` archive directly (`application/octet-stream`, `Content-Disposition: attachment; filename="motion.npz"`) in a single HTTP request (requires `batch_size == 1`). Does **not** generate a `.bvh` file.

Canonical strictly-numeric arrays (all joint arrays match `num_joints`):
- `posed_joints`: `float32`, `(T, J, 3)` — world joint positions in meters
- `root_positions`: `float32`, `(T, 3)` — root joint world positions in meters
- `local_rot_mats`: `float32`, `(T, J, 3, 3)` — local 3×3 rotation matrices (standard T-pose rest frame)
- `global_rot_mats`: `float32`, `(T, J, 3, 3)` — world 3×3 rotation matrices (standard T-pose rest frame)
- `foot_contacts`: `bool`, `(T, C)` — foot contact flags (6 channels for SOMA-77)
- Optional numeric arrays: `smooth_root_pos` (`float32`, `(T, 3)`), `global_root_heading` (`float32`, `(T, 2)`)

### `"format": "links"`
Saves `.npz` into `/data/outputs` and returns download URLs. `.bvh` is **not** generated by default (`bvh_url: null`, `local_bvh: null`) unless `"options": {"include_bvh": true}` is requested.
- **Single sample (`batch_size == 1`):**
  ```json
  {
    "id": "motion_1796551200_a1b2c3",
    "provider": "kimodo",
    "model": "Kimodo-SOMA-RP-v1.2",
    "prompt": "a person walks briskly",
    "fps": 30.0,
    "num_frames": 120,
    "generation_time_ms": 3042.1,
    "npz_url": "http://127.0.0.1:8000/files/motion_1796551200_a1b2c3.npz",
    "local_npz": "motion_1796551200_a1b2c3.npz",
    "bvh_url": null,
    "local_bvh": null
  }
  ```
- **Multiple samples (`batch_size > 1`):**
  Returns `id`, `provider`, `model`, `prompts`, `fps`, `num_samples`, `generation_time_ms`, and `samples: [{sample_index, id, num_frames, npz_url, local_npz, bvh_url, local_bvh}, ...]`.

### `"format": "json"`
Does **not** generate a `.bvh` file.
- **Single sample:** Returns `id`, `provider`, `model`, `prompt`, `fps`, `num_frames`, `generation_time_ms`, `joint_names`, `joint_parents`, `root_positions`, `posed_joints`, `local_rot_quats_xyzw`, `foot_contacts`, `smooth_root_pos`, and `global_root_heading`.
- **Multiple samples:** Returns `id`, `provider`, `model`, `prompts`, `fps`, `num_samples`, `generation_time_ms`, `joint_names`, `joint_parents`, and `samples: [{sample_index, ...}, ...]`.

### `"format": "bvh"`
Explicitly generates and returns the text `.bvh` file directly with `Content-Disposition: attachment; filename="motion.bvh"` (supported for single-sample requests). Pass `"options": {"bvh_standard_tpose": true}` to export in standard T-pose rest pose.
