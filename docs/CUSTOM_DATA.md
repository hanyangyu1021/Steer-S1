# Post-training Steer-S1 on Custom Robots & New Tasks

This guide walks through preparing your own robot demonstrations for **Steer-S1** post-training from the released `Steer-S1-Pretrain` checkpoint ([Hugging Face](https://huggingface.co/Hanyangyu/Steer-S1-ckpt) &middot; [ModelScope](https://www.modelscope.ai/models/hanyangyu1021/Steer-S1-ckpt)):

1. **Action & proprioception schema** (canonical 20-D bimanual EEF representation).
2. **Episode directory & HDF5 schemas** (real-robot XTrainer2 format, RoboTwin format, RoboDojo format).
3. **Annotating target bounding boxes & projecting 2D TCP trajectories** (including our bundled real-robot scripts).
4. **Computing `normalization_stats.npy`** in one command via `scripts/compute_normalization_stats.py`.
5. **Creating a dataloader / finetuning config and launching post-training**.

---

## 1. Canonical Action & Proprioception Format (`EEF20`)

`Steer-S1-Pretrain` uses a unified 80-D action/proprioception ontology where bimanual end-effector poses occupy indices `["0-9", "34-43"]` (**20-D `EEF20`**):

| Index | Field | Description |
|---|---|---|
| `0:3` | `left_xyz` | Left TCP position `(x, y, z)` in meters (`x` forward, `y` left, `z` up) |
| `3:9` | `left_rot6d` | Left end-effector orientation as continuous 6D rotation (first two columns of the `3x3` rotation matrix) |
| `9` | `left_gripper` | Left gripper opening normalized to `[0, 1]` (`0 = closed`, `1 = open`) |
| `10:13` | `right_xyz` | Right TCP position `(x, y, z)` in meters |
| `13:19` | `right_rot6d` | Right end-effector orientation as continuous 6D rotation |
| `19` | `right_gripper` | Right gripper opening normalized to `[0, 1]` (`0 = closed`, `1 = open`) |

> **Single-arm robots:** Populate the active arm's 10 dimensions and zero-pad the unused arm (or keep it constant); `unify_action_map: ["0-9", "34-43"]` handles the mapping into the pretrained 80-D action head automatically.
>
> **Important on `rot6d` normalization:** Dimensions `3:9` and `13:19` are always pinned to identity (`mean=0, std=1, min=-1, max=1, q01=-1, q99=1`) in `normalization_stats.npy` so unit-norm rotation vectors are never distorted.

---

## 2. Supported Episode Layouts & HDF5 Schemas

The fastest way to train on a new robot is to export episodes into **Layout A (Real-Robot / XTrainer2 format)**—it directly supports MP4 cameras, per-frame bounding boxes, subtask text segments, and automatic online 2D TCP trajectory projection from camera calibration.

### Layout A — Real-Robot / XTrainer2 Format (`type: xtrainer`, Recommended)

```text
<dataset_dir>/
  meta/
    normalization_stats.npy          # Computed via scripts/compute_normalization_stats.py
  <task_name>/
    episode_0000/
      episode.hdf5                   # Synchronized proprioception / joint & EEF poses
      cam_high.mp4                   # Head/front RGB video (10 Hz recommended)
      cam_left_wrist.mp4             # Left wrist RGB video
      cam_right_wrist.mp4            # Right wrist RGB video
      instructions.json              # Episode-level language instructions
      meta.json                      # Optional subtask intervals & camera calibration
      bbox_cam_high.npz              # Optional per-frame target bounding boxes
    episode_0001/
      ...
```

**Required HDF5 datasets in `episode.hdf5`** (length `N` frames):

| HDF5 Key | Shape | Dtype | Description |
|---|---|---|---|
| `observations/state_qpos` | `(N, 14)` | `float32` | Joint positions (`[L_joints(6), L_grip(1), R_joints(6), R_grip(1)]`); used to trim leading idle frames (`delta > 1e-2`) |
| `observations/state_eep` | `(N, 16)` | `float32` | Flange/EEF pose per arm base: `[L_xyz(3), L_quat_xyzw(4), L_grip(1), R_xyz(3), R_quat_xyzw(4), R_grip(1)]`, gripper in `[0, 1]`. Next achieved state `state_eep[t+1]` is used as the action target at step `t`. |

**JSON & NPZ sidecar files:**

- **`instructions.json`**:
  ```json
  {
    "seen": ["pick up the red game piece and place it on the board"]
  }
  ```
- **`meta.json`** *(optional — enables subtask-level instructions)*:
  ```json
  {
    "fps": 10,
    "num_frames": 240,
    "subtasks": [
      {"start_frame": 0, "end_frame": 85, "text": "pick up the game piece"},
      {"start_frame": 86, "end_frame": 190, "text": "place the game piece on the board"},
      {"start_frame": 191, "end_frame": 239, "text": "hold still and observe"}
    ]
  }
  ```
- **`bbox_cam_high.npz`** *(optional — enables bounding-box visual guidance)*:
  - `boxes`: `float32` array of shape `(N, K, 4)` in **normalized `[x1, y1, x2, y2]`** coordinates (`[0, 1]` relative to `cam_high` width/height), where `K` is the number of tracked objects (e.g., `K = 2` for `[target_object, target_destination]`).
  - `valid`: `bool` array of shape `(N, K)` indicating which boxes are visible on frame `t`.
  - `phrases`: string array of shape `(K,)` naming each box slot (e.g., `["red game piece", "target board cell"]`).

### Layout B — Simulation / RoboTwin Format (`type: robotwin_bbox`)

One self-contained HDF5 per episode under `<dataset_dir>/<task>/<embodiment>/<variant>/data/episode*.hdf5` plus `<variant>/instructions/episode*.json`:

| HDF5 Key | Shape | Description |
|---|---|---|
| `observation/{head_camera,left_camera,right_camera}/rgb` | `(N,)` JPEG bytes or `(N, H, W, 3)` | Synchronized RGB streams |
| `endpose/{left_endpose,right_endpose}` | `(N, 7)` | World-frame `[xyz, quat_wxyz]` per arm |
| `endpose/{left_gripper,right_gripper}` | `(N,)` | Gripper opening in `[0, 1]` |
| `observation/head_camera/active_object_bbox` | `(N, M, 4)` | Active object bboxes in pixel `[x1, y1, x2, y2]` |
| `observation/head_camera/active_object_mask` | `(N, H, W)` | Mask tensor (supplies native `(H, W)` for normalization) |
| `observation/head_camera/intrinsic_cv` | `(N, 3, 3)` | OpenCV pinhole camera intrinsics |
| `observation/head_camera/extrinsic_cv` | `(N, 3, 4)` | World-to-camera OpenCV extrinsics |

### Layout C — Simulation / RoboDojo Format (`type: robodojo_bbox`)

Synced HDF5 files (`RoboDojo_hdf5_synced/<task>/episode_*.hdf5`) with `observations/images/{cam_head,cam_left_wrist,cam_right_wrist}`, `state/{left_ee_poses,right_ee_poses}` (env-origin-relative `xyz` + world `quat_wxyz`), and `state/{left_ee_joint_states,right_ee_joint_states}`, paired with exported SAM/bbox annotations (`ROBODOJO_BBOX_DIR`).

---

## 3. Annotating Bounding Boxes & Projecting 2D TCP Trajectories

### 3.1 Online 2D TCP Trajectory Projection (No Pre-rendering Needed)

You do **not** need to pre-draw trajectories onto your training videos. During training, the dataloader reads future 3D EEF poses from `episode.hdf5`, adds each arm's local TCP offset (`traj_tcp_offsets_m`), projects the 3D TCP positions into the head camera image plane using your camera calibration, and applies **Guidance Progress Modeling (GPM)** temporal clipping on the fly:

- On the conditioning frame (`t = 0`), the full future trajectory over `traj_horizon_chunks` chunks is rendered.
- On each predicted future frame (`t > 0`), the elapsed trajectory prefix is automatically clipped so only the remaining motion stays visible.

To enable this for your own robot, fill in your head-camera calibration in your dataloader YAML (see `configs/dataloader/xtrainer_tictactoe.yaml` as a complete reference):

```yaml
front_image_size: [848, 480]              # [width, height] matching cam_high.mp4
front_intrinsics: [fx, fy, cx, cy]        # Pinhole intrinsics at front_image_size
front_distortion: [k1, k2, p1, p2, k3]    # OpenCV distortion coefficients (or all zeros)
traj_tcp_offsets_m:
  - [0.0, 0.02, 0.24]                     # Left flange -> fingertip TCP offset (m)
  - [0.0, 0.00, 0.24]                     # Right flange -> fingertip TCP offset (m)
front_camera_to_left_base:                # 4x4 homogeneous transform (cam -> left arm base)
  - [...]
front_camera_to_right_base:               # 4x4 homogeneous transform (cam -> right arm base)
  - [...]
```

### 3.2 Annotating Per-Frame Bounding Boxes (`bbox_cam_high.npz`)

For arbitrary objects on a custom robot, you can generate `bbox_cam_high.npz` (`boxes: (N, K, 4)` normalized `xyxy`, `valid: (N, K)` bool, `phrases: (K,)`) using any off-the-shelf detector/tracker (e.g., **GroundingDINO + SAM2 / SAM3**).

The repository also includes our end-to-end **real-robot XTrainer2 reference pipeline** as working examples of TCP projection, bbox extraction, video resampling, and visual QA overlays:

1. **Extract per-frame bounding boxes & generate QA preview videos** (`scripts/annotate_xtrainer_v3_bbox_red.py`):
   Projects 3D TCP poses into `cam_high` via `cv2.projectPoints`, segments grasp/release rounds from gripper width, tracks manipulated object and target boxes, writes `bbox_cam_high.npz`, and exports spot-check preview MP4s:
   ```bash
   python scripts/annotate_xtrainer_v3_bbox_red.py \
     --dataset-dir /path/to/xtrainer_v3_raw \
     --tasks tic_tac_toe \
     --preview-every 10
   ```
2. **Convert raw 30 Hz recordings + boxes to 10 Hz training format** (`scripts/convert_xtrainer_v3_to_xtrainer2_format.py`):
   Resamples videos/states/subtasks (`30 Hz -> 10 Hz`), center-crops and scales RGB (`1280x800 -> 848x480`), rotates `cam_right_wrist` 180° to align gripper orientation, normalizes gripper width to `[0, 1]`, and rescales `bbox_cam_high.npz` coordinates consistently:
   ```bash
   python scripts/convert_xtrainer_v3_to_xtrainer2_format.py \
     --input-dir /path/to/xtrainer_v3_raw \
     --output-dir /path/to/xtrainer_tictactoe \
     --workers 16
   ```

> **Tip:** Always inspect a few rendered training samples (or preview MP4s) to verify that projected TCP trajectories land right on the gripper fingertips and bounding boxes tightly track the target object before launching a full post-training run.

---

## 4. Computing `normalization_stats.npy`

Before training, compute `normalization_stats.npy` over your post-training dataset with `scripts/compute_normalization_stats.py`. During training, `OpenWAMTrainer` copies this file into your output checkpoint directory so deployment (`scripts/deploy.sh`) automatically loads matching denormalization stats.

```bash
# 1) Real-robot / XTrainer2 format (Layout A)
python scripts/compute_normalization_stats.py \
  --format xtrainer \
  --dataset-dir /path/to/my_robot_data \
  --tasks my_task \
  --output /path/to/my_robot_data/meta/normalization_stats.npy

# 2) RoboTwin-style HDF5 dataset (Layout B)
python scripts/compute_normalization_stats.py \
  --format robotwin \
  --dataset-dir /path/to/my_robotwin_data \
  --output /path/to/my_robotwin_data/meta/normalization_stats.npy

# 3) RoboDojo-style HDF5 dataset (Layout C)
python scripts/compute_normalization_stats.py \
  --format robodojo \
  --dataset-dir /path/to/robodojo/RoboDojo_hdf5_synced \
  --output /path/to/robodojo/meta/normalization_stats.npy

# 4) Generic custom HDF5 storing (T, 20) canonical EEF arrays directly
python scripts/compute_normalization_stats.py \
  --format custom_hdf5 \
  --dataset-dir /path/to/custom_hdf5_data \
  --glob "**/*.hdf5" \
  --action-key actions/eef20 \
  --state-key observations/eef20 \
  --output /path/to/custom_hdf5_data/meta/normalization_stats.npy
```

The script prints a per-dimension summary table (`min`, `q01`, `q99`, `max`, `mean`, `std`). Quick sanity checks:
- `xyz` dims (`0:3`, `10:13`) are in reasonable workspace meters (typically `[-1.0, 1.5]`).
- `rot6d` dims (`3:9`, `13:19`) are pinned to `min=-1, max=1, q01=-1, q99=1, mean=0, std=1`.
- Gripper dims (`9`, `19`) lie in `[0, 1]` with `q01 < q99` for every active arm.

---

## 5. Launching Post-training on Your Custom Dataset

1. **Create a dataloader config** `configs/dataloader/my_robot.yaml` inheriting from `xtrainer` (just like `configs/dataloader/xtrainer_tictactoe.yaml`):

   ```yaml
   defaults:
     - xtrainer
     - _self_

   dataset_dir: ${oc.env:MY_ROBOT_DATA_ROOT,/path/to/my_robot_data}
   tasks: [my_task]

   visual_prompt:
     spatial_weights: {none: 0.2, bbox: 0.8, point: 0.0}
     trajectory_probability: 0.8

   # Replace with your head-camera calibration & TCP offsets
   front_image_size: [848, 480]
   front_intrinsics: [fx, fy, cx, cy]
   front_distortion: [0.0, 0.0, 0.0, 0.0, 0.0]
   traj_tcp_offsets_m:
     - [0.0, 0.0, 0.20]
     - [0.0, 0.0, 0.20]
   front_camera_to_left_base:  [...]
   front_camera_to_right_base: [...]

   normalization_stats_path: ${oc.env:MY_ROBOT_STATS,/path/to/my_robot_data/meta/normalization_stats.npy}
   ```

2. **Create a finetune config** `configs/finetune_my_robot.yaml` (modeled on `configs/finetune_xtrainer_tictactoe.yaml`):

   ```yaml
   defaults:
     - train
     - override /dataloader: my_robot
     - _self_

   training:
     finetune_ckpt_path: ${oc.env:STEER_S1_PRETRAIN_CKPT,/path/to/ckpt/Steer-S1-Pretrain}
     learning_rate: 1.0e-4
     num_epochs: 10
     batch_size: 8
     save_steps: 500
     output_path: outputs/finetune_my_robot
   ```

3. **Launch distributed post-training from `Steer-S1-Pretrain`**:

   ```bash
   STEER_S1_PRETRAIN_CKPT="$PWD/ckpt/Steer-S1-Pretrain" \
   MY_ROBOT_DATA_ROOT=/path/to/my_robot_data \
   MY_ROBOT_STATS=/path/to/my_robot_data/meta/normalization_stats.npy \
   NUM_GPUS=4 \
   bash scripts/train.sh --config-name finetune_my_robot
   ```

   Once training finishes, the saved output directory (`outputs/finetune_my_robot/<timestamp>/`) contains `config.yaml`, `checkpoint_step_*.safetensors`, `normalization_stats.npy`, and `tokenizer/`, and can be served immediately with `bash scripts/deploy.sh <output_dir> --inference-mode sync --port 8848`.
