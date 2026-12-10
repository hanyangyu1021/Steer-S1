# Steer-S1 Post-training Guide

This guide covers end-to-end **Steerability Post-training** from the released [`Steer-S1-Pretrain`](https://www.modelscope.ai/models/hanyangyu1021/Steer-S1-ckpt) checkpoint across RoboTwin 2.0, RoboDojo, real-robot XTrainer2 Tic-Tac-Toe, and custom robots.

---

## 1. Download Pretrained Checkpoint & Post-training Datasets

Checkpoints are hosted on both **[Hugging Face (`Hanyangyu/Steer-S1-ckpt`)](https://huggingface.co/Hanyangyu/Steer-S1-ckpt)** and **[ModelScope (`hanyangyu1021/Steer-S1-ckpt`)](https://www.modelscope.ai/models/hanyangyu1021/Steer-S1-ckpt)**; post-training datasets are hosted on ModelScope at [`hanyangyu1021/Steer-S1-data`](https://www.modelscope.ai/datasets/hanyangyu1021/Steer-S1-data) (`modelscope.ai`):

```bash
# 1) Pretrained warm-start checkpoint (~24.8 GB, self-contained with config.yaml + tokenizer/)
# Option A: Hugging Face
hf download Hanyangyu/Steer-S1-ckpt \
  --include "Steer-S1-Pretrain/**" \
  --local-dir ./ckpt

# Option B: ModelScope (international site)
export MODELSCOPE_ENDPOINT=https://www.modelscope.ai
export MODELSCOPE_DOMAIN=www.modelscope.ai  # for older modelscope versions

modelscope download --model hanyangyu1021/Steer-S1-ckpt \
  --include "Steer-S1-Pretrain/**" \
  --local_dir ./ckpt

# 2) RoboTwin 2.0 guidance dataset (~52.5 GB)
modelscope download --dataset hanyangyu1021/Steer-S1-data \
  --include "robotwin_clean_bbox/**" \
  --local_dir ./data/steer-s1-data

# 3) RoboDojo guidance dataset (~509 GB: synced HDF5 + SAM3 bbox annotations)
modelscope download --dataset hanyangyu1021/Steer-S1-data \
  --include "robodojo/**" \
  --local_dir ./data/steer-s1-data
```

Expected local layout:

```text
ckpt/
└── Steer-S1-Pretrain/
    ├── checkpoint_step_13208.safetensors
    ├── config.yaml
    └── tokenizer/
data/steer-s1-data/
├── robotwin_clean_bbox/
│   ├── meta/robotwin_demo_clean_canonical_normalization_stats.npy
│   └── <task>/demo_clean/{data/episode*.hdf5, instructions/episode*.json, scene_info.json}
└── robodojo/
    ├── RoboDojo_hdf5_synced/
    │   ├── meta/robodojo_canonical_normalization_stats.npy
    │   └── <task>/arx_x5/data/episode_*.hdf5
    ├── sam3_dojo_export/<task>/arx_x5/annotations/episode_*.json
    └── scripts/sync_robodojo_hdf5.py
```

> **Self-contained loading:** When `training.finetune_ckpt_path` points to `ckpt/Steer-S1-Pretrain`, post-training builds the full Wan2.2-TI2V-5B + Action Expert architecture directly from `config.yaml` and `tokenizer/` inside that folder—no separate base-model download is required.

---

## 2. Environment Variables & Distributed Launcher

All post-training YAML configs read asset paths from environment variables (and auto-discover the precomputed `meta/*_canonical_normalization_stats.npy` files):

```bash
export STEER_S1_ROOT="$PWD"
export STEER_S1_PRETRAIN_CKPT="$PWD/ckpt/Steer-S1-Pretrain"
export ROBOTWIN_BBOX_ROOT="$PWD/data/steer-s1-data/robotwin_clean_bbox"
export ROBODOJO_ROOT="$PWD/data/steer-s1-data/robodojo/RoboDojo_hdf5_synced"
export ROBODOJO_BBOX_ROOT="$PWD/data/steer-s1-data/robodojo/sam3_dojo_export"
export XTRAINER_TICTACTOE_ROOT=/path/to/xtrainer_tictactoe
```

`scripts/train.sh` wraps `torchrun` + DeepSpeed ZeRO-2 (via HuggingFace Accelerate) across all visible GPUs by default:

| Variable / Override | Purpose | Example |
|---|---|---|
| `NPROC_PER_NODE` | GPUs per node (defaults to all visible GPUs) | `NPROC_PER_NODE=8` |
| `NNODES` / `NODE_RANK` / `MASTER_ADDR` / `MASTER_PORT` | Multi-node distributed training | `NNODES=4 NODE_RANK=0 MASTER_ADDR=10.0.0.1` |
| `SWANLAB_MODE=disabled` | Disable online SwanLab logging | `SWANLAB_MODE=disabled bash scripts/train.sh ...` |
| `dataloader.tasks=[...]` | Restrict to a subset of tasks (great for smoke tests) | `dataloader.tasks=[adjust_bottle]` |
| `training.batch_size` / `gradient_accumulation_steps` | Tune per-GPU batch & effective batch size | `training.batch_size=4 training.gradient_accumulation_steps=2` |
| `training.output_path` | Custom output directory | `training.output_path=outputs/my_run` |

---

## 3. Benchmark & Real-Robot Recipes

### RoboTwin 2.0 (50 tasks, spatial guidance)

```bash
STEER_S1_PRETRAIN_CKPT="$PWD/ckpt/Steer-S1-Pretrain" \
ROBOTWIN_BBOX_ROOT="$PWD/data/steer-s1-data/robotwin_clean_bbox" \
bash scripts/train.sh --config-name finetune_robotwin
```

Quick 1-task smoke test (offline):

```bash
SWANLAB_MODE=disabled \
STEER_S1_PRETRAIN_CKPT="$PWD/ckpt/Steer-S1-Pretrain" \
ROBOTWIN_BBOX_ROOT="$PWD/data/steer-s1-data/robotwin_clean_bbox" \
bash scripts/train.sh --config-name finetune_robotwin \
  dataloader.tasks=[adjust_bottle] training.num_epochs=1 training.output_path=outputs/smoke_robotwin
```

### RoboDojo (35 tasks, observation history + spatial guidance)

`configs/finetune_robodojo.yaml` enables observation history (episode anchor + 7 past frames; see [`docs/robodojo_history.md`](robodojo_history.md)) together with SAM3 bounding boxes and projected TCP trajectories:

```bash
STEER_S1_PRETRAIN_CKPT="$PWD/ckpt/Steer-S1-Pretrain" \
ROBODOJO_ROOT="$PWD/data/steer-s1-data/robodojo/RoboDojo_hdf5_synced" \
ROBODOJO_BBOX_ROOT="$PWD/data/steer-s1-data/robodojo/sam3_dojo_export" \
bash scripts/train.sh --config-name finetune_robodojo
```

### Real-Robot XTrainer2 Tic-Tac-Toe

First compute `normalization_stats.npy` (if not already present), then launch post-training:

```bash
python scripts/compute_normalization_stats.py \
  --format xtrainer \
  --dataset-dir /path/to/xtrainer_tictactoe \
  --tasks tic_tac_toe \
  --output /path/to/xtrainer_tictactoe/meta/normalization_stats.npy

STEER_S1_PRETRAIN_CKPT="$PWD/ckpt/Steer-S1-Pretrain" \
XTRAINER_TICTACTOE_ROOT=/path/to/xtrainer_tictactoe \
XTRAINER_TICTACTOE_EEF_STATS=/path/to/xtrainer_tictactoe/meta/normalization_stats.npy \
bash scripts/train.sh --config-name finetune_xtrainer_tictactoe
```

### Custom Robots / New Tasks

See **[`docs/CUSTOM_DATA.md`](CUSTOM_DATA.md)** for the full HDF5 schema, bbox annotation & online 2D TCP trajectory projection guide, and one-command `scripts/compute_normalization_stats.py` usage.

---

## 4. Saved Checkpoint Layout & Compatibility

Each training run writes a self-contained checkpoint directory under `training.output_path/<timestamp>/`:

```text
outputs/<run>/<timestamp>/
├── checkpoint_step_<N>.safetensors
├── config.yaml
├── normalization_stats.npy
└── tokenizer/
```

Any saved checkpoint directory can be deployed immediately via `bash scripts/deploy.sh <ckpt_dir> --inference-mode sync --port 8848`.

> **Legacy checkpoint compatibility:** The core package is named `steer_s1` (installed as `steer-s1`). To stay compatible with checkpoints saved prior to the open-source release, the model loaders under `steer_s1/model/video_backbone/` automatically remap legacy `openwam.*` class paths in `config.yaml` to `steer_s1.*`.
