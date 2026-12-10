<div align="center">

# Steer-S1: Scaling World-Action Models via Steerability Pretraining

<a href="https://arxiv.org/pdf/2612.15277"><img src="https://img.shields.io/badge/arXiv-2612.15277-b31b1b.svg"></a> &nbsp;
<a href="https://hanyangyu1021.github.io/Steer-S1"><img src="https://img.shields.io/badge/Project-Page-blue.svg"></a> &nbsp;
<a href="https://youtu.be/6qsdo36M62k"><img src="https://img.shields.io/badge/YouTube-Demo-FF0000.svg?logo=youtube&logoColor=white"></a> &nbsp;
<a href="https://huggingface.co/Hanyangyu/Steer-S1-ckpt"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-FFD21E.svg"></a> &nbsp;
<a href="https://www.modelscope.ai/models/hanyangyu1021/Steer-S1-ckpt"><img src="https://img.shields.io/badge/ModelScope-Checkpoints-624aff.svg"></a> &nbsp;
<a href="https://www.modelscope.ai/datasets/hanyangyu1021/Steer-S1-data"><img src="https://img.shields.io/badge/ModelScope-Datasets-624aff.svg"></a> &nbsp;
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg"></a>

<p>
  <a href="#quick-start"><b>[Quick Start]</b></a> &nbsp;
  <a href="#main-results"><b>[Main Results]</b></a> &nbsp;
  <a href="#checkpoints--datasets"><b>[Checkpoints &amp; Data]</b></a> &nbsp;
  <a href="#direct-inference"><b>[Direct Inference]</b></a> &nbsp;
  <a href="#robotwin-20"><b>[RoboTwin]</b></a> &nbsp;
  <a href="#robodojo"><b>[RoboDojo]</b></a> &nbsp;
  <a href="docs/POSTTRAIN.md"><b>[Post-training]</b></a> &nbsp;
  <a href="docs/CUSTOM_DATA.md"><b>[Custom Data]</b></a> &nbsp;
  <a href="docs/TROUBLESHOOTING.md"><b>[Troubleshooting]</b></a>
</p>

[Hanyang Yu](https://hanyangyu1021.github.io/)<sup>1,2</sup>,
[Haitao Lin](https://hetolin.github.io/)<sup>2,&dagger;</sup>,
Qijin She<sup>1</sup>,
Wun Lam Yeung<sup>1</sup>,
Yu Liu<sup>3,2</sup>,
Yutong Wang<sup>1</sup>,
[Jingbo Zhang](https://eckertzhang.github.io/)<sup>2</sup>,
Zeyu Huang<sup>2</sup>,
He Zhang<sup>2</sup>,
Zeming Li<sup>1</sup>,
[Ping Tan](https://ece.hkust.edu.hk/pingtan)<sup>1,&dagger;</sup>

<sup>1</sup>The Hong Kong University of Science and Technology,
<sup>2</sup>Tencent Robotics X,
<sup>3</sup>Jilin University  
<sup>&dagger;</sup>Corresponding Author

<img src="assets/teaser.png" width="95%">

</div>

**Steer-S1** is a steerable **World-Action Model (WAM)** that unifies the task-level understanding and long-horizon reasoning of frontier VLMs with the precise, efficient control of learned action priors. Enabled by large-scale **Steerability Pretraining** on **SteerData** (6.5K hours, 700K episodes) and **Guidance Progress Modeling (GPM)**, Steer-S1 executes fine manipulation independently (`S1`) or follows external VLM guidance (`S2+S1`)—subtask instructions (*what*), target bounding boxes (*which*), and 2D end-effector trajectories (*how*)—in a unified two-system framework.

---

## News

- **[2026.12.10] Technical Report on arXiv!** Our paper is now available on [arXiv (`2612.15277`)](https://arxiv.org/pdf/2612.15277).
- **[2026.12.08] Steer-S1 Initial Release!** Code, [Project Page](https://hanyangyu1021.github.io/Steer-S1), [YouTube Demo](https://youtu.be/6qsdo36M62k), all three checkpoints (`Steer-S1-Pretrain`, `Steer-S1-RoboTwin-2.0`, `Steer-S1-RoboDojo`) on [Hugging Face (`Hanyangyu/Steer-S1-ckpt`)](https://huggingface.co/Hanyangyu/Steer-S1-ckpt) & [ModelScope (`hanyangyu1021/Steer-S1-ckpt`)](https://www.modelscope.ai/models/hanyangyu1021/Steer-S1-ckpt), and the RoboTwin 2.0 + RoboDojo spatial guidance datasets at [`hanyangyu1021/Steer-S1-data`](https://www.modelscope.ai/datasets/hanyangyu1021/Steer-S1-data) are now publicly available.

---

## Method

<div align="center">
<img src="assets/overall.png" width="95%">
</div>

Steer-S1 couples a `Wan2.2-TI2V-5B` video backbone with a dedicated Action Expert in a Mixture-of-Transformers (MoT) architecture trained via joint flow matching:

- **Steerability Pretraining (6.5K hrs / 700K eps):** Jointly develops manipulation priors and visual steerability with independent spatial guidance masking (`p = 0.3`). Scaling pretraining data from 750 to 6,500 hours lifts randomized RoboTwin 2.0 success by **+55 pp** (`25% -> 80%`, vs. `+11 pp` for standard WAM pretraining).
- **Guidance Progress Modeling (GPM):** Predicts future video frames where bounding boxes track moving target objects and 2D trajectories retain only the remaining motion, supervising guidance adherence without an extra progress head.
- **Two-System Framework (`S2+S1`):** Runs autonomously as System 1 (`S1`) or takes iteratively updated subtask/box/trajectory guidance from any frontier VLM API (`S2+S1`).

---

## Main Results

| Benchmark | Method | Clean / Progress | Randomized / Success | Overall |
|---|---|---|---|---|
| **RoboTwin 2.0** *(50 tasks)* | **`Steer-S1 (S2+S1)`** | **90.80%** *(C2C)* | **69.40%** *(C2R)* | **80.10%** |
| **RoboDojo** *(5 categories)* | **`Steer-S1 (S2+S1)`** | **41.67** *(Avg. Progress)* | **34.24%** *(Success Rate)* | **#1 across all 5 categories** |

---

## Quick Start

Steer-S1 shares the [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM) Python/CUDA stack (Linux, Python 3.10–3.12, NVIDIA GPU with CUDA 12.8 recommended; CUDA 12.6 also works).

```bash
# 1) System prerequisites (Ubuntu / Debian)
sudo apt-get update && sudo apt-get install -y --no-install-recommends \
  build-essential ninja-build git ffmpeg libgl1 libglib2.0-0

# 2) Clone & create environment
git clone https://github.com/hanyangyu1021/Steer-S1.git
cd Steer-S1
conda create -n steer-s1 python=3.10 -y
conda activate steer-s1

# 3) Install PyTorch matching your CUDA version first, then install steer-s1
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu128
DS_BUILD_OPS=0 pip install -e .
```

> **Notes:** `flash-attn` (v2/v3) is optional (falls back automatically to PyTorch SDPA). Keep simulator environments (`RoboTwin` / `RoboDojo`) separate from `steer-s1`—they communicate over WebSocket (`pip install httpx websockets msgpack` on the simulator side). For exact verified package versions, reusing an existing CUDA 12.6 env, or installation issues, see **[`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md)**.

---

## Checkpoints & Datasets

Checkpoints are hosted on both **[Hugging Face](https://huggingface.co/Hanyangyu/Steer-S1-ckpt)** and **[ModelScope (`modelscope.ai`)](https://www.modelscope.ai/models/hanyangyu1021/Steer-S1-ckpt)**; post-training datasets are hosted on **[ModelScope (`modelscope.ai`)](https://www.modelscope.ai/datasets/hanyangyu1021/Steer-S1-data)**.

### Released Checkpoints ([Hugging Face](https://huggingface.co/Hanyangyu/Steer-S1-ckpt) &middot; [ModelScope](https://www.modelscope.ai/models/hanyangyu1021/Steer-S1-ckpt))

Each folder is self-contained (`config.yaml`, `checkpoint_step_*.safetensors`, `tokenizer/`, and `normalization_stats.npy` for fine-tuned models):

| Checkpoint | Subfolder | Purpose | Hugging Face (`pip install -U huggingface_hub`) | ModelScope (`pip install modelscope`) |
|---|---|---|---|---|
| **Steer-S1 Pretrain** | `Steer-S1-Pretrain/` | Warm-start for downstream post-training | `hf download Hanyangyu/Steer-S1-ckpt --include "Steer-S1-Pretrain/**" --local-dir ./ckpt` | `modelscope download --model hanyangyu1021/Steer-S1-ckpt --include "Steer-S1-Pretrain/**" --local_dir ./ckpt` |
| **Steer-S1 RoboTwin 2.0** | `Steer-S1-RoboTwin-2.0/` | 50-task RoboTwin policy (`S1` & `S2+S1`) | `hf download Hanyangyu/Steer-S1-ckpt --include "Steer-S1-RoboTwin-2.0/**" --local-dir ./ckpt` | `modelscope download --model hanyangyu1021/Steer-S1-ckpt --include "Steer-S1-RoboTwin-2.0/**" --local_dir ./ckpt` |
| **Steer-S1 RoboDojo** | `Steer-S1-RoboDojo/` | RoboDojo policy with obs. history (`S1` & `S2+S1`) | `hf download Hanyangyu/Steer-S1-ckpt --include "Steer-S1-RoboDojo/**" --local-dir ./ckpt` | `modelscope download --model hanyangyu1021/Steer-S1-ckpt --include "Steer-S1-RoboDojo/**" --local_dir ./ckpt` |

> **ModelScope endpoint:** Because our ModelScope repos live on the international site (`modelscope.ai`), run `export MODELSCOPE_ENDPOINT=https://www.modelscope.ai MODELSCOPE_DOMAIN=www.modelscope.ai` before calling `modelscope download`.

### Post-training Datasets ([`hanyangyu1021/Steer-S1-data`](https://www.modelscope.ai/datasets/hanyangyu1021/Steer-S1-data))

| Dataset | Subfolder | Contents & Size | Download Command |
|---|---|---|---|
| **RoboTwin 2.0 Guidance** | `robotwin_clean_bbox/` | 50 tasks &times; 50 eps (2,500 HDF5s), bboxes & stats (~52.5 GB) | `modelscope download --dataset hanyangyu1021/Steer-S1-data --include "robotwin_clean_bbox/**" --local_dir ./data/steer-s1-data` |
| **RoboDojo Guidance** | `robodojo/` | 35 `arx_x5` tasks &times; 100 synced HDF5s + SAM3 boxes (~509 GB) | `modelscope download --dataset hanyangyu1021/Steer-S1-data --include "robodojo/**" --local_dir ./data/steer-s1-data` |
| **XTrainer2 Tic-Tac-Toe** | — | 100 real-robot episodes with subtask & box annotations | *Coming soon* |

For full post-training recipes (multi-node `torchrun`, Hydra overrides, output layout), see **[`docs/POSTTRAIN.md`](docs/POSTTRAIN.md)**. For fine-tuning on your own robot or new tasks (HDF5 schema, bbox/TCP annotation scripts, and one-command `scripts/compute_normalization_stats.py`), see **[`docs/CUSTOM_DATA.md`](docs/CUSTOM_DATA.md)**.

---

## Direct Inference

Every fine-tuned checkpoint directory (`ckpt/Steer-S1-RoboTwin-2.0` or `ckpt/Steer-S1-RoboDojo`) works out of the box either as a WebSocket policy server or directly in Python.

### Option A: WebSocket Policy Server (Recommended)

```bash
# Terminal 1 — Launch single-GPU policy server (default port 8848)
bash scripts/deploy.sh ckpt/Steer-S1-RoboTwin-2.0 \
  --device cuda:0 --inference-mode sync --port 8848

# Terminal 2 — Quick smoke test (or pass --head-camera / --prompt for real images)
python scripts/inference_test/inference_single_test.py --test --server ws://127.0.0.1:8848
```

See [`benchmarks/README.md`](benchmarks/README.md) for the full WebSocket protocol and `benchmarks.utils.WSPolicyClient`.

### Option B: Direct In-Process Python API

```python
from omegaconf import OmegaConf
from PIL import Image
from steer_s1.deploy.server import build_server_from_config

policy = build_server_from_config(
    cfg=OmegaConf.load("configs/deploy.yaml"),
    ckpt_dir="ckpt/Steer-S1-RoboTwin-2.0",  # or "ckpt/Steer-S1-RoboDojo"
    device="cuda:0",
)
policy.reset()

obs = {
    "images": {
        "head_camera": Image.open("/path/to/head.png"),        # required
        "left_wrist_camera": Image.open("/path/to/left.png"),  # optional
        "right_wrist_camera": Image.open("/path/to/right.png"),
    },
    "prompt": "pick up the red bottle",
    "state": [0.0] * 20,  # [L_xyz(3), L_rot6d(6), L_grip(1), R_xyz(3), R_rot6d(6), R_grip(1)]
    # Optional S2+S1 spatial guidance in normalized [0, 1] head-camera coordinates:
    "visual_prompt": {
        "camera": "head_camera",
        "prompt_mode": "bbox_traj",  # "bbox_traj" | "bbox_only" | "traj_only"
        "coordinate_frame": "head_camera",
        "target_bboxes": [[0.42, 0.35, 0.54, 0.62]],
        "coarse_trajectories": {"left": None, "right": [[0.65, 0.75], [0.55, 0.58], [0.48, 0.48]]},
    },
    "return_chunk": False,  # True -> result["actions"] returns all 32 steps
}
action = policy.predict(obs)["action"]  # 20-D denormalized action in physical units
```

### Connecting Your Own System 2 VLM API (`S2+S1`)

Both fine-tuned checkpoints are steerable `S2+S1` policies. To unlock full guided performance, connect any OpenAI-compatible VLM endpoint (OpenAI, Gemini, OpenRouter, or self-hosted vLLM/SGLang):

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"   # or any OpenAI-compatible base URL
export GPT_MODEL="your-vlm-model-name"               # e.g., gpt-4o, gemini-2.5-pro, Qwen/Qwen2.5-VL-72B-Instruct
export GPT_BACKEND="chat"                            # chat (default in auto) | responses | codex | auto
export GPT_REASONING_EFFORT="medium"                 # optional: low | medium | high | xhigh
```

---

## RoboTwin 2.0

```bash
# Post-training (see docs/POSTTRAIN.md for multi-node & Hydra options)
STEER_S1_PRETRAIN_CKPT="$PWD/ckpt/Steer-S1-Pretrain" \
ROBOTWIN_BBOX_ROOT="$PWD/data/steer-s1-data/robotwin_clean_bbox" \
bash scripts/train.sh --config-name finetune_robotwin

# 1) Start System 1 policy server
bash scripts/deploy.sh ckpt/Steer-S1-RoboTwin-2.0 --inference-mode sync --port 8848

# 2a) Evaluate Standalone S1
ROBOTWIN_PATH=/path/to/RoboTwin ROBOTWIN_PYTHON=/path/to/envs/robotwin/bin/python \
bash benchmarks/robotwin/single_eval.sh adjust_bottle demo_clean steer_s1 0

# 2b) Evaluate VLM-Guided S2+S1 (recommended)
OPENAI_API_KEY="..." OPENAI_BASE_URL="https://api.openai.com/v1" \
GPT_MODEL="your-vlm-model-name" GPT_BACKEND="chat" \
ROBOTWIN_PATH=/path/to/RoboTwin ROBOTWIN_PYTHON=/path/to/envs/robotwin/bin/python \
bash benchmarks/robotwin/gpt/visual_wam_eval.sh adjust_bottle demo_randomized 0 10 0
```

Details & multi-task sweeps: [`benchmarks/robotwin/README.md`](benchmarks/robotwin/README.md) & [`benchmarks/robotwin/gpt/README.md`](benchmarks/robotwin/gpt/README.md).

---

## RoboDojo

```bash
# Post-training (enables observation history + SAM3 bbox/TCP guidance)
STEER_S1_PRETRAIN_CKPT="$PWD/ckpt/Steer-S1-Pretrain" \
ROBODOJO_ROOT="$PWD/data/steer-s1-data/robodojo/RoboDojo_hdf5_synced" \
ROBODOJO_BBOX_ROOT="$PWD/data/steer-s1-data/robodojo/sam3_dojo_export" \
bash scripts/train.sh --config-name finetune_robodojo

# Evaluate Standalone S1 (add --gpt-visual with VLM env vars for S2+S1)
ROBODOJO_PATH=/path/to/RoboDojo \
CKPT_DIR="$PWD/ckpt/Steer-S1-RoboDojo" \
POLICY_PYTHON=/path/to/envs/steer-s1/bin/python \
EVAL_PYTHON=/path/to/envs/robodojo/bin/python \
GPU_IDS=0,1,2,3 bash benchmarks/robodojo/run_eval.sh --gpt-visual
```

Details & task recipes: [`benchmarks/robodojo/README.md`](benchmarks/robodojo/README.md), [`docs/robodojo_harness.md`](docs/robodojo_harness.md), and [`docs/robodojo_history.md`](docs/robodojo_history.md).

---

## Real-Robot Tic-Tac-Toe & Custom Robots

- **Real-Robot XTrainer2 Tic-Tac-Toe (`S2+S1`):** Post-train via `configs/finetune_xtrainer_tictactoe.yaml` and deploy with `benchmarks.real_tictactoe.openpi_bridge`. See [`benchmarks/real_tictactoe/README.md`](benchmarks/real_tictactoe/README.md).
- **Custom Robots / New Tasks:** See **[`docs/CUSTOM_DATA.md`](docs/CUSTOM_DATA.md)** for HDF5 schemas, bbox/TCP annotation (`scripts/annotate_xtrainer_v3_bbox_red.py`, `scripts/convert_xtrainer_v3_to_xtrainer2_format.py`), and one-command stats generation (`scripts/compute_normalization_stats.py`).

---

## Repository & Documentation Map

```text
steer_s1/           Core MoT WAM architecture, GPM dataloaders, trainer & WebSocket policy server
configs/            Hydra configs (finetune_robotwin, finetune_robodojo, finetune_xtrainer_tictactoe, deploy)
benchmarks/         RoboTwin 2.0, RoboDojo, and real-robot XTrainer2 Tic-Tac-Toe harnesses (S1 & S2+S1)
scripts/            train.sh, deploy.sh, compute_normalization_stats.py & real-robot data/bbox tools
docs/
  POSTTRAIN.md        Post-training guide (downloads, multi-node torchrun, Hydra overrides, ckpt layout)
  CUSTOM_DATA.md      Custom-robot HDF5 schema, bbox & 2D TCP projection, normalization_stats.npy CLI
  TROUBLESHOOTING.md  Verified package versions, install/API troubleshooting & unit tests
  robodojo_harness.md RoboDojo task recipes & S2+S1 harness notes
  robodojo_history.md Observation history conditioning guide
```

---

## TODO

- [x] Launch project website & demo video
- [x] Release post-training, direct inference & evaluation code (`S1` and `S2+S1`)
- [x] Release pretrained & fine-tuned checkpoints (`Steer-S1-Pretrain`, `Steer-S1-RoboTwin-2.0`, `Steer-S1-RoboDojo`)
- [x] Release RoboTwin 2.0 & RoboDojo guidance datasets (`Steer-S1-data`)
- [x] Release paper on arXiv ([arXiv:2612.15277](https://arxiv.org/pdf/2612.15277))
- [ ] Release real-robot Tic-Tac-Toe guidance dataset

---

## Acknowledgement

Steer-S1 builds upon the shoulders of many great open-source projects and datasets. We gratefully acknowledge:

- **[OpenWAM](https://github.com/OpenWAM-Official/OpenWAM)** for the modular World-Action Model codebase, training infrastructure, and deployment framework.
- **[Wan2.2](https://github.com/Wan-Video/Wan2.2)** and **[DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio)** for the `Wan2.2-TI2V-5B` video generation backbone and diffusion utilities.
- **[RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin)**, **[RoboDojo](https://github.com/XPolicyLab/RoboDojo)** / **[XPolicyLab](https://github.com/XPolicyLab/XPolicyLab)**, and **[OpenPI](https://github.com/Physical-Intelligence/openpi)** for simulation benchmarks and real-robot evaluation protocols.
- **[Hugging Face](https://huggingface.co/)** and **[ModelScope](https://www.modelscope.ai/)** for hosting the Steer-S1 checkpoints and post-training datasets, and the creators of **InternData-A1**, **DROID**, **XDOF**, **AgiBot World**, and **MimicGen** for making large-scale robot demonstrations openly available.

---

## Citation

If you find Steer-S1 useful in your research, please consider citing:

```bibtex
@article{yu2026steers1,
  title   = {Steer-S1: Scaling World-Action Models via Steerability Pretraining},
  author  = {Hanyang Yu and Haitao Lin and Qijin She and Wun Lam Yeung and Yu Liu and Yutong Wang and Jingbo Zhang and Zeyu Huang and He Zhang and Zeming Li and Ping Tan},
  journal = {arXiv preprint arXiv:2612.15277},
  year    = {2026}
}
```
