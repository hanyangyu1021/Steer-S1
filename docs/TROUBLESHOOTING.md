# Troubleshooting & Validation

Common installation, download, inference, and `S2+S1` VLM integration pitfalls—plus quick verification commands.

---

## 1. Installation & Environment

### Verified OpenWAM / Steer-S1 Package Versions

Validated on Ubuntu 24.04 / NVIDIA A800 & H100 (CUDA 12.8):

| Package | Verified Version | Constraint in `pyproject.toml` |
|---|---|---|
| Python | `3.10.12` (also tested on `3.11` / `3.12`) | `>=3.10` |
| CUDA / PyTorch | `CUDA 12.8`, `torch==2.7.1+cu128` | `torch>=2.5,<3` |
| `torchvision` / `torchaudio` | `0.22.1+cu128` / `2.7.1+cu128` | `torchvision>=0.15,<1` |
| `triton` | `3.3.1` | — |
| `transformers` | `5.16.1` | `>=5.5,<6` |
| `diffusers` | `0.40.0` | `>=0.38,<1` |
| `accelerate` | `1.14.0` | `>=1.0,<2` |
| `deepspeed` | `0.18.9` | `>=0.18.5,<0.19` |
| `safetensors` | `0.8.0` | `>=0.4,<1` |
| `hydra-core` / `omegaconf` | `1.3.6` / `2.3.1` | `>=1.3,<2` / `>=2.3,<3` |
| `websockets` / `msgpack` | `16.1.1` / `1.2.2` | `>=16,<17` / `>=1,<2` |
| `modelscope` | `1.40.0` | `>=1.13,<2` |
| `timm` / `einops` | `1.0.29` / `0.8.2` | `>=1.0.20,<1.1` / `>=0.7,<1` |
| `av` / `opencv-python` | `17.1.0` / `4.14.0.94` | `>=12,<18` / `>=4.7,<5` |
| `numpy` / `scipy` / `pillow` | `2.5.3` / `1.18.1` / `12.3.0` | `>=1.24,<3` / `>=1.10,<2` / `>=10,<13` |
| `swanlab` | `>=0.7.11` | `>=0.7.11,<1` |

### Common Install Issues

- **`deepspeed` build failure (`gcc` missing or `nvcc` version mismatch):**
  Install system build tools (`sudo apt-get install -y build-essential ninja-build`) and skip ahead-of-time custom CUDA op compilation:
  ```bash
  DS_BUILD_OPS=0 pip install -e .
  ```
  Standard DeepSpeed ZeRO-2/3 and `bf16` training work out of the box without pre-built ops.

- **PyTorch replaced by a CPU-only wheel during `pip install -e .`:**
  Always install `torch`, `torchvision`, and `torchaudio` from the PyTorch CUDA wheel index (`--index-url https://download.pytorch.org/whl/cu128`) **before** running `pip install -e .`. Verify afterwards:
  ```bash
  python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
  ```

- **Reusing an existing CUDA 12.6 / PyTorch 2.7.0 environment (`transformers 4.5x`, `deepspeed 0.16.x`, `websockets 12.x`):**
  If you already have a working OpenWAM/VLA environment and do not want `pip` to upgrade dependencies, install without dependency resolution:
  ```bash
  pip install --no-deps --no-build-isolation -e .
  ```
  Wan2.2 checkpoint loading, WebSocket policy serving, and RoboTwin/RoboDojo evaluation have also been verified with `torch 2.7.0+cu126`, `transformers 4.51.1`, `diffusers 0.31.0`, `deepspeed 0.16.4`, and `websockets 12.0`.

- **`ImportError: libGL.so.1` (`cv2`) or `av` / `ffmpeg` errors:**
  Install system media libraries:
  ```bash
  sudo apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0
  ```
  (Alternatively, install `opencv-python-headless` on headless servers.)

- **`flash-attn` not installed:**
  `flash-attn` (v2 or v3) is optional. When absent, Steer-S1 automatically falls back to PyTorch's native SDPA (`scaled_dot_product_attention`) with no configuration changes required.

---

## 2. ModelScope Downloads (`modelscope.ai`)

Both `hanyangyu1021/Steer-S1-ckpt` and `hanyangyu1021/Steer-S1-data` are hosted on the **international** ModelScope site (`modelscope.ai`), not `modelscope.cn`. If `modelscope download` returns `404 Not Found`, export both endpoint variables first:

```bash
export MODELSCOPE_ENDPOINT=https://www.modelscope.ai
export MODELSCOPE_DOMAIN=www.modelscope.ai
```

---

## 3. Inference & System 2 VLM API (`S2+S1`)

- **Simulator environment missing `httpx` / `websockets` / `msgpack`:**
  Keep `RoboTwin` and `RoboDojo` in separate conda/venv environments from `steer-s1`, and install only the lightweight client packages inside the simulator env:
  ```bash
  pip install httpx websockets msgpack
  ```

- **`codex` binary not found when launching `S2+S1`:**
  By default (`GPT_BACKEND=auto`), Steer-S1 uses standard HTTP `/chat/completions` (`chat`), which does **not** require the `codex` CLI. If you have `GPT_CODEX_AUTH_HOME` or `GPT_BACKEND=codex` set in your shell, unset them or explicitly export `GPT_BACKEND=chat` (or `responses`).

- **Azure / custom OpenAI-compatible gateway returns `401 Unauthorized`:**
  If your gateway expects an `api-key` HTTP header rather than `Authorization: Bearer`, set:
  ```bash
  export GPT_API_AUTH_HEADER=api-key
  ```

- **Degraded rollouts across consecutive episodes in Python API:**
  Always call `policy.reset()` at the start of every new episode—especially for `Steer-S1-RoboDojo`, which maintains an observation history buffer (anchor frame + 7 past frames).

- **Offline training without SwanLab account:**
  Prepend `SWANLAB_MODE=disabled` to `bash scripts/train.sh ...`.

---

## 4. Unit Test Validation

Run CPU-friendly unit tests for the benchmark harnesses and VLM backends:

```bash
pytest -q \
  benchmarks/robotwin/gpt/test_backend.py \
  benchmarks/robotwin/gpt/visual_wam/test_online.py \
  benchmarks/robodojo/gpt/test_backend.py \
  benchmarks/robodojo/gpt/visual_wam/test_online.py \
  benchmarks/robodojo/gpt/visual_wam/test_execution_receipts.py \
  benchmarks/robodojo/gpt/visual/test_coordinate_frame.py
```
