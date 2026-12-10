# RoboTwin 2.0 Evaluation

Two processes: the **Steer-S1 policy server** (this repo's env, holds the model) and the **RoboTwin client** (its own env). They talk over WebSocket ([wire protocol](../README.md)), so the two environments never interfere.

VLM-guided (`S2+S1`) online evaluation lives under
[`gpt/`](gpt/README.md). This benchmark owns its complete VLM backend and
task recipes; other benchmarks may provide independent implementations.

Commands below assume conda at `/path/to/miniconda3` and the RoboTwin checkout at `/path/to/RoboTwin` — substitute your actual paths.

## 1. Environment Setup

Build the RoboTwin env separately from Steer-S1's (do not mix them):

```bash
git clone https://github.com/RoboTwin-Platform/RoboTwin.git /path/to/RoboTwin
# follow RoboTwin's official installation guide → conda env "robotwin" + task assets

/path/to/miniconda3/envs/robotwin/bin/pip install websockets pyyaml   # client deps Steer-S1 needs
```

- `ROBOTWIN_PATH` → the checkout; `ROBOTWIN_PYTHON` → `/path/to/miniconda3/envs/robotwin/bin/python`. Every eval command needs both (`single_eval.sh` refuses to start without them).
- Headless nodes normally work as-is: SAPIEN renders offscreen through its bundled Vulkan loader, no X server needed. Only if you hit a display/EGL error at SAPIEN import, prefix the command with `xvfb-run -a`.

**Verified versions.** The adapter (`eval_policy_wrapper.py`) loads RoboTwin's `script/eval_policy.py` by path and patches it, so it is tied to the upstream layout. The combination below is what the released checkpoints were evaluated with; other versions may work but are unverified (the wrapper prints a warning when the RoboTwin commit differs, `ROBOTWIN_SKIP_VERSION_CHECK=1` silences it).

| Component | Version |
|---|---|
| RoboTwin | commit `0aeea2d669c0f8516f4d5785f0aa33ba812c14b4` (2026-04-19) |
| Python (RoboTwin env) | 3.10 |
| SAPIEN | 3.0.0b1 |
| cuRobo | v0.7.8, built into `<RoboTwin>/envs/curobo` by RoboTwin's `script/_install.sh` |
| warp-lang | 1.13.0 |
| mplib | 0.2.1 |
| torch (RoboTwin env) | 2.4.1 (the policy server uses Steer-S1's own env) |

## 2. Start the Policy Server

Point `scripts/deploy.sh` at your fine-tuned RoboTwin checkpoint directory (must contain `config.yaml`, `checkpoint_step_*.safetensors`, `normalization_stats.npy`, and `tokenizer/`):

```bash
bash scripts/deploy.sh /path/to/Steer-S1-RoboTwin-2.0
```

WebSocket port 8848 by default (`--port` to change). Keep it running.

## 3. Run the Evaluation

### VLM-guided `S2+S1` Evaluation (Recommended)

See [`gpt/README.md`](gpt/README.md) or launch directly with `benchmarks/robotwin/gpt/visual_wam_eval.sh` (using `OPENAI_API_KEY` / `OPENAI_BASE_URL` or `GPT_BACKEND=codex`).

### Standalone `S1` Evaluation

Single task — args are `task_name task_config ckpt_setting gpu_id [port] [host]`:

```bash
ROBOTWIN_PATH=/path/to/RoboTwin \
ROBOTWIN_PYTHON=/path/to/miniconda3/envs/robotwin/bin/python \
bash benchmarks/robotwin/single_eval.sh adjust_bottle demo_clean steer_s1 0
```

All 50 tasks (`-m` mode, `-n` run name, `-d` checkpoint dir; tasks = names, comma lists, `all`, or a file):

```bash
ROBOTWIN_PATH=/path/to/RoboTwin \
ROBOTWIN_PYTHON=/path/to/miniconda3/envs/robotwin/bin/python \
bash benchmarks/robotwin/multi_eval.sh -m demo_clean -n run1 \
  -d /path/to/Steer-S1-RoboTwin-2.0 all
```

`benchmarks/robotwin/policy_config.yml` must match the checkpoint: `action_type: ee` + `state_dim: 20` (end-effector, the released checkpoints) or `action_type: qpos` + `state_dim: 14` (joint-space).

<details>
<summary><b>Notes & troubleshooting</b></summary>

- Start the server first; the client health-checks it for up to 300 s, then aborts. Remote server: pass `[host]`/`[port]` (single) or `--host`/`--port` (multi); defaults `127.0.0.1:8848`.
- `task_config` ∈ {`demo_clean`, `demo_randomized`}; `ckpt_setting` is only a label in RoboTwin's result filenames; `-d` is used for log placement — weights never load client-side.
- `ROBOTWIN_TEST_NUM=5` caps episodes per task for a quick smoke run (default 100/task; the full `all` run takes many GPU-hours per mode).
- Don't call RoboTwin's `eval_policy.py` directly — go through `eval_policy_wrapper.py`. Its startup messages are expected; each one works around a known crash in the verified stack:
  - `prewarmed CUDA/Curobo before SAPIEN import` — cuRobo must initialise CUDA before SAPIEN's Vulkan context exists, otherwise the first plan segfaults.
  - `patched warp.torch compatibility namespace` — cuRobo v0.7.8 still calls `warp.torch.*`, which warp ≥ 1.x no longer ships; the wrapper aliases the new top-level functions.
  - `SAPIEN EGL ICD: …` (from `single_eval.sh`) — SAPIEN's EGL probe crashes on images without `/usr/share/glvnd/egl_vendor.d`; the script points it at SAPIEN's bundled ICD instead.
  - `RoboTwin commit=… eval_policy.py sha256=…` — provenance of the RoboTwin code actually loaded; a `WARNING` follows if the commit differs from the verified one or files under `script/ envs/ task_config/ policy/` are locally modified. Check out the verified commit before debugging anything else.
- If cuRobo planning itself fails, set `ROBOTWIN_ENABLE_PLANNER_FALLBACK=1` to plan with `mplib_RRT` instead (slower, results not comparable to the tables below).
- Read-only checkout? Set `ROBOTWIN_RUNTIME_ROOT` to a writable dir. Per-task step limits: `benchmarks/robotwin/step_limits.yml` (all commented out by default; read once at startup).
- Results: RoboTwin's native `eval_result/` inside the checkout (or runtime root); `multi_eval.sh` also tees per-task logs under `<ckpt_dir>/robotwin_eval_logs/…`, records the run there (`run.env` — shell-quoted, `source`-able — plus verbatim copies of the `policy_config.yml` and `step_limits.yml` used), and prints each task's `Success rate`.

</details>
