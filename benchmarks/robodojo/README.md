# RoboDojo

Steer-S1 supports **post-training** and **evaluation** on RoboDojo through its standard Hydra training pipeline and XPolicyLab-compatible policy server:

```bash
STEER_S1_PRETRAIN_CKPT=/path/to/Steer-S1-Pretrain \
ROBODOJO_DATA_ROOT=/path/to/robodojo_data \
ROBODOJO_BBOX_DIR=/path/to/robodojo_bbox_annotations \
bash scripts/train.sh --config-name finetune_robodojo
```

See `configs/finetune_robodojo.yaml` and `configs/dataloader/robodojo_bbox.yaml` for the post-training configuration, and the root [README.md](../../README.md) for the general post-training workflow.

**Standalone S1 evaluation** runs through
[XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) via `benchmarks/robodojo/server.py` and `benchmarks/robodojo/run_eval.sh`.

**VLM-guided (`S2+S1`) evaluation** lives under `benchmarks/robodojo/gpt/`. The VLM planner produces bbox / dual-arm trajectories; a proxy server speaks the XPolicyLab protocol and forwards visual guidance to a synchronous Steer-S1 server. See [gpt/README.md](gpt/README.md). Hand-tuned task recipes and their open notes are tracked in [docs/robodojo_harness.md](../../docs/robodojo_harness.md).

The in-process GPT/WAM bridge passes RGB images directly as Pillow images,
avoiding PNG/base64 encoding and decoding. Camera rendering, preprocessing,
history sampling and video recording remain unchanged. Set
`ROBODOJO_INPROCESS_IMAGES=0` before starting the policy server to restore the
encoded path for comparison; WebSocket WAM clients always use encoded images.
Keep `ROBODOJO_RENDER_INTERMEDIATE=1` when preserving the full-render baseline.
`python -m benchmarks.robodojo.benchmark_image_payload --help` describes the
saved-observation pixel-equivalence and CPU timing check. Its timing excludes
simulation, GPT and WAM inference.

### Action frame

With `action_frame: canonical` (the default, sim only) the model reads and predicts the
shared pretraining pose: x forward / y left / z up, gripper z along the fingers, position
at the fingertip TCP (link6 + 0.145 m along link6 x). The environment still speaks link6
world poses, so the eval client converts both ways with the pure-numpy helpers in
`benchmarks/utils/action_conversion.py`:

```python
from benchmarks.utils import eef20d_to_robodojo_link6_16d, robodojo_link6_to_eef20d

proprio = robodojo_link6_to_eef20d(left_ee_pose_wxyz, right_ee_pose_wxyz, left_grip, right_grip)
link6 = eef20d_to_robodojo_link6_16d(action)  # [l_xyz, l_quat_wxyz, l_grip, r_xyz, r_quat_wxyz, r_grip]
```

Poses use the recorded `state/*_ee_poses` convention: env-origin-relative xyz and world
wxyz quaternions. Checkpoints trained before this change used per-arm robot-base link6
poses; evaluate them with `action_frame: legacy`.

## GPT bbox/trajectory evaluation with per-inference visualizations

```bash
# Set ROBODOJO_PATH, CKPT_DIR, POLICY_PYTHON, EVAL_PYTHON, OPENAI_API_KEY, OPENAI_BASE_URL:
ROBODOJO_PATH=/path/to/RoboDojo \
CKPT_DIR=/path/to/robodojo_checkpoint \
POLICY_PYTHON=/path/to/steer_s1/bin/python \
EVAL_PYTHON=/path/to/robodojo/bin/python \
bash benchmarks/robodojo/run_eval.sh --gpt-visual

# Resume without repeating completed episodes:
bash benchmarks/robodojo/run_eval.sh --gpt-visual --resume

# Standalone S1 evaluation (without VLM guidance):
bash benchmarks/robodojo/run_eval.sh
```

To reuse a ChatGPT login instead, set `GPT_BACKEND=codex` and
`GPT_CODEX_AUTH_HOME` to a protected Codex home containing a logged-in
`auth.json`, accessible on the evaluation node. This mode uses the OpenAI
provider, ignores API key/base URL environment variables, and keeps credentials
outside evaluation artifacts. Use `CODEX_BIN` to select the Codex executable.

This uses RoboDojo's specialization of the same GPT visual controller used by
RoboTwin. Each GPU keeps its WAM loaded, with a separate GPT history and artifact
directory per task. The default configuration uses your configured VLM (`GPT_MODEL` /
`GPT_REASONING_EFFORT`), 10 WAM
denoising steps, up to 32 actions per chunk, and three episodes per official task.
The GPT bbox and dual-arm trajectory are supplied to WAM as visual guidance.
By default, `fill_pen_holder`, `insert_key`, `insert_tubes`, `play_Xylophone`,
`pour_balls_into_vase`, `press_by_number`, and `swap_T` use the raw instruction
with WAM. The remaining tasks, including `build_tower`, receive guidance.
Set `ROBODOJO_TEXT_ONLY_TASKS=""` to
enable guidance for all tasks allowed by the checkpoint, or set it to a
comma-separated list of tasks to run without guidance.

For tasks that use guidance, the online VLM planner receives the synchronized
`cam_head`, `cam_left_wrist`, and `cam_right_wrist` RGB views as one 640x768
T-shape image: head in the top 640x512, wrists in the bottom 320x256 panels.
This applies to both GPT and Gemini launchers without extra flags. Wrist views
help identify objects and assess grasp/release state and occlusion; all output
bboxes and trajectories still use normalized head/front-image coordinates.
If a wrist camera is unavailable, its panel is black; the head image is required.
Chat/Responses planners also receive the previous eight accepted observation
composites alongside the current composite and recent
decision history. Image history is cleared at each episode reset; configure its
length with `gpt_visual_replay_images` (default 8).
WAM still receives the original three camera streams. VLM outputs remain
normalized to the top head panel, not to the full composite.
For example, to use Gemini via Chat Completions, set `GPT_BACKEND=chat` and
`GPT_MODEL=gemini-2.5-pro` (or any OpenAI-compatible model name),
with provider-default reasoning and the same structured guidance schema.
Every visual decision still records the overlay and actual WAM input.

All launchers and direct `run_eval.py` calls use the same output settings.
`ROBODOJO_OUTPUT_ROOT` defaults to `<robodojo-root>/eval_result/RoboDojo/_runs`,
`ROBODOJO_RUN_NAME` (or `--run-name`) chooses the run subdirectory, and
`ROBODOJO_OUTPUT_DIR` overrides the complete path. An explicit `--output-dir`
also takes precedence. The default follows the effective `--robodojo-root`,
including overrides passed through a launcher. New runs do not write evaluation
artifacts into the `Steer-S1` repository.

New runs use the layout declared in `output_layout.py` and recorded as
`output_layout_version: 4` in `plan.json`:

```text
RoboDojo/eval_result/RoboDojo/_runs/<run>/
  plan.json
  summary.json
  logs/                         # GPU and task logs
  runtime/                      # ready markers and GPU task state
  checks/                       # artifact audits and checksums
  gpt/<task>/
    videos/                     # native episode videos, _result.json, _stream/
    attempt_*/episode_*/        # each decision's images and planning records
  videos/<task>/                # native results of runs without --gpt-visual
```

Before each task starts, `run_eval.py` replaces RoboDojo's hardcoded result
directory `eval_result/RoboDojo/<task>/OpenWAM/arx_x5/<seed>_<tag>/<run>` with a
link to the run's `videos/` directory, so every file is written inside the run.
Only RoboDojo's temporary `_resume_<run>.json` stays beside that link. Optional
tar backups are controlled separately by `--archive-dir` and require
`--verify-artifacts`. Runs with older layout versions keep their original paths.
To resume a historical run outside the new default root, pass its existing
directory explicitly with `--output-dir <existing-run> --resume`.
Historical `outputs` shortcuts may point to the same run under `eval_runs`.

Under `RoboDojo/eval_result/RoboDojo/_runs/<run>/gpt/<task>/attempt_*/episode_*/`:

- `decision_*_overlay.jpg`: GPT target bbox and left/right trajectory overlay.
- `decision_*_wam_input.png`: the actual rendered visual input sent to WAM.
- `decision_*.json`: GPT request, structured response, and planning metadata.
- `chat_workspace/observations/decision_*/cam_*.jpg`: the images sent to the VLM.
  Each decision JSON records per-camera metadata under `images`; `image` retains
  the head-image metadata.
- `chunk_*_wam.json`: executed WAM chunk and its guidance context.

The first worker with guided work validates an actual GPT-guided WAM chunk
before the other workers with guided work start. Workers running only
unguided tasks can start immediately. Provider HTTP 429 responses retry the same observation
every five minutes without advancing the simulator or counting an episode;
`rate_limit_status.json` records the wait. The Isaac RPC timeout accommodates
this planner wait. `runtime/gpt_guidance.ready` marks the successful end-to-end gate.

The run directory also contains `plan.json`, `summary.json`, and per-GPU/task
logs under `logs/`. Native rollout videos and `_result.json` live in the RoboDojo result
directory linked from the summary. Failed startup attempts remain separate from
completed episodes. A resume reads `_result.json` when RoboDojo has removed the
completed task's temporary resume manifest.

Clients finalize recordings in the native entrypoint's `finally` block, then
exit without Python/Isaac interpreter teardown, which can hang after a fatal
policy RPC. Before unwinding an RPC failure, the client writes a PID-scoped
`runtime/client_gpu<N>_exit.json` receipt. The launcher allows 60 seconds for
cleanup (`--client-shutdown-timeout-s`), then uses bounded process cleanup;
it does not wait for the full task timeout. `summary.json` retains the requested
exit code, actual return code and termination reason. Interrupted episodes are
not scored, and completed native results remain resumable. Valid GPT rate-limit
waits do not request exit and are not affected by this deadline.

## Canonical checkpoint smoke evaluation

`server.py` exposes the XPolicyLab protocol using this checkout's current
synchronous Steer-S1 API. It converts world link6 poses to/from canonical TCP
EEF20, uses all three RGB cameras and the training instruction prefix, and
runs ordinary language-conditioned inference. Each simulator process uses one
environment; independent policy/simulator pairs can run on multiple GPUs.

The protocol also requires `benchmarks/robodojo/requirements.txt`. If you install
them in a separate directory, pass it via `ROBODOJO_RUNTIME_DEPS` (prepended to
`PYTHONPATH` by `run_eval.sh`).

```bash
ROBODOJO_PATH=/path/to/RoboDojo \
CKPT_DIR=/path/to/robodojo_checkpoint \
POLICY_PYTHON=/path/to/steer_s1/bin/python \
EVAL_PYTHON=/path/to/robodojo/bin/python \
bash benchmarks/robodojo/run_eval.sh

# Continue an interrupted run, skipping already completed tasks:
bash benchmarks/robodojo/run_eval.sh --resume
```

To inspect configuration without starting CUDA or Isaac:

```bash
bash benchmarks/robodojo/run_eval.sh --dry-run
```

For a subset, add `--only stack_bowls --gpu-ids 0`. The same output directory can
subsequently be expanded to all tasks with `--resume`. For all CLI flags, run
`python3 benchmarks/robodojo/run_eval.py --help`.
