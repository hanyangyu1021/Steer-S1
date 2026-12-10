# GPT policies: direct control, visual planning, and steerable WAM

The package is split by responsibility:

- package root: RoboTwin-local API backends, task recipes, and image encoding;
- `direct/`: GPT-only end-effector control;
- `visual/`: bbox/trajectory planning;
- `visual_wam/`: online visual guidance through steerable WAM.

## Online rollout

`benchmarks.robotwin.gpt.visual_wam` queries GPT on the actual current head-camera RGB, sends
its normalized bbox and left/right trajectories to steerable WAM, executes up
to `chunk_size` actions, and replans from the new environment observation.
It does not read demonstration HDF5 or execute GT actions.

The default `gpt_backend: auto` uses standard Chat Completions (`/chat/completions`)
so any OpenAI-compatible VLM API works out of the box without requiring the `codex`
CLI; if `GPT_CODEX_AUTH_HOME` is configured, `auto` selects Codex session management.
Set `GPT_MODEL` to select the model. Explicit `GPT_BACKEND`
(`chat`, `responses`, or `codex`) takes precedence over the policy setting;
unset it or use `GPT_BACKEND=auto` to enable automatic selection. API
credentials honor `GPT_API_AUTH_HEADER=authorization` (default) or `api-key`.
Backend selection occurs when the policy is constructed, so changing it requires
a new evaluation process.

The visual-WAM planner uses the front/head view only. Chat/Gemini and Responses
requests include the previous two accepted front-view observations plus the
current one, alongside the last eight guidance records. Episode reset clears
image history. Codex refreshes after two new observations and replays up to
two selected images. These defaults are controlled by
`gpt_visual_replay_images` and `gpt_live_image_window`.

`chunk_size` controls only how many WAM actions run before the next observation.
GPT receives no execution-horizon limit: it chooses the useful extent of the
subtask trajectory from the current image and instruction. The executor may
stop partway along that trajectory and query GPT again from the actual new state.

For cue ablations, pass `--wam_prompt_mode bbox_only` or `--wam_prompt_mode traj_only`
to `visual_wam_eval.sh`. GPT still plans normally; the harness strips trajectories
or boxes before sending guidance to WAM. The server draws only the retained cues;
chunk boundaries, text, proprioception, and wrist views are unchanged.
`decision_NNNN_wam_guidance.json` records the guidance actually sent and
`decision_NNNN_wam_input.png` shows the exact policy image. The GPT decision
JSON and `overlay.jpg` retain the planner's full proposal for inspection.
The default `bbox_traj` mode retains both cues.

Start the Steer-S1 policy server in the `steer-s1` environment with a compatible
visual-prompt-trained RoboTwin checkpoint (absolute EEF20 or joint14 actions,
matching proprio and normalization). For example, from the `Steer-S1` root:

```bash
python scripts/deploy.py \
  --ckpt-dir /path/to/checkpoint-directory \
  --inference-mode sync --port 8848
```

From the `Steer-S1` root, in another terminal:

```bash
ROBOTWIN_PATH=/path/to/RoboTwin \
ROBOTWIN_PYTHON=/path/to/robotwin/bin/python \
bash benchmarks/robotwin/gpt/visual_wam_eval.sh \
  adjust_bottle demo_clean 0 1 0
# Optional overrides after the five positional arguments:
ROBOTWIN_PATH=/path/to/RoboTwin \
ROBOTWIN_PYTHON=/path/to/robotwin/bin/python \
bash benchmarks/robotwin/gpt/visual_wam_eval.sh adjust_bottle demo_clean 0 1 0 \
  --chunk_size 8 --wam_port 8849 --gpt_max_llm_calls 100
```

The five arguments are task, task config, simulator GPU, episode count, and
evaluation seed. RoboTwin's default evaluation start seed is `100000*(1+seed)`;
use `--start_seed N` to choose an exact initial scene seed. `WAM_ROOT`,
`ROBOTWIN_PYTHON`, `CODEX_BIN`, `WAM_HOST`, `WAM_PORT`, and
`GPT_WAM_CHUNK_SIZE` can also be set in the environment. GPT credentials use
the same environment variables as the direct runner.

The server must be dedicated to this rollout and use synchronous execution.
Each new guidance request clears the previous action tail. A server-reported
chunk boundary can end execution earlier than `chunk_size`; the client never
silently generates another chunk using stale guidance. The next GPT call sees
the actual new RGB and execution feedback. If GPT reports `complete` before
native success, no actions run for that decision: feedback asks GPT to reassess
the image and guide a further adjustment toward the task goal. The rollout
continues within the existing step and GPT-call budgets. `give_up` does not end
the rollout: the WAM buffer is reset and one chunk runs without a visual prompt
from the current view, then GPT is asked again with feedback (counted in
`give_up_overrides`). Only RoboTwin's native success signal counts as success.

The server maps head-camera coordinates through its resize/crop, renders with
the shared training bbox/trajectory functions and checkpoint colors/line widths,
and keeps wrist views unannotated. Multi-view uses the existing L-shape layout
(head in the top two thirds); single-view uses the existing center crop.
Checkpoints trained on another embodiment or coordinate/action representation
require their own adapter and are not interchangeable just because their output
has 20 dimensions.

Logs are under the evaluation result's `gpt_visual_wam_logs/episode_NNNN/`:

- GPT decision JSON, sent images, and inspection overlays;
- `decision_NNNN_wam_input.png`: exact final image supplied to WAM;
- `chunk_NNNN_wam.json`: commanded actions, executed count, native success and
  planner rejection; no future GT data;
- `episode_summary.json`: terminal status and GPT call accounting.

## Credentials

Credentials and Codex configuration are shared with `benchmarks.robotwin.gpt.direct`:

```bash
export OPENAI_API_KEY="..."
export OPENAI_BASE_URL="https://api.openai.com/v1"
export CODEX_BIN="$PWD/.tools/codex/codex"
```
