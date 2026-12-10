# Codex-only GPT Direct for RoboTwin

This policy follows the GPT-as-Policy Direct architecture: one persistent
Codex app-server thread directly controls a RoboTwin episode from RGB and
world-frame robot geometry. It defaults to `gpt-4o` (configurable via `GPT_MODEL`) with `medium` reasoning and the
Responses API. It never loads Steer-S1, pi0, or another robot policy.

The checked-in source is split into:

- `codex_backend/`: isolated Codex home, Responses provider, JSON-RPC transport;
- `skills/robotwin-gpt-only/`: policy instructions and EEF/observation context;
- `controller.py`: image/state packaging, action validation, logs and retries;
- `deploy_policy.yml`: RoboTwin and Codex-only runtime limits.

## API contract

Once per episode, developer instructions receive:

- the task instruction;
- a task recipe that automatically includes the active task's
  static `check_success()` source (no live object coordinates);
- the episode's table-surface world `z`, included once in that recipe;

Each decision sends only:

- `head_camera` RGB, plus left/right wrist RGB only when
  `gpt_include_wrist_cameras` is enabled;
- measured left/right absolute EEF poses and gripper values;
- measured left/right gripper-center TCP poses (12 cm forward of each EEF);
- host execution feedback from the previous accepted decision when available;
- remaining budgets, a fresh request ID, and a stage-memory update flag.

The model still returns a strict world-frame absolute EEF target for each arm;
TCP is observation-only geometry for judging the true finger center. It may
instead return a structured `give_up` with its reason. The adapter rejects stale IDs,
malformed/non-finite values,
non-unit quaternions, translations over 10 cm, and rotations over 0.5 rad before
anything reaches the simulator. Accepted targets are then executed with a
closed-loop micro-stepper that advances at most 2 cm / 0.1 rad from the latest
measured EEF before the next cuRobo plan, matching the GPT-as-Policy executor
style. If either arm's micro-step is unreachable, the complete dual-arm command
is rejected without moving either arm or gripper. RoboTwin and SAPIEN
quaternions use `wxyz`; grippers use
`0=closed, 1=open`.
The installed skill also supplies Aloha-AgileX top-down grasp quaternions and a
staged grasp contract: pre-grasp, visual jaw alignment, millimetre descent,
close, then a test lift before committing to the full motion.

Codex retains its native same-episode conversation. The current thread keeps at
most 8 live image groups. Every 16th normal action response also replaces a
bounded factual stage summary, without an extra LLM call. On refresh, the host
replays that summary, at most 12 recent compact actions, and up to 8 selected
recent images. The visual replay favors complete recent camera groups and then
older head/arm views rather than restoring the full image history. Each episode receives a writable
`codex_workspace` containing the installed skill, `NOTES.md`, `scratch/`,
`TASK_RECIPE.md`, and
the exact JPEG images sent to the model. Credentials are never written there.
To stay below the gateway's 50-image request limit, the native thread is
refreshed after every 8 live image groups while text history and workspace notes
remain available. The default episode budget is 200 accepted GPT decisions.
An independent hard budget permits at most 60 LLM calls per episode; transport
and validation retries consume that budget, and the environment-step limit
still applies independently.

Transient Codex/network failures and HTTP 429/500/502/503/504 responses start a
fresh thread from recorded context and retry after 5, 15, and 30 seconds.
Textual `rate limit exceeded` / `rateLimitExceeded` errors are normalized to
HTTP 429 and use a longer 30, 60, and 120 second backoff.
Configuration/authentication errors fail immediately. Failed attempts count as
API calls and have unknown token usage.

Each run continuously updates:

- `run_summary.json`: Codex/Responses parameters plus total calls, decisions,
  invalid responses, executed actions, and token usage across all episodes;
- `episode_NNNN/episode_summary.json`: task/instruction, MP4 path, outcome,
  per-episode call counts, and `prompt_tokens`, `completion_tokens`,
  `total_tokens`;
- `episode_NNNN/decision_*.json`: response ID, actual API model, latency,
  usage, validated targets, and image hashes/shapes for each decision.
- `episode_NNNN/codex_workspace/`: skill, notes, sent images and worker identity.
- `codex_home/`: generated provider config and Codex runtime state, without keys.

RoboTwin writes the MP4 itself under its normal timestamped `eval_result`
directory. The exact path is copied into the episode summary.

## Requirements

Codex only supports the Responses wire protocol. A successful
`/chat/completions` test does not prove that the gateway exposes `/responses`.
The generated provider uses an environment-backed `api-key` header because this
Azure-compatible gateway does not use bearer authentication.

Install the pinned standalone Codex binary (no Node.js required):

```bash
bash benchmarks/robotwin/gpt/direct/install_codex.sh
```

Configure credentials and the external RoboTwin checkout:

```bash
export OPENAI_API_KEY="..."
export OPENAI_BASE_URL="https://api.openai.com/v1"
export GPT_MODEL="gpt-4o"
export GPT_REASONING_EFFORT="medium"
export CODEX_BIN="$PWD/.tools/codex/codex"
export ROBOTWIN_PATH=/path/to/RoboTwin
export ROBOTWIN_PYTHON=/path/to/robotwin/bin/python

# args: task_name task_config gpu_id episode_count seed
bash benchmarks/robotwin/gpt/direct_eval.sh adjust_bottle demo_clean 0 1 0
```

`GPT_MODEL` and `GPT_REASONING_EFFORT` may be omitted because the policy config
sets the required values; conflicting overrides are rejected. Start with one clean
episode and verify `/responses`, saved decisions, Codex workspace and video
before launching a sweep.
