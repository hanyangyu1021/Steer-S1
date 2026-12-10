# RoboDojo GPT-WAM

GPT sees the current `cam_head` RGB, returns dual-arm bbox / image-plane
trajectories, and a synchronous steerable WAM server executes them. The proxy
speaks the XPolicyLab WebSocket protocol, so the Isaac client can keep using
`XPolicyLab.policy.OpenWAM.deploy` as the eval loop.

This first version is **single-env only**.

## Online proxy

Three processes:

1. WAM server, once the dojo visual-prompt checkpoint is ready:

```bash
python scripts/deploy.py \
  --ckpt-dir /path/to/robodojo_visual_prompt_checkpoint \
  --inference-mode sync --port 8848
```

2. GPT-WAM proxy (this package):

```bash
ROBODOJO_PATH=/path/to/RoboDojo \
OPENAI_API_KEY=... OPENAI_BASE_URL=... \
bash benchmarks/robodojo/gpt/visual_wam_eval.sh 19000 8848
```

3. Isaac client. `robodojo.sh client` reads OpenWAM's `eval_batch: true` and
   the sim yaml `num_envs: 10`; this harness rejects that. Launch single-env
   directly:

```bash
cd /path/to/RoboDojo
PYTHONPATH="$PWD:$PWD/XPolicyLab:$PYTHONPATH" \
python -u src/eval_client/main.py \
  --task_name sweep_blocks \
  --env_cfg_type arx_x5 \
  --num_envs 1 \
  --policy_name OpenWAM \
  --host 127.0.0.1 \
  --port 19000 \
  --protocol ws \
  --policy_server_url ws://127.0.0.1:19000
```

The proxy:

- receives XPolicyLab `update_obs` / `get_action` chunks
- converts link6 world poses to canonical EEF20
- queries GPT, then drains one WAM sync chunk
- converts EEF20 back to `{left,right}_ee_pose` / `{left,right}_ee_joint_state`

`complete` cannot see Isaac's native success flag. It returns a one-step hold so
the episode can continue or time out. `give_up` resets the WAM chunk and runs
one unguided WAM chunk before replanning; the `max_give_ups`-th (default 3)
`give_up` in an episode ends it. GPT decisions, overlays,
`decision_NNNN_wam_input.png`, and episode summaries are written under
`gpt_log_dir`.

The T-shape planner uses one coordinate frame throughout: `coordinate_frame:
"vlm_tshape"`, normalized over the entire 640x768 head-plus-wrists image.
Decision JSON, replayed guidance, debug overlays and WAM requests retain the
same coordinates. WAM paints directly on its composed image at model resolution,
using the training renderer; head-panel targets occupy y in `[0, 2/3]`.
The debug overlay includes both wrists and a separate text header. The saved
`decision_NNNN_wam_input.png` remains the actual model input. Restart existing
WAM servers after updating: the client checks full-T-shape support at reset.
Legacy head-camera guidance remains supported for separate-image clients.

The first version does not include GPT-direct control or batched `num_envs>1`.


### Compact execution receipts

The online GPT-WAM policy supplies only the latest `previous_execution` in each
planning request. After commands are returned, subsequent observations supply
actual TCP translation and gripper opening fractions. `returned_steps` counts commands, while
`observations_after_return` counts observations; neither proves execution of every
command, contact, or task success. An unavailable `native_success` is `null`.

Per-arm summaries contain maximum and net displacement, final height change,
maximum descent from the starting height, and maximum rise after a preceding low
point (centimeters). Their size does not grow with chunk length; subtask text is
limited to 64 characters. There is no per-step GPT call and no full trajectory in
the prompt. `observed_gripper_motion` adds each arm's initial/final opening,
observed range, the first four `opening`/`closing` events, and the total event
count. Values use 0 = closed and 1 = open. Changes and reversals require 0.1 of
the full range to filter small fluctuations; closing onto an object need not
reach zero. These are observed aperture changes, not action commands or proof
of grasp/release success. Only sampled changes can be reported. There is no
tokenizer-enforced limit; identifiers, text and advisory feedback affect size.

Full TCP poses, observed gripper values, and at most two head views (largest displacement and deepest drop,
deduplicated) are stored with the chunk log. Streaming selection keeps at most
two candidate images in memory instead of retaining every intermediate image. File-capable Codex agents receive a
short `execution/NNNN.json` manifest reference, not image attachments. API-only
agents get the text summary without inaccessible file references. A repeated
subtask with the same arm intents and less than 1 cm maximum translation in the
intended moving arms adds an advisory to reconsider; it never skips execution or
asserts failure. Gripper motion and rotation alone are not captured by this
translation-based heuristic.

Detailed receipts are excluded from the planner's replayed guidance history.
Codex's existing thread refresh bounds old live messages (default: eight image
turns); within a live thread, earlier receipts remain until that refresh. This
change does not erase individual turns or restart Codex on every decision.
Reset/close finalizes partial observations and reset clears cross-episode state.
The simulator rendering cadence, WAM observation history and inference payloads
are unchanged. Task-level improvement still requires controlled evaluation.
