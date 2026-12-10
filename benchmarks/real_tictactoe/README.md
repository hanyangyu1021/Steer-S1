# Real-Robot Tic-Tac-Toe (XTrainer2)

Two-system (`S2+S1`) real-robot deployment for playing Tic-Tac-Toe on a bimanual **XTrainer2** rig.

## Architecture

```text
Robot ROS2 Client (OpenPI protocol)
        │  WebSocket (msgpack)
        ▼
benchmarks.real_tictactoe.openpi_bridge  (:5909)
   ├── System 2: VLM Planner (vlm.py + agent.py / game.py)
   │      Reads head + right-wrist RGB and gripper sensors, tracks the 3x3 board,
   │      selects the next subtask ("pick up the game piece" /
   │      "place the game piece on the board" / "hold still and observe"),
   │      and emits target bounding boxes + 2D right-arm trajectory.
   └── System 1: Steer-S1 Policy Server  (:5929, scripts/deploy.sh --return-chunk)
          Receives the 320x384 T-shape multiview image + visual guidance prompt
          and returns a 32-step absolute end-effector action chunk.
```

## Components

- `openpi_bridge.py`: OpenPI-compatible WebSocket front end that bridges the robot client, the VLM planner, and the Steer-S1 policy server.
- `agent.py`: End-to-end VLM controller (`--controller gpt`, default). Queries the VLM after every executed chunk using both head and right-wrist views, proprioceptive height/gripper readings, and recent decision history.
- `game.py`: Alternative proprioception-driven state machine (`--controller harness`).
- `recipe.py`: Prompt specification, strict JSON output schema, Tic-Tac-Toe strategy, and TCP-anchored trajectory/box snapping.
- `vlm.py`: Minimal OpenAI-compatible Chat Completions client (`VLM_BASE_URL` / `VLM_API_KEY` / `VLM_MODEL`, falling back to `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `GPT_MODEL`).
- `offline_eval.py` & `offline_replay.py`: Offline planner evaluation and full-episode replay on recorded demonstrations before deploying on hardware.

## Deployment Steps

### 1. Start the Steer-S1 Policy Server (System 1)

Launch the policy server with a Tic-Tac-Toe finetuned checkpoint (trained via `configs/finetune_xtrainer_tictactoe.yaml`):

```bash
CKPT=/path/to/finetune_xtrainer_tictactoe_checkpoint

CUDA_VISIBLE_DEVICES=0 bash scripts/deploy.sh "$CKPT" \
  --device cuda:0 --port 5929 \
  --inference-mode sync --denoise-mode sync \
  --inference-horizon 32 --return-chunk
```

### 2. Start the OpenPI Bridge & VLM Planner (System 2)

Export your OpenAI-compatible VLM credentials (`OPENAI_BASE_URL`, `OPENAI_API_KEY`, `GPT_MODEL` or pass `--env-file`):

```bash
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_API_KEY="..."

python -m benchmarks.real_tictactoe.openpi_bridge \
  --controller gpt \
  --ckpt-dir "$CKPT" \
  --model your-vlm-model-name \
  --reasoning-effort low \
  --wam-url ws://127.0.0.1:5929 \
  --port 5909
```

On startup, the bridge warms up the WAM server and prints the checkpoint and normalization statistics SHA-256 fingerprints (`OPENPI_CHECKPOINT_SHA256`, `OPENPI_STATISTICS_SHA256`) expected by the robot client.

### 3. Launch the Robot Client

Point your XTrainer2 OpenPI ROS2 client at `ws://<GPU_SERVER_HOST>:5909` with the printed fingerprints, `--steps-per-chunk 32`, and `--policy-hz 10`.

## Offline Evaluation

To benchmark the VLM planner on recorded Tic-Tac-Toe episodes without hardware:

```bash
VLM_BASE_URL="https://api.openai.com/v1" \
VLM_API_KEY="..." \
VLM_MODEL="your-vlm-model-name" \
python -m benchmarks.real_tictactoe.offline_eval \
  --dataset-dir /path/to/xtrainer_tictactoe/tic_tac_toe \
  --episodes 10 \
  --output outputs/real_tictactoe_planner/eval_run
```

## Logs

Per-connection logs are saved under `logs/real_tictactoe_bridge/<timestamp>/`:

- `planner_calls.jsonl`: Every VLM decision (board state, subtask, target cell, boxes, trajectory, reason, latency).
- `requests.jsonl`: Every robot client request (`status`: `planning`, `wam`, or `observe`).
- `planner_images/`: Head and right-wrist frames sent to the VLM.
