#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────
# Steer-S1 Training — torchrun + Accelerate DeepSpeed
#
# DeepSpeed ZeRO stage is set in train.yaml (training.zero_stage: 2),
# or overridden from the CLI:
#   bash scripts/train.sh training.zero_stage=1
#
# ── Single-node (auto-detect GPUs) ──
# Training defaults to ALL visible GPUs (8-GPU launch on a standard node);
# narrow it only via an explicit NPROC_PER_NODE / CUDA_VISIBLE_DEVICES override.
#   bash scripts/train.sh
#   bash scripts/train.sh training.learning_rate=5e-5
#   NPROC_PER_NODE=4 bash scripts/train.sh
#
# ── Multi-node (env vars set by cloud scheduler) ──
#   NNODES=2 NODE_RANK=0 MASTER_ADDR=192.0.2.1 bash scripts/train.sh
#   NNODES=2 NODE_RANK=1 MASTER_ADDR=192.0.2.1 bash scripts/train.sh
# ───────────────────────���──────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")/.."

# ── Quiet logging defaults ──
# Force NCCL_DEBUG to WARN to suppress the per-channel/per-rank INFO spam
# (RingP2P, comm init, topology probes) that buries training progress. We
# unconditionally override here because cloud environments commonly export
# NCCL_DEBUG=INFO by default. Opt back in with OPENWAM_VERBOSE_NCCL=1.
if [[ "${OPENWAM_VERBOSE_NCCL:-0}" == "1" ]]; then
    export NCCL_DEBUG=INFO
else
    export NCCL_DEBUG=WARN
fi

# ── GPU / Node topology ──
# Priority: explicit override > cloud scheduler vars (HOST_GPU_NUM/HOST_NUM) > auto-detect.
NPROC_PER_NODE="${NPROC_PER_NODE:-${HOST_GPU_NUM:-$(nvidia-smi -L 2>/dev/null | wc -l)}}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
NNODES="${NNODES:-${HOST_NUM:-${WORLD_SIZE:-1}}}"
NODE_RANK="${NODE_RANK:-${RANK:-0}}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"

echo "╔══════════════════════════════════════════════════════╗"
echo "║  Steer-S1 Training                                  ║"
echo "║  Nodes: ${NNODES}  GPUs/node: ${NPROC_PER_NODE}  Rank: ${NODE_RANK}            ║"
echo "║  Master: ${MASTER_ADDR}:${MASTER_PORT}                   ║"
echo "╚══════════════════════════════════════════════════════╝"

if [[ -z "${PYTHON_BIN:-}" ]]; then
    if command -v python >/dev/null 2>&1; then
        PYTHON_BIN="$(command -v python)"
    else
        PYTHON_BIN="$(command -v python3)"
    fi
fi
echo "Python: ${PYTHON_BIN}"

# Validate the logger before starting distributed workers. Install dependencies
# once in the training image/environment; never run concurrent pip installs here.
if [[ "${SWANLAB_MODE:-online}" != "disabled" ]] && ! "${PYTHON_BIN}" -c 'import swanlab' >/dev/null 2>&1; then
    echo "SwanLab is unavailable. In this training environment run:" >&2
    echo "  ${PYTHON_BIN} -m pip install 'swanlab>=0.7.11,<1'" >&2
    exit 1
fi

exec "${PYTHON_BIN}" -m torch.distributed.run \
    --nnodes "${NNODES}" \
    --nproc_per_node "${NPROC_PER_NODE}" \
    --node_rank "${NODE_RANK}" \
    --master_addr "${MASTER_ADDR}" \
    --master_port "${MASTER_PORT}" \
    scripts/train.py \
    "$@"
