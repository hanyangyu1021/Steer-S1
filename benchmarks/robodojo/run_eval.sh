#!/usr/bin/env bash
# Multi-GPU RoboDojo evaluation launcher (supports both standalone S1 and --gpt-visual S2+S1).
#
# Required env vars:
#   ROBODOJO_PATH   Path to RoboDojo checkout
#   CKPT_DIR        Path to Steer-S1 RoboDojo checkpoint directory
# Optional env vars:
#   CKPT_NAME       Specific .safetensors filename inside CKPT_DIR (default: latest)
#   POLICY_PYTHON   Python executable for the Steer-S1 policy server (default: python)
#   EVAL_PYTHON     Python executable for the RoboDojo Isaac client (default: python)
#   GPU_IDS         Comma-separated GPU indices (default: 0)
#   EPISODES        Episodes per task (default: 3)
#   SEED            Evaluation seed (default: 0)
#   ROBODOJO_RUNTIME_DEPS  Optional extra PYTHONPATH dir for client/server deps
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DOJO="${ROBODOJO_PATH:?Set ROBODOJO_PATH to your RoboDojo checkout}"
CKPT_DIR="${CKPT_DIR:?Set CKPT_DIR to your RoboDojo checkpoint directory}"
POLICY_PYTHON="${POLICY_PYTHON:-python}"
EVAL_PYTHON="${EVAL_PYTHON:-python}"
GPU_IDS="${GPU_IDS:-0}"
EPISODES="${EPISODES:-3}"
SEED="${SEED:-0}"

export VK_DRIVER_FILES="${VK_DRIVER_FILES:-/etc/vulkan/icd.d/nvidia_icd.json}"
export VK_ICD_FILENAMES="$VK_DRIVER_FILES"
export OMNI_KIT_ACCEPT_EULA=YES
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS=1
export no_proxy="localhost,127.0.0.1,${no_proxy:-}"
export NO_PROXY="$no_proxy"

if [[ -n "${ROBODOJO_RUNTIME_DEPS:-}" ]]; then
  export PYTHONPATH="${ROBODOJO_RUNTIME_DEPS}:${PYTHONPATH:-}"
fi

extra_args=()
if [[ -n "${CKPT_NAME:-}" ]]; then
  extra_args+=(--ckpt-name "${CKPT_NAME}")
fi

cd "$ROOT"
exec python3 benchmarks/robodojo/run_eval.py \
  --ckpt-dir "$CKPT_DIR" \
  "${extra_args[@]}" \
  --robodojo-root "$DOJO" \
  --policy-python "$POLICY_PYTHON" \
  --eval-python "$EVAL_PYTHON" \
  --gpu-ids "$GPU_IDS" \
  --episodes "$EPISODES" \
  --seed "$SEED" \
  "$@"
