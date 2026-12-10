#!/usr/bin/env bash
set -euo pipefail

if (( $# < 3 )); then
  echo "Usage: bash visual_wam_eval.sh TASK CONFIG GPU [EPISODES] [SEED] [extra overrides]" >&2
  exit 2
fi

GPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROBOTWIN_BENCHMARK_DIR="$(dirname "${GPT_DIR}")"
STEER_S1_ROOT="$(cd "${GPT_DIR}/../../.." && pwd)"
ROBOTWIN_PATH="${ROBOTWIN_PATH:?Set ROBOTWIN_PATH to the RoboTwin checkout}"
ROBOTWIN_PYTHON="${ROBOTWIN_PYTHON:?Set ROBOTWIN_PYTHON to the RoboTwin environment Python}"

TASK_NAME="$1"
TASK_CONFIG="$2"
GPU_ID="$3"
TEST_NUM="${4:-1}"
SEED="${5:-0}"
if (( $# > 5 )); then shift 5; else set --; fi

: "${OPENAI_API_KEY:?Export OPENAI_API_KEY before launching}"
: "${OPENAI_BASE_URL:?Export OPENAI_BASE_URL before launching}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export ROBOTWIN_ROOT="${ROBOTWIN_PATH}"
export ROBOTWIN_TEST_NUM="${TEST_NUM}"
export PYTHONPATH="${STEER_S1_ROOT}:${ROBOTWIN_PATH}:${ROBOTWIN_PATH}/policy:${PYTHONPATH:-}"

cd "${ROBOTWIN_PATH}"
"${ROBOTWIN_PYTHON}" -u "${ROBOTWIN_BENCHMARK_DIR}/eval_policy_wrapper.py" \
  --config "${GPT_DIR}/visual_wam/deploy_policy.yml" \
  --overrides \
  --task_name "${TASK_NAME}" \
  --task_config "${TASK_CONFIG}" \
  --ckpt_setting "gpt_visual_wam" \
  --seed "${SEED}" \
  --policy_name benchmarks.robotwin.gpt.visual_wam \
  --action_type ee \
  --wam_host "${WAM_HOST:-127.0.0.1}" \
  --wam_port "${WAM_PORT:-8848}" \
  "$@"
