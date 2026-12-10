#!/usr/bin/env bash
# Start the RoboDojo GPT -> visual guidance -> WAM proxy.
# This process speaks the XPolicyLab WebSocket protocol so Isaac can connect
# with the existing OpenWAM deploy.py loop. The WAM server is separate.
#
# Usage:
#   OPENAI_API_KEY=... OPENAI_BASE_URL=... \
#   ROBODOJO_PATH=/path/to/RoboDojo \
#   bash benchmarks/robodojo/gpt/visual_wam_eval.sh [PORT] [WAM_PORT] [HOST]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
WORKSPACE_ROOT="$(dirname "${REPO_ROOT}")"
ROBODOJO_PATH="${ROBODOJO_PATH:?Set ROBODOJO_PATH to your RoboDojo checkout}"
CODEX_BIN="${CODEX_BIN:-codex}"
PORT="${1:-${ROBODOJO_POLICY_PORT:-19000}}"
WAM_PORT="${2:-${WAM_PORT:-8848}}"
HOST="${3:-${ROBODOJO_POLICY_HOST:-0.0.0.0}}"
CONFIG="${POLICY_CONFIG_PATH:-${SCRIPT_DIR}/visual_wam/deploy_policy.yml}"
PYTHON="${STEER_S1_PYTHON:-${STEERABLEWAM_PYTHON:-${PYTHON:-python}}}"

[[ -f "${CONFIG}" ]] || {
  echo "[ERROR] policy config not found: ${CONFIG}" >&2
  exit 1
}
[[ -d "${ROBODOJO_PATH}/XPolicyLab/client_server" ]] || {
  echo "[ERROR] XPolicyLab not found under ROBODOJO_PATH=${ROBODOJO_PATH}" >&2
  exit 1
}
if [[ "${GPT_BACKEND:-auto}" == "codex" ]] && ! command -v "${CODEX_BIN}" >/dev/null 2>&1; then
  echo "[ERROR] Codex executable not found: ${CODEX_BIN}" >&2
  exit 1
fi
if [[ "${GPT_BACKEND:-auto}" != "codex" || -z "${GPT_CODEX_AUTH_HOME:-}" ]]; then
  : "${OPENAI_API_KEY:?Export OPENAI_API_KEY before launching}"
  : "${OPENAI_BASE_URL:?Export OPENAI_BASE_URL before launching}"
fi

export ROBODOJO_PATH
export CODEX_BIN
export PYTHONPATH="${REPO_ROOT}:${ROBODOJO_PATH}/XPolicyLab:${PYTHONPATH:-}"

echo "proxy  : ws://${HOST}:${PORT}  (XPolicyLab protocol)"
echo "wam    : ws://${WAM_HOST:-127.0.0.1}:${WAM_PORT}  (must use --inference-mode sync)"
echo "python : ${PYTHON}"
echo "gpt    : ${GPT_BACKEND:-auto}"
echo
echo "Isaac client (single-env):"
echo "  cd ${ROBODOJO_PATH}"
echo "  python -u src/eval_client/main.py --task_name sweep_blocks --env_cfg_type arx_x5 \\"
echo "    --num_envs 1 --policy_name OpenWAM --host 127.0.0.1 --port ${PORT} --protocol ws \\"
echo "    --policy_server_url ws://127.0.0.1:${PORT}"

PYTHONUNBUFFERED=1 "${PYTHON}" -m benchmarks.robodojo.gpt.visual_wam.server \
  --config "${CONFIG}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --wam-host "${WAM_HOST:-127.0.0.1}" \
  --wam-port "${WAM_PORT}" \
  --robodojo-path "${ROBODOJO_PATH}"
