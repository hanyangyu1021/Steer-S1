#!/usr/bin/env bash
# Parallel RoboTwin eval: one Steer-S1 server + client per GPU, tasks sharded.
#
# Usage:
#   GPUS=0,1,2,3,4,5,6,7 TASK_CONFIG=demo_randomized TEST_NUM=50 \
#     bash benchmarks/robotwin/parallel_eval.sh start \
#     /path/to/ckpt_run_dir [run_name]
#
#   bash benchmarks/robotwin/parallel_eval.sh status <run_dir>
#   bash benchmarks/robotwin/parallel_eval.sh stop <run_dir>
#
# Env overrides:
#   GPUS              comma list (default: 0..NUM_GPUS-1 or CUDA_VISIBLE_DEVICES)
#   NUM_GPUS          used only when GPUS unset (default: 8)
#   PORT_BASE         default 8848; GPU i -> PORT_BASE+i
#   TASK_CONFIG       demo_clean | demo_randomized (default: demo_clean)
#   TEST_NUM          episodes per task (default: 50)
#   RUN_NAME          optional label; default includes mode + timestamp
#   RUN_DIR           optional log root; default <ckpt>/robotwin_eval_logs/<RUN_NAME>
#   WAM_PYTHON        Python binary in the steer-s1 env (default: $(command -v python3))
#   ROBOTWIN_PYTHON   Python binary in the RoboTwin env (default: $(command -v python3))
#   ROBOTWIN_PATH     default: ../RoboTwin
#   CKPT_NAME         safetensors filename inside ckpt dir (auto if unique)
#   MAX_STARTING      how many servers to warm concurrently (default: 2)
#   SERVER_READY_TIMEOUT  seconds to wait for each server (default: 1800)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WAM_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
WORKSPACE_ROOT="$(cd "${WAM_ROOT}/.." && pwd)"

CMD="${1:?usage: parallel_eval.sh start|status|stop <ckpt_or_run_dir> [run_name]}"
shift || true

WAM_PYTHON="${WAM_PYTHON:-$(command -v python3)}"
ROBOTWIN_PYTHON="${ROBOTWIN_PYTHON:-$(command -v python3)}"
ROBOTWIN_PATH="${ROBOTWIN_PATH:-${WORKSPACE_ROOT}/RoboTwin}"
PORT_BASE="${PORT_BASE:-8848}"
TASK_CONFIG="${TASK_CONFIG:-demo_clean}"
TEST_NUM="${TEST_NUM:-50}"
MAX_STARTING="${MAX_STARTING:-2}"
SERVER_READY_TIMEOUT="${SERVER_READY_TIMEOUT:-1800}"

ALL_TASKS=(
    adjust_bottle beat_block_hammer blocks_ranking_rgb blocks_ranking_size
    click_alarmclock click_bell dump_bin_bigbin grab_roller handover_block
    handover_mic hanging_mug lift_pot move_can_pot move_pillbottle_pad
    move_playingcard_away move_stapler_pad open_laptop open_microwave
    pick_diverse_bottles pick_dual_bottles place_a2b_left place_a2b_right
    place_bread_basket place_bread_skillet place_burger_fries place_can_basket
    place_cans_plasticbox place_container_plate place_dual_shoes place_empty_cup
    place_fan place_mouse_pad place_object_basket place_object_scale
    place_object_stand place_phone_stand place_shoe press_stapler
    put_bottles_dustbin put_object_cabinet rotate_qrcode scan_object
    shake_bottle_horizontally shake_bottle stack_blocks_three stack_blocks_two
    stack_bowls_three stack_bowls_two stamp_seal turn_switch
)

resolve_gpus() {
    local raw=""
    if [[ -n "${GPUS:-}" ]]; then
        raw="${GPUS}"
    elif [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
        raw="${CUDA_VISIBLE_DEVICES}"
    else
        local n="${NUM_GPUS:-8}" i
        raw="$(for ((i=0; i<n; i++)); do printf '%s%s' "$i" "$( ((i+1<n)) && echo ,)"; done)"
    fi
    IFS=',' read -ra GPUS_ARR <<< "${raw}"
    (( ${#GPUS_ARR[@]} > 0 )) || { echo "[ERROR] empty GPUS" >&2; exit 1; }
}

pick_ckpt_name() {
    local dir="$1"
    if [[ -n "${CKPT_NAME:-}" ]]; then
        [[ -f "${dir}/${CKPT_NAME}" ]] || { echo "[ERROR] missing ${dir}/${CKPT_NAME}" >&2; exit 1; }
        printf '%s\n' "${CKPT_NAME}"
        return
    fi
    local -a files=()
    mapfile -t files < <(find "${dir}" -maxdepth 1 -type f -name 'checkpoint_step_*.safetensors' | sort)
    (( ${#files[@]} == 1 )) || {
        echo "[ERROR] need exactly one checkpoint_step_*.safetensors in ${dir} (or set CKPT_NAME)" >&2
        printf '  %s\n' "${files[@]}" >&2
        exit 1
    }
    basename "${files[0]}"
}

wait_server() {
    local port="$1" log="$2" deadline=$((SECONDS + SERVER_READY_TIMEOUT))
    while (( SECONDS < deadline )); do
        if grep -Eiq 'serving|listening|websocket.*(ready|start)|Uvicorn running|Application startup complete' "${log}" 2>/dev/null; then
            return 0
        fi
        if ! kill -0 "$3" 2>/dev/null; then
            echo "[ERROR] server on port ${port} died; see ${log}" >&2
            return 1
        fi
        # Also probe TCP bind.
        if (echo >/dev/tcp/127.0.0.1/"${port}") >/dev/null 2>&1; then
            # Give the WS handler a moment after bind.
            sleep 2
            return 0
        fi
        sleep 2
    done
    echo "[ERROR] server port ${port} not ready within ${SERVER_READY_TIMEOUT}s; see ${log}" >&2
    return 1
}

kill_tree() {
    local pid=$1 sig=${2:-TERM} child
    [[ -z "${pid}" ]] && return
    while read -r child; do
        [[ -n "${child}" ]] && kill_tree "${child}" "${sig}"
    done < <(pgrep -P "${pid}" 2>/dev/null || true)
    kill -"${sig}" "${pid}" 2>/dev/null || true
}

stop_run() {
    local run_dir="$1"
    [[ -d "${run_dir}" ]] || { echo "[ERROR] run_dir not found: ${run_dir}" >&2; exit 1; }
    if [[ -f "${run_dir}/pids.env" ]]; then
        # shellcheck disable=SC1090
        source "${run_dir}/pids.env"
    fi
    local pid
    for pid in ${SERVER_PIDS:-} ${CLIENT_PIDS:-} ${CONTROLLER_PID:-}; do
        kill_tree "${pid}" TERM
    done
    sleep 2
    for pid in ${SERVER_PIDS:-} ${CLIENT_PIDS:-} ${CONTROLLER_PID:-}; do
        kill_tree "${pid}" KILL
    done
    echo "[INFO] stopped run ${run_dir}"
}

status_run() {
    local run_dir="$1"
    [[ -d "${run_dir}" ]] || { echo "[ERROR] run_dir not found: ${run_dir}" >&2; exit 1; }
    echo "[INFO] run_dir=${run_dir}"
    [[ -f "${run_dir}/run.env" ]] && cat "${run_dir}/run.env"
    echo "---- shard logs ----"
    local f
    for f in "${run_dir}"/shard_*/client.log; do
        [[ -f "${f}" ]] || continue
        printf '%s: ' "${f#"${run_dir}/"}"
        grep -E 'Success rate|Finished task=|ERROR|All tasks finished' "${f}" | tail -3 || true
    done
    echo "---- live pids ----"
    if [[ -f "${run_dir}/pids.env" ]]; then
        # shellcheck disable=SC1090
        source "${run_dir}/pids.env"
        local pid
        for pid in ${SERVER_PIDS:-} ${CLIENT_PIDS:-}; do
            if kill -0 "${pid}" 2>/dev/null; then
                echo "alive ${pid}"
            else
                echo "dead  ${pid}"
            fi
        done
    fi
}

start_run() {
    local ckpt_dir="${1:?ckpt_dir required}"
    ckpt_dir="$(cd "${ckpt_dir}" && pwd)"
    local run_name="${2:-}"
    local ckpt_name
    ckpt_name="$(pick_ckpt_name "${ckpt_dir}")"
    resolve_gpus

    local ts host
    ts="$(date +%Y%m%d_%H%M%S)"
    host="$(hostname -s 2>/dev/null || hostname)"
    if [[ -z "${run_name}" ]]; then
        run_name="${RUN_NAME:-no_visual_${TASK_CONFIG}_n${TEST_NUM}_${ts}_${host}}"
    fi
    local run_dir="${RUN_DIR:-${ckpt_dir}/robotwin_eval_logs/${run_name}}"
    mkdir -p "${run_dir}/servers" "${run_dir}/shards"

    [[ -x "${WAM_PYTHON}" ]] || { echo "[ERROR] WAM_PYTHON not executable: ${WAM_PYTHON}" >&2; exit 1; }
    [[ -x "${ROBOTWIN_PYTHON}" ]] || { echo "[ERROR] ROBOTWIN_PYTHON not executable: ${ROBOTWIN_PYTHON}" >&2; exit 1; }
    [[ -d "${ROBOTWIN_PATH}" ]] || { echo "[ERROR] ROBOTWIN_PATH missing: ${ROBOTWIN_PATH}" >&2; exit 1; }
    [[ "${TASK_CONFIG}" == "demo_clean" || "${TASK_CONFIG}" == "demo_randomized" ]] || {
        echo "[ERROR] bad TASK_CONFIG=${TASK_CONFIG}" >&2; exit 1; }

    # Port availability check.
    local i gpu port
    for i in "${!GPUS_ARR[@]}"; do
        port=$((PORT_BASE + i))
        if (echo >/dev/tcp/127.0.0.1/"${port}") >/dev/null 2>&1; then
            echo "[ERROR] port ${port} already in use" >&2
            exit 1
        fi
    done

    # Shard tasks round-robin across GPUs.
    local -a shard_tasks=()
    for i in "${!GPUS_ARR[@]}"; do shard_tasks[i]=""; done
    for i in "${!ALL_TASKS[@]}"; do
        local s=$((i % ${#GPUS_ARR[@]}))
        shard_tasks[s]+="${ALL_TASKS[i]}"$'\n'
    done

    {
        printf 'timestamp=%q\n' "${ts}"
        printf 'run_name=%q\n' "${run_name}"
        printf 'host=%q\n' "${host}"
        printf 'ckpt_dir=%q\n' "${ckpt_dir}"
        printf 'ckpt_name=%q\n' "${ckpt_name}"
        printf 'task_config=%q\n' "${TASK_CONFIG}"
        printf 'test_num=%q\n' "${TEST_NUM}"
        local gpus_joined
        gpus_joined="$(IFS=','; echo "${GPUS_ARR[*]}")"
        printf 'gpus=%q\n' "${gpus_joined}"
        printf 'port_base=%q\n' "${PORT_BASE}"
        printf 'wam_python=%q\n' "${WAM_PYTHON}"
        printf 'robotwin_python=%q\n' "${ROBOTWIN_PYTHON}"
        printf 'robotwin_path=%q\n' "${ROBOTWIN_PATH}"
        printf 'wam_root=%q\n' "${WAM_ROOT}"
    } > "${run_dir}/run.env"

    echo "[INFO] run_dir=${run_dir}"
    echo "[INFO] ckpt=${ckpt_dir}/${ckpt_name}"
    echo "[INFO] mode=${TASK_CONFIG} test_num=${TEST_NUM} gpus=${GPUS_ARR[*]} ports=${PORT_BASE}..$((PORT_BASE + ${#GPUS_ARR[@]} - 1))"

    local -a server_pids=() client_pids=()
    local starting=0

    cleanup() {
        trap - INT TERM
        echo "[INFO] shutting down fleet..."
        local pid
        for pid in "${client_pids[@]:-}" "${server_pids[@]:-}"; do
            kill_tree "${pid}" TERM
        done
        sleep 2
        for pid in "${client_pids[@]:-}" "${server_pids[@]:-}"; do
            kill_tree "${pid}" KILL
        done
    }
    trap cleanup INT TERM

    # Launch servers with a small concurrency cap so model load doesn't OOM the host.
    for i in "${!GPUS_ARR[@]}"; do
        gpu="${GPUS_ARR[i]}"
        port=$((PORT_BASE + i))
        local slog="${run_dir}/servers/gpu${gpu}_port${port}.log"
        echo "[INFO] starting server gpu=${gpu} port=${port}"
        (
            cd "${WAM_ROOT}"
            export PYTHONUNBUFFERED=1
            exec "${WAM_PYTHON}" -u scripts/deploy.py \
                --ckpt-dir "${ckpt_dir}" \
                --ckpt-name "${ckpt_name}" \
                --device "cuda:${gpu}" \
                --port "${port}"
        ) >"${slog}" 2>&1 &
        server_pids+=($!)
        starting=$((starting + 1))
        if (( starting >= MAX_STARTING )); then
            # Wait for the oldest not-yet-ready among the last MAX_STARTING.
            wait_server "${port}" "${slog}" "${server_pids[-1]}"
            starting=$((starting - 1))
        fi
    done
    # Drain remaining readiness.
    for i in "${!GPUS_ARR[@]}"; do
        gpu="${GPUS_ARR[i]}"
        port=$((PORT_BASE + i))
        wait_server "${port}" "${run_dir}/servers/gpu${gpu}_port${port}.log" "${server_pids[i]}"
    done
    echo "[INFO] all ${#GPUS_ARR[@]} servers ready"

    export ROBOTWIN_PATH ROBOTWIN_PYTHON
    export ROBOTWIN_TEST_NUM="${TEST_NUM}"
    export ROBOTWIN_SKIP_VERSION_CHECK="${ROBOTWIN_SKIP_VERSION_CHECK:-1}"
    # Match editable curobo layout: source tree under RoboTwin/envs/curobo.
    export PYTHONPATH="${ROBOTWIN_PATH}/envs/curobo/src:${ROBOTWIN_PATH}:${PYTHONPATH:-}"

    for i in "${!GPUS_ARR[@]}"; do
        gpu="${GPUS_ARR[i]}"
        port=$((PORT_BASE + i))
        local shard_dir="${run_dir}/shards/gpu${gpu}"
        mkdir -p "${shard_dir}"
        local task_file="${shard_dir}/tasks.txt"
        printf '%s' "${shard_tasks[i]}" > "${task_file}"
        echo "[INFO] client gpu=${gpu} port=${port} tasks=$(wc -l < "${task_file}")"
        (
            cd "${WAM_ROOT}"
            exec bash "${SCRIPT_DIR}/multi_eval.sh" \
                -m "${TASK_CONFIG}" \
                -n "${run_name}_gpu${gpu}" \
                -d "${ckpt_dir}" \
                -g "${gpu}" \
                --host 127.0.0.1 \
                --port "${port}" \
                "${task_file}"
        ) >"${shard_dir}/client.log" 2>&1 &
        client_pids+=($!)
        # Stagger SAPIEN/Vulkan init.
        sleep 3
    done

    {
        printf 'CONTROLLER_PID=%q\n' "$$"
        printf 'SERVER_PIDS=%q\n' "${server_pids[*]}"
        printf 'CLIENT_PIDS=%q\n' "${client_pids[*]}"
    } > "${run_dir}/pids.env"

    echo "[INFO] fleet launched. status: bash ${SCRIPT_DIR}/parallel_eval.sh status ${run_dir}"
    local fail=0 pid
    for pid in "${client_pids[@]}"; do
        if ! wait "${pid}"; then
            fail=1
        fi
    done
    cleanup
    if (( fail )); then
        echo "[ERROR] one or more shards failed; see ${run_dir}/shards/*/client.log" >&2
        exit 1
    fi
    echo "[INFO] all shards finished. logs: ${run_dir}"
}

case "${CMD}" in
    start)
        start_run "$@"
        ;;
    status)
        status_run "${1:?run_dir required}"
        ;;
    stop)
        stop_run "${1:?run_dir required}"
        ;;
    *)
        echo "usage: parallel_eval.sh start|status|stop ..." >&2
        exit 1
        ;;
esac
