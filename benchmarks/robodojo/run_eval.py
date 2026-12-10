"""Run official RoboDojo tasks, three episodes per task by default."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from benchmarks.robodojo.output_layout import OUTPUT_LAYOUT_VERSION, RunLayout
from benchmarks.robodojo.client_shutdown import ClientShutdownMonitor, EXIT_FILE_ENV
from benchmarks.robodojo.text_only import EXTRA_ENV, uses_visual_guidance
STOP = threading.Event()



def read_task_result(manifest, run_id):
    """RoboDojo deletes its resume manifest after finishing; retain final scores."""
    result_file = manifest.parent / run_id / "_result.json"
    if manifest.exists():
        data = json.loads(manifest.read_text())
    elif result_file.exists():
        result = json.loads(result_file.read_text())
        details = result.get("details", {})
        successes = sum(bool(item["success"]) for item in details.values())
        data = {"success_nums": successes, "fail_nums": int(result["eval_time"]) - successes,
                "total_score": sum(float(item["score"]) for item in details.values()),
                "details": details, "save_dir": str(result_file.parent)}
    else:
        return {}
    data["result_file"] = str(result_file)
    return data


def history_render_env(ckpt_dir):
    """Skip camera renders the history window will never read.

    ``ROBODOJO_RENDER_INTERMEDIATE=0`` keeps the replan frame and the frames at
    ``replan - k * stride``. Set it back to ``1`` to render every control step.
    """
    enabled, frames, stride = True, 8, 25
    config = Path(ckpt_dir) / "config.yaml"
    if config.exists():
        in_history = False
        for line in config.read_text().splitlines():
            if line.startswith("  history:"):
                in_history = True
                continue
            if not in_history:
                continue
            if line and not line.startswith("    "):
                break
            key, _, value = line.strip().partition(":")
            value = value.strip()
            if key == "enabled":
                enabled = value.lower() == "true"
            elif key == "frames" and value.isdigit():
                frames = int(value)
            elif key == "stride" and value.isdigit():
                stride = int(value)
    if not enabled:
        frames = 1
    return {
        "ROBODOJO_RENDER_INTERMEDIATE": "1",
        "ROBODOJO_HISTORY_STRIDE": str(stride),
        "ROBODOJO_HISTORY_FRAMES": str(frames),
    }


def stop_process(proc, *, grace_s=15):
    if proc is None or proc.poll() is not None:
        return
    # Codex starts its own session; include descendants before their parent exits.
    descendants = []

    def collect(pid):
        try:
            children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
        except FileNotFoundError:
            return
        for child in children:
            collect(int(child))
            descendants.append(int(child))

    collect(proc.pid)
    # Give the client a chance to close its video pipes before touching children.
    try:
        proc.terminate()
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        pass
    except ProcessLookupError:
        pass
    for pid in descendants:
        try:
            # Encoders get EOF when the producer exits. They must finish their
            # buffered frames and MP4 fragments rather than receive SIGTERM.
            if Path(f"/proc/{pid}/comm").read_text().strip() == "ffmpeg":
                continue
            os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, FileNotFoundError):
            pass
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def wait_for_client(client_proc, server_proc, shutdown, *, task,
                    task_timeout_s, shutdown_timeout_s, poll_s=1):
    deadline = time.monotonic() + task_timeout_s
    while client_proc.poll() is None and not STOP.wait(poll_s):
        if server_proc.poll() is not None:
            raise RuntimeError(f"Policy server exited during {task}")
        now = time.monotonic()
        if shutdown.expired(client_proc.pid, now, shutdown_timeout_s):
            print(f"[{task}] client shutdown timed out after exit request "
                  f"{shutdown.request}; stopping native client", flush=True)
            stop_process(client_proc)
            return "client_shutdown_timeout"
        if task_timeout_s > 0 and now >= deadline:
            print(f"[{task}] task timeout; stopping native client", flush=True)
            stop_process(client_proc)
            return "task_timeout"
    # Retain the requested exit code even when the child exited between polls.
    shutdown.expired(client_proc.pid, time.monotonic(), shutdown_timeout_s)
    return None


def _resolve_latest_ckpt_name(ckpt_dir: Path) -> str | None:
    """Return the highest-step ``checkpoint_step_<N>.safetensors`` filename in *ckpt_dir*."""
    step_re = re.compile(r"^checkpoint_step_(\d+)\.safetensors$")
    candidates = []
    for p in ckpt_dir.glob("checkpoint_step_*.safetensors"):
        m = step_re.match(p.name)
        if m is not None and p.is_file():
            candidates.append((int(m.group(1)), p.name))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--ckpt-name", default=None,
                        help="Specific .safetensors filename inside --ckpt-dir (default: latest)")
    parser.add_argument("--robodojo-root", type=Path, required=True)
    parser.add_argument("--policy-python", required=True)
    parser.add_argument("--eval-python", required=True)
    parser.add_argument("--gpu-ids", default="0")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--gpt-visual", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--denoise-steps", type=int, default=10)
    parser.add_argument("--port-base", type=int, default=19400)
    parser.add_argument("--output-dir", type=Path,
                        help="Override the default RoboDojo/eval_result/RoboDojo/_runs/<run-name> directory")
    parser.add_argument("--run-name", default=os.environ.get("ROBODOJO_RUN_NAME", ""))
    parser.add_argument("--only", help="Comma-separated task subset")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify-artifacts", action="store_true")
    parser.add_argument("--archive-dir", type=Path)
    parser.add_argument("--task-timeout-s", type=float, default=0,
                        help="Stop a hung native task attempt after this duration; 0 disables")
    parser.add_argument("--client-shutdown-timeout-s", type=float, default=60,
                        help="Seconds allowed for cleanup after a client requests exit (default: 60)")
    args = parser.parse_args()
    args.ckpt_dir = args.ckpt_dir.resolve()
    args.robodojo_root = args.robodojo_root.resolve()
    if args.ckpt_name is None:
        args.ckpt_name = _resolve_latest_ckpt_name(args.ckpt_dir)
        if args.ckpt_name is None:
            parser.error(f"No checkpoint_step_*.safetensors found in {args.ckpt_dir}")
    if not args.run_name:
        step_tag = args.ckpt_name.removesuffix(".safetensors").removeprefix("checkpoint_")
        args.run_name = f"robodojo_{step_tag}_{args.episodes}ep"
    if args.output_dir is None:
        output_override = os.environ.get("ROBODOJO_OUTPUT_DIR")
        if output_override:
            args.output_dir = Path(output_override)
        else:
            if not args.run_name or Path(args.run_name).name != args.run_name or args.run_name in {".", ".."}:
                parser.error("run-name must be a single directory name")
            output_root = os.environ.get("ROBODOJO_OUTPUT_ROOT")
            root = Path(output_root) if output_root else args.robodojo_root / "eval_result/RoboDojo/_runs"
            args.output_dir = root / args.run_name
    args.output_dir = args.output_dir.resolve()
    if args.archive_dir:
        args.archive_dir = args.archive_dir.resolve()
    if args.archive_dir and not args.verify_artifacts:
        parser.error("--archive-dir requires --verify-artifacts")
    if args.episodes < 1:
        parser.error("episodes must be positive")
    if not 0 < args.client_shutdown_timeout_s < float("inf"):
        parser.error("client-shutdown-timeout-s must be finite and positive")
    for name in ["config.yaml", "normalization_stats.npy", args.ckpt_name]:
        if not (args.ckpt_dir / name).is_file():
            parser.error(f"Missing checkpoint artifact: {args.ckpt_dir / name}")
    tasks = subprocess.check_output(
        ["python3", str(args.robodojo_root / "scripts/internal/task_inventory.py"), "--only-runnable"],
        text=True,
    ).splitlines()
    if args.only:
        selected = args.only.split(",")
        if set(selected) - set(tasks):
            parser.error(f"Unknown tasks: {set(selected) - set(tasks)}")
        tasks = [task for task in tasks if task in selected]
    text_only = set()
    if args.gpt_visual:
        disabled = set(json.loads(subprocess.check_output(
            [args.policy_python, "-m", "benchmarks.robodojo.text_only", str(args.ckpt_dir)], cwd=REPO, text=True,
        )))
        text_only = {task for task in tasks if not uses_visual_guidance(task, disabled)}
    gpus = args.gpu_ids.split(",")
    if len(set(gpus)) != len(gpus) or any(not gpu.isdigit() for gpu in gpus):
        parser.error("gpu-ids must contain unique numeric GPU indices")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plan_path = args.output_dir / "plan.json"
    summary_path = args.output_dir / "summary.json"
    previous = json.loads(plan_path.read_text()) if plan_path.exists() else None
    if args.gpt_visual and args.resume and previous and "text_only_tasks" in previous:
        shared_tasks = set(tasks) & set(previous["tasks"])
        previous_text_only = shared_tasks & set(previous["text_only_tasks"])
        if EXTRA_ENV not in os.environ:
            # Continue old runs with their recorded routing when the default changes.
            text_only = (text_only - shared_tasks) | previous_text_only
        elif (text_only & shared_tasks) != previous_text_only:
            parser.error(f"Cannot resume with a changed {EXTRA_ENV}")
    plan = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    plan["tasks"] = tasks
    plan["text_only_tasks"] = sorted(text_only & set(tasks))
    plan["total_episodes"] = len(tasks) * args.episodes
    plan["planner_model"] = os.environ.get("GPT_MODEL")
    plan["planner_backend"] = os.environ.get("GPT_BACKEND")
    plan["planner_reasoning_effort"] = os.environ.get("GPT_REASONING_EFFORT")
    from benchmarks.robodojo.paper_case import current_case
    paper_case = current_case()
    if paper_case is not None:
        if tasks != [paper_case['runtime_task']] or args.episodes != 1 or args.seed != paper_case['eval_seed']:
            parser.error('Paper case requires exactly its runtime task, one episode, and matching eval seed')
        if not args.gpt_visual or text_only:
            parser.error('Paper guided case must enable visual guidance for its task')
        plan['paper_case'] = paper_case
    plan["output_layout_version"] = (
        previous.get("output_layout_version", 1) if args.resume and previous else OUTPUT_LAYOUT_VERSION
    )
    if args.resume and previous:
        for key in ["ckpt_dir", "ckpt_name", "episodes", "seed", "denoise_steps", "gpt_visual"]:
            if previous.get(key, False) != plan[key]:
                parser.error(f"Cannot resume with a changed {key}")
    elif summary_path.exists():
        parser.error("Output already contains results; use --resume or a new output-dir")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    layout = RunLayout(args.output_dir, plan["output_layout_version"])
    layout.create()
    print(f"{len(tasks)} tasks x {args.episodes} episodes = {plan['total_episodes']}; GPUs {gpus}", flush=True)
    if args.dry_run:
        return
    results = json.loads(summary_path.read_text()) if args.resume and summary_path.exists() else {}
    lock = threading.Lock()
    run_id = args.output_dir.name
    tag = f"ckpt={args.ckpt_name.removesuffix('.safetensors')},{run_id}"

    def native_dir(task):
        return args.robodojo_root / "eval_result/RoboDojo" / task / "OpenWAM/arx_x5" / f"{args.seed}_{tag}"

    # Native episode manifests are authoritative even if a client or launcher
    # exited before recording task completion. Resume partial tasks first.
    for task in tasks:
        manifest = native_dir(task) / f"_resume_{run_id}.json"
        data = read_task_result(manifest, run_id)
        if data:
            completed = data.get("success_nums", 0) + data.get("fail_nums", 0)
            results[task] = {"status": "COMPLETE" if completed == args.episodes else "PARTIAL",
                             "completed": completed, "success_nums": data.get("success_nums", 0),
                             "total_score": data.get("total_score"), "manifest": str(manifest),
                             "result_file": data.get("result_file"),
                             "log": str(layout.logs / f"{task}.log"),
                             "video_dir": str((args.robodojo_root / data["save_dir"]).resolve())}
        elif results.get(task, {}).get("status") == "RUNNING":
            results[task]["status"] = "PENDING"
    # Start guided work first and let the first remaining guided worker open the gate.
    schedule = sorted(tasks, key=lambda task: (
        task in text_only,
        0 if args.gpt_visual and task == "stack_bowls" else 1,
        {"PARTIAL": 0, "ERROR": 1}.get(results.get(task, {}).get("status"), 2)))
    guidance_worker = next(
        (index % len(gpus) for index, task in enumerate(schedule)
         if args.gpt_visual and task not in text_only and results.get(task, {}).get("status") != "COMPLETE"),
        None,
    )
    summary_path.write_text(json.dumps(results, indent=2) + "\n")

    def record(task, result):
        if args.verify_artifacts and result["status"] == "COMPLETE":
            from benchmarks.robodojo.artifacts import audit_task, archive_task

            video_dir = Path(result["video_dir"])
            audit = audit_task(args.output_dir / "gpt" / task, video_dir, args.episodes,
                               planner=task not in text_only)
            audit_path = layout.audit_file(task)
            audit_path.write_text(json.dumps(audit, indent=2) + "\n")
            result["artifact_audit"] = str(audit_path)
            if not audit["complete"]:
                result["status"] = "ARTIFACTS_INCOMPLETE"
            elif args.archive_dir:
                try:
                    result["archive"] = str(archive_task(args.output_dir, task, video_dir, args.archive_dir, audit))
                except Exception as exc:
                    result["status"] = "ARCHIVE_ERROR"
                    result["archive_error"] = str(exc)
        with lock:
            results[task] = result
            temp = summary_path.with_suffix(".tmp")
            temp.write_text(json.dumps(results, indent=2) + "\n")
            temp.replace(summary_path)
            print(f"[{task}] {result['status']} {result.get('success_nums', 0)}/{result.get('completed', 0)} successes", flush=True)

    def worker(index, gpu):
        assigned = [task for task in schedule[index::len(gpus)] if results.get(task, {}).get("status") != "COMPLETE"]
        if not assigned:
            return
        if guidance_worker is not None and index != guidance_worker and any(task not in text_only for task in assigned):
            print(f"[GPU {gpu}] waiting for first validated GPT/WAM guidance", flush=True)
            while not layout.guidance_ready.exists():
                if STOP.wait(1):
                    return
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=gpu, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false",
                   EVAL_NUM=str(args.episodes), ROBODOJO_RUN_ID=run_id, OMNI_KIT_ACCEPT_EULA="YES",
                   ROBODOJO_PATH=str(args.robodojo_root), ROBODOJO_GPT_VISUAL=str(int(args.gpt_visual)))
        if args.gpt_visual:
            env[EXTRA_ENV] = ",".join(sorted(text_only))
        for key, value in history_render_env(args.ckpt_dir).items():
            env.setdefault(key, value)
        env["PYTHONPATH"] = os.pathsep.join([str(REPO), str(args.robodojo_root),
                                          str(args.robodojo_root / "XPolicyLab"), env.get("PYTHONPATH", "")])
        port = args.port_base + index
        ready = layout.runtime / f"server_gpu{gpu}.ready"
        task_state = layout.runtime / f"server_gpu{gpu}_task.json"
        ready.unlink(missing_ok=True)
        server_proc = client_proc = None
        try:
            with (layout.logs / f"server_gpu{gpu}.log").open("a") as server_log:
                command = [args.policy_python, "-u", "-m", "benchmarks.robodojo.server",
                           "--ckpt-dir", str(args.ckpt_dir), "--ckpt-name", args.ckpt_name,
                           "--robodojo-root", str(args.robodojo_root), "--port", str(port),
                           "--denoise-steps", str(args.denoise_steps), "--ready-file", str(ready)]
                if args.gpt_visual:
                    command += ["--gpt-visual", "--task-state-file", str(task_state),
                                "--gpt-log-root", str(args.output_dir / "gpt")]
                server_proc = subprocess.Popen(command, cwd=REPO, env=env, stdout=server_log,
                                               stderr=subprocess.STDOUT, start_new_session=True)
                deadline = time.monotonic() + 1200
                while not ready.exists():
                    if STOP.is_set():
                        return
                    if server_proc.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError(f"GPU {gpu}: server failed to start; see {server_log.name}")
                    STOP.wait(1)
                for task in assigned:
                    if STOP.is_set():
                        break
                    task_state.write_text(json.dumps({"task_name": task}) + "\n")
                    layout.link_native_videos(native_dir(task) / run_id, task, args.gpt_visual)
                    logfile = layout.logs / f"{task}.log"
                    record(task, {"status": "RUNNING", "gpu": gpu, "log": str(logfile)})
                    entry = ["-m", "benchmarks.robodojo.eval_client"]
                    command = [args.eval_python, "-u", *entry, "--task_name", task,
                               "--env_cfg_type", "arx_x5", "--num_envs", "1", "--device_id", "0",
                               "--policy_name", "OpenWAM", "--port", str(port), "--host", "127.0.0.1",
                               "--protocol", "ws", "--policy_server_url", f"ws://127.0.0.1:{port}",
                               "--additional_info", tag, "--seed", str(args.seed), "--headless", "--enable_cameras",
                               "--kit_args", "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"]
                    with logfile.open("a") as log:
                        for attempt in range(3):
                            exit_file = layout.runtime / f"client_gpu{gpu}_exit.json"
                            exit_file.unlink(missing_ok=True)
                            shutdown = ClientShutdownMonitor(exit_file)
                            client_env = dict(env, **{EXIT_FILE_ENV: str(exit_file)})
                            client_proc = subprocess.Popen(command, cwd=args.robodojo_root, env=client_env,
                                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                            termination_reason = wait_for_client(
                                client_proc, server_proc, shutdown, task=task,
                                task_timeout_s=args.task_timeout_s,
                                shutdown_timeout_s=args.client_shutdown_timeout_s)
                            if STOP.is_set():
                                return
                            requested_code = (shutdown.request or {}).get("code")
                            if requested_code == 2:
                                break
                            if termination_reason == "client_shutdown_timeout":
                                continue
                            if client_proc.returncode not in [99, 134, 139, -6, -11]:
                                break
                    manifest = native_dir(task) / f"_resume_{run_id}.json"
                    data = read_task_result(manifest, run_id)
                    completed = data.get("success_nums", 0) + data.get("fail_nums", 0)
                    record(task, {"status": "COMPLETE" if completed == args.episodes and client_proc.returncode == 0 else "ERROR",
                                  "completed": completed, "success_nums": data.get("success_nums", 0),
                                  "total_score": data.get("total_score"), "returncode": client_proc.returncode,
                                  "client_exit_request": shutdown.request,
                                  "termination_reason": termination_reason,
                                  "gpu": gpu, "log": str(logfile), "manifest": str(manifest),
                                  "result_file": data.get("result_file"),
                                  "video_dir": str((args.robodojo_root / data["save_dir"]).resolve()) if data else None})
                    if args.gpt_visual and (client_proc.returncode == 2 or requested_code == 2):
                        print(f"[{task}] fatal policy RPC/configuration error; stopping run", flush=True)
                        STOP.set()
                        return
        finally:
            stop_process(client_proc)
            stop_process(server_proc)
            ready.unlink(missing_ok=True)

    signal.signal(signal.SIGTERM, lambda *_: STOP.set())
    signal.signal(signal.SIGINT, lambda *_: STOP.set())
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [pool.submit(worker, i, gpu) for i, gpu in enumerate(gpus)]
        try:
            for future in concurrent.futures.as_completed(futures):
                future.result()
        except BaseException:
            STOP.set()
            raise
    if STOP.is_set() or any(results.get(t, {}).get("status") != "COMPLETE" for t in tasks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
