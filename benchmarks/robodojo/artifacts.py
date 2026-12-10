"""Verify complete visual rollouts and archive their original artifacts."""
from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path
from benchmarks.robodojo.output_layout import RunLayout


def audit_task(gpt_root: Path, video_dir: Path, episodes: int = 3, planner: bool = True) -> dict:
    """``planner=False`` (text-only tasks) checks only the native result and videos."""
    issues, files, active = [], [], 0

    def require(path):
        if not path.is_file() or path.stat().st_size == 0:
            issues.append(f"Missing or empty: {path}")
            return False
        files.append(str(path))
        return True

    summaries = sorted(gpt_root.glob("attempt_*/episode_*/episode_summary.json")) if planner else []
    for summary in summaries:
        data = json.loads(summary.read_text())
        count = data.get("accepted_guidance", 0)
        if not count:
            continue  # XPolicyLab can reset twice before the first observation.
        active += 1
        require(summary)
        ep = summary.parent
        entries = {p.name: p for p in ep.iterdir()}
        for index in range(count):
            prefix = f"decision_{index:04d}_"
            records = [p for n, p in entries.items() if n.startswith(prefix) and n.endswith(".json")]
            if len(records) != 1:
                issues.append(f"{ep}: expected one decision record for {index}")
                continue
            record = records[0]
            if not require(record):
                continue
            guidance = json.loads(record.read_text())
            require(ep / f"{prefix}overlay.jpg")
            require(ep / f"chunk_{index:04d}_wam.json")
            if guidance["mode"] == "guide":
                require(ep / f"{prefix}wam_input.png")
            observations = list(ep.glob(f"*_workspace/observations/decision_{index:04d}/cam_head.jpg"))
            if len(observations) != 1:
                issues.append(f"{ep}: missing original observation for {index}")
            else:
                require(observations[0])
    if planner and active != episodes:
        issues.append(f"Expected {episodes} active planner episodes, found {active}")
    result_file = video_dir / "_result.json"
    if require(result_file):
        result = json.loads(result_file.read_text())
        details = result.get("details", {})
        if result.get("eval_time") != episodes or len(details) != episodes:
            issues.append(f"Native result has {len(details)} episodes, expected {episodes}")
        for episode, detail in details.items():
            outcome = "success" if detail["success"] else "fail"
            for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
                require(video_dir / f"episode_{int(episode):07d}_{camera}_{outcome}.mp4")
    return {"complete": not issues, "issues": issues, "planner_episodes": active,
            "files": sorted(set(files))}


def archive_task(run_dir: Path, task: str, video_dir: Path, archive_dir: Path, audit: dict) -> Path:
    """Write a separate tar plus SHA-256 manifest only after a complete audit."""
    if not audit["complete"]:
        raise ValueError("Cannot archive an incomplete rollout as complete")
    archive_dir.mkdir(parents=True, exist_ok=True)
    target = archive_dir / f"{task}.tar"
    if target.exists():
        raise FileExistsError(f"Archive already exists: {target}")
    checksums = {}
    for filename in audit["files"]:
        path = Path(filename)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        checksums[filename] = digest.hexdigest()
    layout = RunLayout.from_run_dir(run_dir)
    manifest = layout.audit_file(task)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({**audit, "sha256": checksums}, indent=2) + "\n")
    temp = target.with_suffix(".tar.tmp")
    with tarfile.open(temp, "w") as tar:
        gpt_dir = (run_dir / "gpt" / task).resolve()
        tar.add(gpt_dir, arcname=f"gpt/{task}")
        if not video_dir.resolve().is_relative_to(gpt_dir):
            tar.add(video_dir, arcname=f"videos/{task}")
        tar.add(manifest, arcname="artifacts.json")
        if (run_dir / "source_snapshot").is_dir():
            tar.add(run_dir / "source_snapshot", arcname="source_snapshot")
        log = layout.logs / f"{task}.log"
        if log.is_file():
            tar.add(log, arcname=f"logs/{task}.log")
        for name in ("plan.json", "planner_config.json"):
            if (run_dir / name).is_file():
                tar.add(run_dir / name, arcname=name)
    temp.replace(target)
    return target
