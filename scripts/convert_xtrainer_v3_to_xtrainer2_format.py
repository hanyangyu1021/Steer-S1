#!/usr/bin/env python3
"""Re-express converted XTrainer v3 episodes in the xtrainer2_benchmark conventions.

Input is the 30 Hz episode layout from ``convert_xtrainer_v3_to_episode_folders.py``
(plus ``annotate_xtrainer_v3_bbox_red.py`` boxes). Both datasets come from the same rig,
so after this conversion ``configs/dataloader/xtrainer2.yaml`` calibration, TCP offsets
and camera rotations apply unchanged and the two roots can be mixed:

  fps        30 -> 10 (every 3rd frame); subtasks and boxes are resampled the same way
  images     1280x800 -> centre crop 1280x720 -> 848x480, like the benchmark head K;
             cam_right_wrist is rotated 180 deg to match the benchmark's raw mount
  state_eep  ``observations/state_flange``: flange (LINK_L6 / LINK_R6) in each arm's
             base (LINK_L0 / LINK_R0), exported from the recordings' /tf joint chain.
             This is the benchmark convention: on joint-matched frames it agrees with
             benchmark poses to the matching noise (2.8 deg / 1.6 cm median).
  camera     head extrinsics re-expressed in each arm base via meta.json
             ``rig_calibration`` (/tf_static, written by add_xtrainer_v3_calibration.py)
  gripper    width in metres -> width / 0.09 clipped to [0, 1] (approximation; the
             benchmark stores the vendor's normalized value)

Conventions and the full raw -> training pipeline: docs/CUSTOM_DATA.md.

Usage:

    python scripts/convert_xtrainer_v3_to_xtrainer2_format.py \\
        --input-dir /path/to/xtrainer_v3_raw \\
        --output-dir /path/to/xtrainer_tictactoe \\
        --workers 16
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
SOURCE_FPS = 30
FPS = 10
STRIDE = SOURCE_FPS // FPS
SOURCE_SIZE = (1280, 800)
CROP_TOP = 40  # 1280x800 -> 1280x720, centred
CROP_HEIGHT = 720
OUTPUT_SIZE = (848, 480)
SCALE = OUTPUT_SIZE[0] / SOURCE_SIZE[0]
ROTATE_180 = {"cam_right_wrist"}
MAX_GRIPPER_WIDTH_M = 0.09
GRIPPER_DIMS_EEP = (7, 15)
GRIPPER_DIMS_QPOS = (6, 13)
ARMS = ("left", "right")


def resolve_ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def count_frames(path: Path) -> int:
    import av

    with av.open(str(path)) as container:
        return sum(1 for _ in container.decode(video=0))


def resample_video(ffmpeg: str, source: Path, output: Path, rotate: bool) -> None:
    filters = [
        f"select=not(mod(n\\,{STRIDE}))",
        "setpts=N/({}*TB)".format(FPS),
        f"crop={SOURCE_SIZE[0]}:{CROP_HEIGHT}:0:{CROP_TOP}",
        f"scale={OUTPUT_SIZE[0]}:{OUTPUT_SIZE[1]}:flags=area",
    ]
    if rotate:
        filters += ["hflip", "vflip"]
    command = [ffmpeg, "-y", "-loglevel", "error", "-i", str(source), "-vf", ",".join(filters),
               "-an", "-fps_mode", "cfr", "-c:v", "libx264", "-pix_fmt", "yuv420p",
               "-r", str(FPS), "-movflags", "+faststart", str(output)]
    completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {source}: {completed.stderr.decode(errors='replace')}")


def convert_state_eep(state_flange: np.ndarray) -> np.ndarray:
    """``[flange xyz, quat_xyzw, width] x2`` -> benchmark state_eep (normalized gripper)."""

    output = state_flange.astype(np.float32)
    for dim in GRIPPER_DIMS_EEP:
        output[:, dim] = np.clip(output[:, dim] / MAX_GRIPPER_WIDTH_M, 0.0, 1.0)
    return output


def resample_subtasks(subtasks: list[dict], num_frames: int) -> list[dict]:
    resampled = []
    for segment in subtasks:
        start = math.ceil(int(segment["start_frame"]) / STRIDE)
        end = min(int(segment["end_frame"]) // STRIDE, num_frames - 1)
        if start <= end:
            resampled.append({**segment, "start_frame": start, "end_frame": end})
    return resampled


def resample_boxes(payload: np.lib.npyio.NpzFile, indices: np.ndarray) -> dict[str, np.ndarray]:
    boxes = np.asarray(payload["boxes"], dtype=np.float32)[indices].copy()
    valid = np.asarray(payload["valid"], dtype=bool)[indices].copy()
    height = SOURCE_SIZE[1]
    boxes[..., 1::2] = (boxes[..., 1::2] * height - CROP_TOP) / CROP_HEIGHT
    boxes = np.clip(boxes, 0.0, 1.0)
    valid &= (boxes[..., 2] > boxes[..., 0]) & (boxes[..., 3] > boxes[..., 1])
    boxes[~valid] = 0.0
    result = {key: payload[key] for key in payload.files}
    result.update(boxes=boxes, valid=valid, stage=np.asarray(payload["stage"])[indices])
    return result


def head_calibration(source: dict, rig: dict) -> dict:
    fx, fy, cx, cy = (source["intrinsics"][index] for index in (0, 4, 2, 5))
    fx, fy, cx, cy = fx * SCALE, fy * SCALE, cx * SCALE, (cy - CROP_TOP) * SCALE
    camera_to_base_link = np.asarray(source["camera_to_base"], dtype=np.float64)
    camera_to_left_base, camera_to_right_base = (
        np.linalg.inv(np.asarray(rig[arm]["base_link_to_arm_base"], dtype=np.float64)) @ camera_to_base_link
        for arm in ARMS)
    return {
        "width": OUTPUT_SIZE[0],
        "height": OUTPUT_SIZE[1],
        "intrinsics": [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0],
        "fx_fy_cx_cy": [fx, fy, cx, cy],
        "distortion": source["distortion"],
        "distortion_model": source.get("distortion_model"),
        "camera_to_left_base": camera_to_left_base.tolist(),
        "camera_to_right_base": camera_to_right_base.tolist(),
        "source": f"{SOURCE_SIZE[0]}x{SOURCE_SIZE[1]} K, crop top {CROP_TOP} to "
                  f"{SOURCE_SIZE[0]}x{CROP_HEIGHT}, scaled {SCALE:.4f}",
    }


def convert_episode(source: Path, target: Path, scratch_dir: str | None) -> dict:
    ffmpeg = resolve_ffmpeg()
    meta = json.loads((source / "meta.json").read_text(encoding="utf-8"))
    calibration = meta["camera_calibration"]["cam_high"]
    if "rig_calibration" not in meta:
        raise KeyError(f"{source}/meta.json has no rig_calibration; run add_xtrainer_v3_calibration.py")
    rig = meta["rig_calibration"]
    with h5py.File(source / "episode.hdf5", "r") as handle:
        if "observations/state_flange" not in handle:
            raise KeyError(f"{source}/episode.hdf5 has no observations/state_flange; rerun "
                           "convert_xtrainer_v3_to_episode_folders.py on a current mcap2hdf5 output")
        state_flange = handle["observations/state_flange"][:]
        state_qpos = handle["observations/state_qpos"][:]
    indices = np.arange(0, len(state_flange), STRIDE)
    num_frames = len(indices)

    with tempfile.TemporaryDirectory(prefix="v3_to_xtrainer2_", dir=scratch_dir) as directory:
        tmp = Path(directory) / target.name
        tmp.mkdir()
        for camera in CAMERAS:
            resample_video(ffmpeg, source / f"{camera}.mp4", tmp / f"{camera}.mp4",
                           rotate=camera in ROTATE_180)
            decoded = count_frames(tmp / f"{camera}.mp4")
            if decoded != num_frames:
                raise ValueError(f"{source}: {camera}.mp4 decodes {decoded} frames, "
                                 f"expected {num_frames}")

        eep = convert_state_eep(state_flange[indices])
        qpos = state_qpos[indices].astype(np.float32)
        for dim in GRIPPER_DIMS_QPOS:
            qpos[:, dim] = np.clip(qpos[:, dim] / MAX_GRIPPER_WIDTH_M, 0.0, 1.0)
        with h5py.File(tmp / "episode.hdf5", "w") as handle:
            handle.create_dataset("observations/state_eep", data=eep, compression="gzip")
            handle.create_dataset("observations/state_qpos", data=qpos, compression="gzip")
            handle.create_dataset("actions_eep", data=eep, compression="gzip")

        box_path = source / "bbox_cam_high.npz"
        if box_path.is_file():
            with np.load(box_path) as payload:
                np.savez(tmp / "bbox_cam_high.npz", **resample_boxes(payload, indices))
        shutil.copy2(source / "instructions.json", tmp / "instructions.json")

        meta.update(
            source_dataset="xtrainer_v3_gripper (xtrainer2 conventions)",
            source_episode=str(source),
            num_frames=num_frames,
            fps=FPS,
            source_fps=SOURCE_FPS,
            frame_stride=STRIDE,
            subtasks=resample_subtasks(meta.get("subtasks") or [], num_frames),
            camera_calibration={"cam_high": head_calibration(calibration, rig)},
            state_eep_source=(
                "observations/state_flange (LINK_x6 in LINK_x0 from the /tf joint chain), "
                f"gripper width / {MAX_GRIPPER_WIDTH_M}"
            ),
            actions_eep_source="copy of state_eep (joint action is 14-D)",
            camera_rotation_applied={camera: 180 if camera in ROTATE_180 else 0
                                     for camera in CAMERAS},
        )
        (tmp / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
        partial = target.with_name(target.name + ".partial")
        if partial.exists():
            shutil.rmtree(partial)
        shutil.move(str(tmp), str(partial))
        if target.exists():
            shutil.rmtree(target)
        partial.rename(target)
    return {"source": str(source), "target": str(target), "num_frames": num_frames}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", default=["tic_tac_toe"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--scratch-dir", default="/tmp")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    jobs = []
    for task in args.tasks:
        for source in sorted((args.input_dir / task).glob("episode_*/episode.hdf5")):
            target = args.output_dir / task / source.parent.name
            if args.skip_existing and (target / "meta.json").is_file():
                continue
            jobs.append((source.parent, target))
    if args.max_episodes is not None:
        jobs = jobs[: args.max_episodes]
    for _, target in jobs:
        target.parent.mkdir(parents=True, exist_ok=True)
    print(f"converting {len(jobs)} episodes with {args.workers} workers", flush=True)

    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(convert_episode, source, target, args.scratch_dir): source
                   for source, target in jobs}
        for done, future in enumerate(as_completed(futures), 1):
            source = futures[future]
            try:
                result = future.result()
                print(f"OK {source.name} frames={result['num_frames']}", flush=True)
            except Exception as error:  # noqa: BLE001
                failures.append((str(source), repr(error)))
                print(f"FAIL {source}: {error!r}", flush=True)
            if done % 10 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} done, {len(failures)} failed", flush=True)
    for source, error in failures:
        print(f"FAILED {source}: {error}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
