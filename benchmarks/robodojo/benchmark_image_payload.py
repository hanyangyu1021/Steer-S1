"""Compare old/new CPU image paths on saved observations, without running a model.

Run with ``python -m benchmarks.robodojo.benchmark_image_payload --episode-dir ...
--ckpt-dir ... --output /tmp/image_payload.json``. Timings exclude simulation,
GPT and WAM inference; they must not be reported as end-to-end speedups.
"""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
from PIL import Image

from benchmarks.robodojo.gpt.visual_wam.online import RoboDojoGPTVisualWAMPolicy
from steer_s1.deploy.obs_preprocess import ObsPreprocessor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-dir", type=Path, required=True)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.max_frames, args.repeats) < 1:
        parser.error("max-frames and repeats must be positive")
    cfg = OmegaConf.load(args.ckpt_dir / "config.yaml")
    preprocessor = ObsPreprocessor.from_cfg(cfg)
    policies = []
    for native in (False, True):
        policy = RoboDojoGPTVisualWAMPolicy.__new__(RoboDojoGPTVisualWAMPolicy)
        policy.wam = SimpleNamespace(supports_pil_images=native)
        policies.append(policy)
    snapshots = []
    for path in sorted(args.episode_dir.glob("decision_*_*.json")):
        record = json.loads(path.read_text())
        if record.get("mode") != "guide":
            continue
        images = {
            name: np.array(Image.open(record["images"][cam]["workspace_path"]).convert("RGB"))
            for cam, name in (("cam_head", "head_camera"), ("cam_left_wrist", "left_wrist_camera"),
                              ("cam_right_wrist", "right_wrist_camera"))
        }
        encoded = dict(images=images, instruction="pick up the digit 7",
                       state=np.zeros(20, np.float32), observation_step=len(snapshots) * 32)
        guidance = {"camera": "head_camera", "coordinate_frame": record.get("coordinate_frame", "head_camera"),
                    "target_bboxes": record["target_bboxes"], "coarse_trajectories": record["coarse_trajectories"]}
        if not guidance["target_bboxes"]:
            guidance["prompt_mode"] = "traj_only"
        snapshots.append((encoded, guidance))
        if len(snapshots) >= args.max_frames:
            break
    if not snapshots:
        raise ValueError("No saved guided observations found")

    def process(policy, encoded, guidance=None):
        payload = policy._wam_payload(encoded)
        if guidance is not None:
            payload["visual_prompt"] = guidance
        return preprocessor.preprocess(payload)

    # Assert equality after the actual checkpoint preprocessing, both raw history
    # observations and guided current observations. No performance assertion.
    for encoded, guidance in snapshots:
        for overlay in (None, guidance):
            a, b = [process(p, encoded, overlay) for p in policies]
            for key in ("image", "history_image", "state"):
                np.testing.assert_array_equal(np.asarray(a[key]), np.asarray(b[key]))
            assert a["prompt"] == b["prompt"] and a["observation_step"] == b["observation_step"]
    timings = [[], []]
    for repeat in range(args.repeats):
        for encoded, _ in snapshots:
            # Alternate order to reduce warm-cache / load bias.
            for index in ((0, 1) if repeat % 2 == 0 else (1, 0)):
                start = time.perf_counter()
                process(policies[index], encoded)
                timings[index].append((time.perf_counter() - start) * 1000)
    medians = [float(np.median(values)) for values in timings]
    result = {
        "scope": "CPU payload construction + actual checkpoint observation preprocessing only",
        "episode_dir": str(args.episode_dir), "checkpoint_dir": str(args.ckpt_dir),
        "snapshots": len(snapshots), "samples_per_mode": len(timings[0]),
        "model_and_history_pixels_equal": True, "guided_pixels_equal": True,
        "legacy_median_ms": medians[0], "native_median_ms": medians[1],
        "legacy_p95_ms": float(np.percentile(timings[0], 95)),
        "native_p95_ms": float(np.percentile(timings[1], 95)),
        "estimated_seconds_saved_per_32_observations": (medians[0] - medians[1]) * 32 / 1000,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
