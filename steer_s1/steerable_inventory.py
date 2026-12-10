"""Discover published steering episodes without importing training libraries."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from steer_s1.steerable_language import grasp_language, pick_place_language


def discover_steerable_episodes(dataset_dir, categories=("parallel", "pick_place"), runs=None,
                              description_root=None):
    """Read only published accepted groups; ignore worker/staging copies.

    Paths are reconstructed relative to each run, so moving the dataset does
    not require rewriting absolute paths stored by the original collector.
    """
    root = Path(dataset_dir)
    if description_root is None:
        candidate = root.parent / "description/objects_description"
        description_root = candidate if candidate.is_dir() else None
    groups = []
    for category in categories:
        if category not in ("parallel", "pick_place"):
            raise ValueError(f"Unknown steering category: {category}")
        directory = root / category
        if not directory.is_dir():
            continue
        for run in sorted(directory.iterdir()):
            if runs is not None and run.name not in runs:
                continue
            manifest = run / "accepted/groups.jsonl"
            if not manifest.is_file():
                continue
            with manifest.open() as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    group = json.loads(line)
                    if group.get("status", "accepted") != "accepted":
                        continue
                    groups.append((category, run, group))

    def expand(item):
        category, run, group = item
        scene = run / "scenes" / f"L{int(group['layout_seed'])}"
        metadata = json.loads((scene / "scene_info.json").read_text())
        # Layout hashes group identical scenes even across collection runs.
        group_id = f"{category}:{group.get('layout_hash') or group['layout_seed']}"
        episodes = []
        for key, entry in sorted(group["episodes"].items(), key=lambda pair: int(pair[0])):
            stem = ("p" if category == "pick_place" else "t") + str(int(key))
            path = scene / f"{stem}.hdf5"
            if not path.is_file():
                raise FileNotFoundError(f"Accepted episode is missing: {path}")
            info = metadata[stem]
            steering = info["steering"]
            arm = steering["target_arm"]
            if arm not in ("left", "right"):
                raise ValueError(f"Invalid target arm in {path}: {arm}")
            prompt = info.get("instruction")
            if category == "pick_place" and not prompt:
                raise ValueError(f"Pick-place instruction missing: {path}")
            language = (grasp_language(info, description_root) if category == "parallel"
                        else pick_place_language(info, description_root))
            episodes.append({
                "path": str(path), "group_id": group_id, "category": category,
                "run": run.name, **language, "active_arm": arm,
                "target_index": int(steering["target_index"]),
                "calibration": steering["front_camera_calibration"],
                "bbox_switch_frame": steering.get("phase_boundaries", {}).get("bbox_switch_frame")
                    if category == "pick_place" else None,
            })
        return episodes

    with ThreadPoolExecutor(max_workers=16) as pool:
        records = [record for group in pool.map(expand, groups) for record in group]
    if not records:
        raise FileNotFoundError(f"No accepted steering episodes in {root}")
    paths = [record["path"] for record in records]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate episodes in accepted group manifests")
    return records
