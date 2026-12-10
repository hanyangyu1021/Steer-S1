"""Pair RoboAtom InternData-A1 segments with local LeRobot-v3 A1 episodes.

RoboAtom annotates an internal A1 release whose episode order is locally
permuted (|index offset| p50=4, p99=29). A local episode takes the RoboAtom
record with the same exact (task text, length) when that key is unique on both
sides, or when exactly one such record lies within ``window`` indices and no
other local owner of the key lies within ``window`` of it. Only contiguous
multi-step segmentations covering the whole episode are kept; ``strict``
further requires Pick/Place pairs whose objects are named in the task.
"""

from __future__ import annotations

import collections
import re
from typing import Collection, Iterable, List, Mapping, Tuple

import pyarrow as pa

# end_frame is inclusive, matching RoboAtom and the A1 semantic_segments L2 rows.
ROBOATOM_SCHEMA = pa.schema(
    [
        ("bucket", pa.string()),
        ("episode_index", pa.int64()),
        ("step_index", pa.int64()),
        ("start_frame", pa.int64()),
        ("end_frame", pa.int64()),
        ("skill", pa.string()),
        ("subgoal_text", pa.string()),
        ("roboatom_id", pa.string()),
        ("match", pa.string()),
    ]
)


def roboatom_subset_candidates(bucket: str) -> Tuple[str, ...]:
    """RoboAtom ``category/embodiment/task`` names for a local bucket id."""

    embodiment_dir, category, rest = bucket.split("/", 2)
    embodiment = "franka" if embodiment_dir.startswith("franka") else embodiment_dir
    rest = rest.removesuffix("/render")
    names = [rest, rest.replace("_language", "")]
    names.append(names[-1].replace("organize_the_colorful", "organize_colorful"))
    return tuple(dict.fromkeys(f"{category}/{embodiment}/{name}" for name in names))


def roboatom_subset(data_path: str) -> str:
    return data_path.split("InternData-A1/", 1)[1].split("/data/", 1)[0]


def usable_segments(segments: List[Mapping], num_frames: int) -> bool:
    starts = [int(segment["start_frame"]) for segment in segments]
    ends = [int(segment["end_frame"]) for segment in segments]
    return (
        len(segments) >= 2
        and starts[0] == 0
        and ends[-1] == int(num_frames) - 1
        and all(start <= end for start, end in zip(starts, ends))
        and all(end + 1 == start for end, start in zip(ends, starts[1:]))
        and all(str(segment["action_text"]).strip() for segment in segments)
    )


_STOPWORDS = frozenset(
    "the a an up with arm left right both arms on in into onto of to from and top first second third "
    "table it its object".split()
)
_OBJECT_RE = {
    skill: re.compile(rf"^{verb} (.+?)(?: (?:on|in|into|onto|to|from|with|at|near|beside|inside|under|next|over)\b.*?)?\.?$")
    for skill, verb in (("Pick", "Picks up"), ("Place", "Places"))
}


def _words(text: str) -> frozenset:
    return frozenset(word for word in re.findall(r"[a-z]+", text.lower()) if len(word) > 2 and word not in _STOPWORDS)


def strict_pick_place(task: str, segments: List[Mapping]) -> bool:
    """Pick/Place pairs whose objects are named in ``task`` and agree within each pair."""

    if len(segments) % 2:
        return False
    objects = []
    for index, segment in enumerate(segments):
        skill = ("Pick", "Place")[index % 2]
        match = segment["skill"] == skill and _OBJECT_RE[skill].match(" ".join(str(segment["action_text"]).split()))
        words = _words(match.group(1)) if match else frozenset()
        if not words & _words(task):
            return False
        objects.append(words)
    return all(pick & place for pick, place in zip(objects[0::2], objects[1::2]))


def match_bucket(
    bucket: str,
    local_episodes: Iterable[Mapping],
    roboatom_records: Iterable[Mapping],
    *,
    window: int = 64,
    strict: bool = False,
    skip_episodes: Collection[int] = (),
) -> Tuple[List[dict], collections.Counter]:
    """Return segment rows for matched local episodes and per-outcome counts.

    ``skip_episodes`` (locally annotated) still compete as key owners but never
    receive rows. ``window=0`` disables index disambiguation.
    """

    by_key = collections.defaultdict(list)
    for record in roboatom_records:
        by_key[(str(record["task"]).strip(), int(record["num_frames"]))].append(record)
    local_keys, owners = {}, collections.defaultdict(list)
    for row in local_episodes:
        tasks = row["tasks"] if isinstance(row["tasks"], (list, tuple)) else [row["tasks"]]
        keys = {(str(task).strip(), int(row["length"])) for task in tasks} & by_key.keys()
        local_keys[int(row["episode_index"])] = keys
        for key in keys:
            owners[key].append(int(row["episode_index"]))

    counts, rows = collections.Counter(), []
    for episode, keys in local_keys.items():
        if episode in skip_episodes or len(keys) != 1:
            counts["skipped" if episode in skip_episodes else "unmatched"] += 1
            continue
        key = next(iter(keys))
        records, how = by_key[key], "exact"
        if len(records) > 1 or len(owners[key]) > 1:
            records, how = [r for r in records if abs(int(r["episode_index"]) - episode) <= window], "index"
            if window <= 0 or len(records) != 1 or any(
                other != episode and abs(int(records[0]["episode_index"]) - other) <= window for other in owners[key]
            ):
                counts["ambiguous"] += 1
                continue
        record = records[0]
        if not usable_segments(record["segments"], record["num_frames"]) or (
            strict and not strict_pick_place(key[0], record["segments"])
        ):
            counts[f"{how}_unusable"] += 1
            continue
        counts[f"{how}_kept"] += 1
        for step, segment in enumerate(record["segments"]):
            text = " ".join(str(segment["action_text"]).split())
            rows.append(
                {
                    "bucket": bucket,
                    "episode_index": episode,
                    "step_index": step,
                    "start_frame": int(segment["start_frame"]),
                    "end_frame": int(segment["end_frame"]),
                    "skill": str(segment["skill"]),
                    "subgoal_text": text if text.endswith(".") else f"{text}.",
                    "roboatom_id": str(record["id"]),
                    "match": how,
                }
            )
    return rows, counts
