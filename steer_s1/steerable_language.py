"""Recover object-specific grasp language without importing training libraries."""
import re
import json
import os
from functools import lru_cache
from pathlib import Path
import random


# Semantic names from RoboTwin's bbox_grasp_asset_registry.v2.yml that cannot
# be obtained by removing the numeric model prefix and replacing separators.
_LEGACY_NAMES = {
    "055_small-speaker": "speaker", "057_toycar": "toy car",
    "059_pencup": "pen cup", "063_tabletrashbin": "desk bin",
    "068_boxdrink": "box drink", "070_paymentsign": "payment sign",
    "073_rubikscube": "rubiks cube", "078_phonestand": "phone stand",
    "101_milk-tea": "cup", "109_hydrating-oil": "oil bottle",
    "111_callbell": "call bell", "114_bottle": "bottle variant",
}


def grasp_instruction(info):
    """Keep explicit instructions; replace the old generic fallback by target name.

    The selected candidate, rather than the first object in the scene, defines
    the noun. Unknown legacy asset formats fail instead of inventing a label.
    """
    steering = info["steering"]
    arm = steering["target_arm"]
    if arm not in ("left", "right"):
        raise ValueError(f"Invalid target arm: {arm}")
    prompt = info.get("instruction")
    generic = f"Grasp and lift the indicated object with the {arm} arm."
    if prompt and prompt != generic:
        return prompt
    index = int(steering["target_index"])
    candidates = [c for c in steering.get("candidate_objects", [])
                  if int(c["candidate_index"]) == index]
    if len(candidates) > 1:
        raise ValueError(f"Duplicate target candidate: {index}")
    target = candidates[0] if candidates else {}
    if target.get("is_target") is False:
        raise ValueError(f"Candidate {index} is not marked as target")
    asset = info.get("info", {}).get("{A}")
    model = target.get("model")
    if asset and model and asset != model:
        raise ValueError(f"Target asset mismatch: {asset} != {model}")
    noun = steering.get("target_category") or target.get("category")
    if not noun:
        model = model or asset or ""
        match = re.fullmatch(r"(\d{3}_[^/]+)/base\d+", model)
        if not match:
            raise ValueError(f"Missing semantic category for target asset: {model!r}")
        name = match[1]
        noun = _LEGACY_NAMES.get(name, name.split("_", 1)[1])
    noun = " ".join(noun.replace("_", " ").replace("-", " ").split())
    if not noun:
        raise ValueError("Empty target category")
    return f"Grasp and lift the {noun} with the {arm} arm."


def normalize_object_phrase(value):
    phrase = " ".join(value.replace("_", " ").strip().rstrip(".").split())
    phrase = re.sub(r"^(?:a|an|the)\s+", "", phrase, flags=re.IGNORECASE)
    # Readable names for compound asset labels and the tabletop imprint stamp.
    for old, new in {"pillbottle": "pill bottle", "toycar": "toy car",
                     "pencup": "pen cup", "paymentsign": "payment sign",
                     "phonestand": "phone stand", "boxdrink": "drink carton",
                     "seal": "stamp"}.items():
        phrase = re.sub(rf"\b{old}\b", new, phrase, flags=re.IGNORECASE)
    if not phrase:
        raise ValueError("Empty object description")
    return phrase


@lru_cache(maxsize=4096)
def read_object_description(description_root, asset):
    root = Path(description_root).resolve()
    path = (root / (asset + ".json")).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Invalid target asset: {asset}")
    return json.loads(path.read_text())


def robodojo_instance(asset):
    """Resolve the original instance encoded by the native grasp exporter."""
    match = re.search(
        r"(?:^|/)robodojo__(Rigid|Clutter|Geometry)__([\w-]+)__(\d{5})/robotwin/base0$",
        asset or "",
    )
    if match:
        return "/".join(match.groups())
    return None


@lru_cache(maxsize=4096)
def read_robodojo_description(assets_root, instance):
    directory = Path(assets_root) / "Object/RoboDojo" / instance
    # A missing asset root or wrong instance must not silently disable language.
    if not directory.is_dir():
        raise FileNotFoundError(f"RoboDojo instance missing: {directory}")
    path = directory / "description.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def _robodojo_language_source(asset, description_root, category):
    instance = robodojo_instance(asset)
    if instance is None:
        return None
    if os.environ.get("ROBODOJO_ASSETS"):
        root = Path(os.environ["ROBODOJO_ASSETS"])
    elif description_root is not None:
        # Standard sibling checkouts: RoboTwin/description/objects_description.
        root = Path(description_root).resolve().parents[2] / "RoboDojo/Assets"
    else:
        root = Path(__file__).resolve().parents[2] / "RoboDojo/Assets"
    data = read_robodojo_description(str(root), instance)
    caption = data.get("caption") or {}
    names = caption.get("name", []) if isinstance(caption, dict) else []
    descriptions = data.get("description") or []
    names = [names] if isinstance(names, str) else names
    descriptions = [descriptions] if isinstance(descriptions, str) else descriptions
    phrases = [p for p in names + descriptions if isinstance(p, str) and p.strip()]
    noun = normalize_object_phrase(category or instance.split("/")[1])
    source = (f"RoboDojo/Assets/Object/RoboDojo/{instance}/description.json" if phrases
              else "scene_info.steering.target_category")
    return {"raw_description": noun, "seen": phrases or [noun], "unseen": []}, source


def grasp_language(info, description_root=None):
    """Attach all asset descriptions as one training text pool."""
    return _object_language(info, description_root, pick_place=False)


def pick_place_language(info, description_root=None):
    """Describe the selected object while preserving the placement instruction."""
    if not info.get("instruction"):
        raise ValueError("Pick-place instruction missing")
    # Older external datasets may only provide a single instruction.
    steering = info.get("steering", {})
    asset = steering.get("target_asset") or info.get("info", {}).get("{A}")
    if (description_root is None and robodojo_instance(asset) is None
            and not (info.get("text") or info.get("instruction_variants"))):
        return {"instruction": info["instruction"], "text": [info["instruction"]]}
    return _object_language(info, description_root, pick_place=True)


def _object_language(info, description_root, *, pick_place):
    # Validate the selected target even when an explicit instruction exists.
    validation_info = {**info, "instruction": None}
    grasp_instruction(validation_info)
    steering = info["steering"]
    target = next((c for c in steering.get("candidate_objects", [])
                   if int(c["candidate_index"]) == int(steering["target_index"])), {})
    asset = target.get("model") or info.get("info", {}).get("{A}")
    candidates = steering.get("candidate_assets")
    indexed_asset = None
    if candidates is not None:
        index = int(steering["target_index"])
        if not 0 <= index < len(candidates):
            raise ValueError(f"Invalid target index: {index}")
        indexed_asset = candidates[index]
    assets = {a for a in (asset, steering.get("target_asset"), indexed_asset) if a}
    if len(assets) > 1:
        raise ValueError(f"Target asset mismatch: {sorted(assets)}")
    asset = next(iter(assets), None)
    if info.get("text") or info.get("instruction_variants"):
        result = {k: info[k] for k in ("instruction", "object_name", "instruction_source",
                                      "source_instruction") if k in info}
        result.update(target_asset=asset, text=instruction_texts(info))
        result.setdefault("instruction", result["text"][0])
        return result
    native = _robodojo_language_source(
        asset, description_root, steering.get("target_category") or target.get("category"))
    if native is not None:
        source, instruction_source = native
    elif description_root is None:
        instruction = grasp_instruction(info)
        return {"instruction": instruction, "text": [instruction], "target_asset": asset}
    else:
        source = read_object_description(str(description_root), asset)
        instruction_source = f"RoboTwin/description/objects_description/{asset}.json"
    arm = steering["target_arm"]
    phrases = list(dict.fromkeys(normalize_object_phrase(p)
                                for p in source.get("seen", []) + source.get("unseen", [])))
    if not phrases:
        raise ValueError(f"Empty descriptions for {asset}")
    texts = ([f"Grasp the {phrase} and place it in the indicated region." for phrase in phrases]
             if pick_place else [f"Grasp and lift the {phrase} with the {arm} arm." for phrase in phrases])
    result = {"instruction": texts[0], "text": texts,
            "object_name": normalize_object_phrase(source["raw_description"]),
            "target_asset": asset,
            "instruction_source": instruction_source}
    if info.get("instruction"):
        result["source_instruction"] = info["instruction"]
    return result


def instruction_texts(record):
    """Read the text list, including compatibility with older split pools."""
    texts = record.get("text")
    if texts is None:
        pools = record.get("instruction_variants", {})
        texts = pools.get("seen", []) + pools.get("unseen", [])
    if isinstance(texts, str):
        texts = [texts]
    return list(dict.fromkeys(texts)) if texts else [record["instruction"]]


def select_grasp_instruction(record, split):
    texts = instruction_texts(record)
    return random.choice(texts) if split == "train" else texts[0]


def validate_source_instruction(record, stored):
    """Compare raw HDF5 language to its source, not an augmented paraphrase."""
    if stored is None:
        if record.get("category") == "pick_place":
            raise ValueError("Pick-place HDF5 instruction missing")
        return
    if stored != record.get("source_instruction", record["instruction"]):
        raise ValueError(f"HDF5/scene language mismatch: {record.get('path', '')}")
