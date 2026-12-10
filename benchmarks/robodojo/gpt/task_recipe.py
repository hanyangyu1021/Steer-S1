"""Task text for the RoboDojo planner.

The official Detail Description stays verbatim. A task note is appended only
when one is listed below.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np


def detailed_instruction(obs: Mapping[str, Any]) -> str:
    extra = obs.get("extra_info")
    value = extra.get("detailed_instruction") if isinstance(extra, Mapping) else None
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if isinstance(value, np.ndarray):
        value = value.reshape(-1)[0] if value.size else None
    if isinstance(value, (bytes, np.bytes_)):
        value = bytes(value).decode("utf-8")
    text = str(value).strip() if value is not None else ""
    if not text:
        raise KeyError(
            "obs['extra_info']['detailed_instruction'] is missing; update RoboDojo "
            "to a version that provides the official Detail Description"
        )
    return text


def _note(*bullets: str) -> str:
    return "# Task notes\n\n" + "\n".join(f"- {bullet}" for bullet in bullets)


CLASSIFY_RECOVERY = (
    "If another unsorted object is identified and held, prioritize its "
    "correct basket over putting it back, respecting task order and arm/transfer rules."
)


TASK_NOTES = {
    "build_tower": _note(
        "Four white cubes (two per side); LONG board farther away, SHORT board nearer. "
        "Keep cubes upright and boards flat; place one object at a time.",
        "LEFT then RIGHT places its innermost cube on clear tabletop just beyond the "
        "long board, under its future ends, spaced slightly less than its length apart. "
        "Both arms grasp near their respective board ends and lay it level across the cubes.",
        "Each arm places its remaining cube on the long board, spaced slightly less "
        "than the short board's length apart. Both arms lift the short board by its ends "
        "and lay it level across these cubes, centered over the long board.",
        "Using each block's same-side arm, lay the tan block flat at the short board's "
        "center, then place the green triangular roof LAST at the tan block's center, "
        "flat face down and ridge up. Align both blocks lengthwise with the boards.",
        "End each placement path at its destination, never near the cube's pickup spot. "
        "Judge placement only after releasing and clearing the object. "
        "Success requires both arms back at their start poses.",
    ),
    "arrange_largest_number": _note(
        "An arm places a digit directly only on the pads of its own half or the middle "
        "pad(s) of the row (one for an odd count, two for an even count).",
        "For any farther pad, never carry the digit across the midline: use the "
        "cross-side transfer near the table center and let the other arm place it.",
    ),
    "classify_objects": _note(
        "The basket's side strictly decides the placing arm: LEFT places into the "
        "left basket, RIGHT into the right basket, and the arm on the object's side "
        "places into the middle basket directly.",
        "Never carry an object across the midline to a far-side basket; use the "
        "cross-side transfer.",
        "Finish one arm's reachable objects before switching to the other arm.",
        CLASSIFY_RECOVERY,
    ),
    "classify_objects_by_language": _note(CLASSIFY_RECOVERY),
    "fasten_screws": _note(
        "Each color pairs a loose hex nut with a fixed screw: carry the nut and lower it "
        "onto the same-color screw, one pair at a time.",
        "The screw's side picks the placing arm; a nut on the other side goes through "
        "the cross-side transfer first.",
        "Once the nut sits on the screw, tighten it in place with about five short "
        "grip-turn-release cycles, boxing only the nut with each path kept at the nut. "
        "Never lift a seated nut off to realign it.",
        "Then release, return the arm and start the next pair.",
    ),
    "fold_clothes": _note(
        "Always box the entire garment in its current shape, including visible sleeves "
        "and hem. Keep each trajectory to the next short phase: grasp, then fold.",
        "Fold each cuff to the opposite underarm and release, one sleeve at a time.",
        "Then grasp both lower hem corners before lifting them together to the shoulder "
        "line. Flatten and square the fold before returning the arms.",
    ),
    "pack_objects_into_box": _note(
        "First move obstructing objects off the table center, then set the box there "
        "upright with its opening up.",
        "Pack one object at a time with its front facing left. After each release, "
        "correct that object's position before taking the next.",
    ),
    "pour_balls_into_vase": _note(
        "Grasp near the cup rim with the cup-side arm. If the vase is across the "
        "midline, hand the cup directly to the vase-side arm, releasing only after "
        "it grips; otherwise use the same arm.",
        "Box the cup and vase. Align the cup lip just above the vase opening before "
        "tilting, then hold steady while pouring. Guide alignment, pouring and "
        "upright set-down in separate short phases.",
    ),
    "plug_in_charger": _note(
        "Pick only the charger; leave the power strip on the table. The charger always "
        "changes hands: the arm on the charger's side picks it and hands it directly "
        "to the other arm above the table center, releasing only after the receiving "
        "gripper holds it. Never carry it across the midline with one arm.",
        "The receiving arm inserts it; if the socket is on the giving arm's side, hand "
        "it back the same way. Release and return both arms.",
    ),
    "organize_table": _note(
        "After the placements, confirm before complete: the alarm clock stands upright, "
        "the keyboard covers the whole marked frame, the figurine stands on the center "
        "of its base, and the mouse is on its pad. Keep guiding anything unmet.",
    ),
    "stack_blocks": _note(
        "First move one block to the table center as the base, then stack the other "
        "two on it one at a time.",
    ),
    "stack_blocks_by_language": _note(
        "First move the bottom block to the table center as the base, then stack the "
        "middle and the top block on it in order.",
    ),
    "hang_mugs": _note(
        "LEFT hangs left-side mugs and RIGHT hangs right-side mugs; each arm hangs its "
        "first mug on a lower hook.",
    ),
    "make_kong": _note(
        "Push the three matching tiles down strictly from the image-left one to the "
        "image-right one, each with the arm on its side.",
        "Draw the replacement with LEFT, hand it directly to RIGHT above the table "
        "center and let RIGHT stand it at the row's right end in one continuous move; "
        "never stage it on the table.",
    ),
    "play_stacking_toy": _note(
        "Fill the pegs strictly from the longest (image-left) to the shortest "
        "(image-right); finish every piece of one peg's group before starting the next.",
    ),
    "play_tic_tac_toe": _note(
        "If the opponent has not started after two waits, recheck both arms are home "
        "and the last piece is released flat at its cell center; correct any visible "
        "issue, return home, and restart the wait count. Once the opponent starts, "
        "remain still until it finishes and returns.",
    ),
    "make_toast": _note(
        "Each slice changes hands in mid-air above the table center: the rack-side arm "
        "picks it and releases only after the toaster-side arm holds it; never set it on "
        "the table. The receiving arm inserts it, and the lever is pressed after both slices.",
    ),
    "imitate_sorting_sequence": _note(
        "Restate the full demonstrated order and how many objects are already placed in "
        "every reason until the task is complete.",
        "Never skip or substitute the current object after a failed grasp or transfer; "
        "advance only after it is released into the policy basket in the demonstrated order.",
    ),
    "insert_tubes": _note(
        "Using the tubes' INITIAL image positions, pick and insert them in order: "
        "middle, right, then left, into the rack's middle, right and left holes, "
        "respectively. Keep this mapping as tubes are removed, and aim each "
        "insertion path at its assigned hole.",
    ),
    "sort_nesting_dolls_by_size": _note(
        "Extend an existing valid row, or choose a clear row near the table center "
        "with room for all five dolls. Keep correctly placed dolls; do not move them "
        "just to match an earlier waypoint.",
        "Place each doll directly in its size-ranked position when reachable; stage "
        "on clear central tabletop only for necessary cross-side transfers. Lift "
        "clear of neighboring dolls before moving sideways.",
    ),
    "sweep_blocks": _note(
        "Box the broom and the dustpan, never the blocks; box only the broom until "
        "its handoff is done.",
        "LEFT keeps the pan flat on the table, aligning its mouth near each target "
        "and holding it steady during each sweep.",
        "RIGHT's path moves the bristles to the target's right, lowers them to the "
        "table and sweeps through the pan mouth. Put down both tools only after "
        "all targets are inside.",
    ),
    "pick_from_conveyor_by_image": _note(
        "RIGHT intercepts the basket's right rim before it leaves view. LEFT "
        "intercepts the board-matched object in parallel when the paths are clear. "
        "If the paths compete, secure the basket first. Box both when visible, "
        "including the held basket.",
        "Keep boxes on current positions. On the first visible frame, including "
        "decision 0, aim each moving grasp at the predicted grip point when the "
        "fingers close. The belt carries the object and the ungrasped basket to "
        "the right in the head view, so lead both grasps to the right even before "
        "a second frame is available. Update the lead from observed motion.",
        "Lift the basket clear of the belt and keep its opening level. If it blocks "
        "LEFT's grasp path, shift it slightly to image right, keeping the opening "
        "visible and within LEFT's placement reach. Then hold RIGHT's pose.",
        "A grasp is confirmed when the object follows the gripper. If the target "
        "keeps moving with the belt, intercept it again while reachable. Once both "
        "grasps are confirmed, LEFT releases the target over the basket center "
        "while RIGHT holds the basket raised and level.",
    ),
    "store_laptop_and_headphones": _note(
        "Grasp a lower side earcup, keeping the headband bridge clear to rest on the stand.",
        "LEFT hangs the headphones. If they start on the right, RIGHT picks them and "
        "hands them directly to LEFT above the table center, releasing only after LEFT "
        "grips them; never carry them across the table with RIGHT.",
        "RIGHT then closes the laptop lid and releases it.",
        "LEFT grasps the closed laptop near the table center and lifts it; RIGHT takes "
        "it from LEFT, LEFT releases, and RIGHT lowers it upright into the rack.",
    ),
    "swap_blocks": _note(
        "Judge whether a placed block is centered from the current head or wrist view; "
        "never spend a step moving a gripper away just to inspect it. Once it is "
        "released, press the button once and continue with the next transfer.",
    ),
}


PLACE_TARGET_TASKS = (
    "arrange_largest_number", "classify_objects", "fasten_screws", "hang_mugs",
    "pack_objects_into_box",
    "imitate_sorting_sequence", "make_toast", "play_stacking_toy", "play_tic_tac_toe",
    "pour_balls_into_vase", "pour_liquid_into_cup", "put_bottles_into_dustbin",
    "stack_bowls", "swap_blocks",
)


def boxes_place_target(task: str | None) -> bool:
    name = str(task or "").removesuffix("_random").removesuffix("_by_language")
    return bool(name) and any(base == name or base.startswith(name + "_")
                              for base in PLACE_TARGET_TASKS)


def build_task_recipe(description: str, task: str | None = None) -> str:
    parts = [
        "# Task description",
        "",
        "Two arms face the table. The LEFT arm appears on the image left and the RIGHT "
        "arm on the image right of the fixed head camera.",
        "",
        "The official task description follows verbatim.",
        "",
        description.strip(),
    ]
    if boxes_place_target(task):
        parts += ["", "This task boxes place targets."]
    name = str(task or "")
    notes = TASK_NOTES.get(name) or TASK_NOTES.get(name.removesuffix("_random"))
    if notes:
        parts += ["", notes]
    return "\n".join(parts)


__all__ = ["build_task_recipe", "detailed_instruction"]
