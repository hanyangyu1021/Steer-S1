"""Static RoboTwin task recipes with visual guidance and native success rules.

Recipes describe public task rules only. They must never include live
object coordinates, simulator reward queries, or other hidden state.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
import re
import textwrap


_ROBOTWIN_ROOT = Path(
    os.environ.get("ROBOTWIN_ROOT")
    or os.environ.get("ROBOTWIN_PATH")
    or Path.cwd()
).resolve()
_ENVS_ROOT = _ROBOTWIN_ROOT / "envs"
_SAFE_TASK_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PLACE_ON_TARGET_TASKS = {
    "move_pillbottle_pad",
    "move_stapler_pad",
    "place_can_basket",
    "place_container_plate",
    "place_empty_cup",
    "place_fan",
    "place_mouse_pad",
    "place_object_basket",
    "place_object_scale",
    "place_object_stand",
    "place_phone_stand",
    "place_shoe",
}
_PLACE_AT_LANDING_REGION_TASKS = {"move_can_pot", "stamp_seal"}
_TWO_PERSISTENT_BBOX_TASKS = {
    "pick_diverse_bottles",
    "pick_dual_bottles",
    "place_bread_basket",
    "place_bread_skillet",
    "place_burger_fries",
    "place_cans_plasticbox",
    "place_dual_shoes",
    "scan_object",
}


def build_task_recipe(
    task_name: str,
    *,
    instruction: str | None = None,
    table_surface_z_m: float | None = None,
) -> str:
    """Return a compact recipe plus the task's static native success checker."""
    name = str(task_name).strip()
    recipe = _generic_recipe(name, instruction=instruction)
    if name == "adjust_bottle":
        recipe += (
            "\n\nIn the initial head-camera image, if the bottle's mouth/cap "
            "points left, use the RIGHT robot arm; if it points right, use "
            "the LEFT robot arm. For the approach to the grasp, do not draw a "
            "near-straight path from the gripper to the bottle: draw an "
            "upward-convex arc whose intermediate points lie clearly above "
            "(smaller y than) the straight line from the gripper's start to "
            "the grasp point, bulging most near the middle, then descend onto "
            "the bottle."
        )
    elif name == "blocks_ranking_rgb":
        recipe += (
            "\n\nPlace red, green, and blue from left to right in a single row "
            "on the lower part of the visible tabletop (toward the camera), "
            "with all three at the same table depth."
        )
    elif name == "click_alarmclock":
        recipe += "\n\n" + "\n".join(
            [
                "## Identify the alarm clock",
                "- First look for a dark rectangular digital clock, or a rounded "
                "square analog clock with a purple/blue casing and green stripe. "
                "If neither matches, look for other clock designs.",
                "- The clock may be rotated or partly off-screen, hiding its face.",
            ]
        )
    elif name == "beat_block_hammer":
        recipe += "\n\n" + "\n".join(
            [
                "## Hammer grasp and strike",
                "- Match arm to the red block's image side: image-left LEFT; "
                "image-right RIGHT.",
                "- Tight-bbox and grasp the black handle midpoint—not the metal "
                "head/claw or yellow end.",
                "- Once the hammer moves with the gripper, switch the sole bbox "
                "to the red block and keep it there through the strike.",
            ]
        )
    elif name == "handover_block":
        recipe += "\n\n" + "\n".join(
            [
                "## Side grasp and handover",
                "- Side-grasp the upright red block at mid-height; never top-grasp it.",
                "- LEFT approaches image-left to right and lifts; RIGHT approaches "
                "image-right to left while LEFT holds.",
                "- Close RIGHT before opening LEFT; place upright on the blue pad "
                "and open RIGHT.",
            ]
        )
    elif name in {"pick_diverse_bottles", "pick_dual_bottles"}:
        recipe += "\n\nSide-grasp both bottles at mid-body from the outer sides."
    elif name == "hanging_mug":
        recipe += "\n\n" + "\n".join(
            [
                "## Staged mug hanging",
                "- LEFT grasps the outer body below the rim, preferably opposite the "
                "handle—never the rim, opening, or handle—then stages it at lower "
                "image-center, releases, and withdraws.",
                "- RIGHT grasps opposite the handle: upper-right handle → lower-left "
                "body; left handle → upper-right body. Keep bbox on the mug "
                "until it moves with RIGHT; then bbox the rack peg, hang, and release.",
            ]
        )
    elif name == "lift_pot":
        recipe += "\n\n" + "\n".join(
            [
                "## Two-handle side grasp",
                "- Side-grasp both handles from outside at handle height: LEFT moves "
                "image-left to right, RIGHT moves image-right to left; never top-grasp.",
                "- Close both, then lift together while keeping the pot upright.",
            ]
        )
    elif name == "open_laptop":
        recipe += "\n\n" + "\n".join(
            [
                "## Open continuously",
                "- Tight-bbox the whole laptop. On the screen panel, find the long outer "
                "edge opposite the hinge and target its geometric midpoint between its "
                "ends—never either corner.",
                "- First approach and pinch that midpoint. Once pinched, keep closed and "
                "rotate the screen upward around the hinge axis in a short opening arc.",
            ]
        )
    elif name == "open_microwave":
        recipe += "\n\n" + "\n".join(
            [
                "## Open continuously",
                "- Bbox the whole microwave (body + door). LEFT side-grasps the handle; "
                "once closed, keep LEFT tightly closed until native success.",
                "- Use only a short incremental pull each decision: slightly toward the "
                "camera, then a short leftward hinge arc.",
            ]
        )
    elif name in {"place_a2b_left", "place_a2b_right"}:
        side = "left" if name.endswith("_left") else "right"
        recipe += "\n\n" + "\n".join(
            [
                "## Place beside",
                "- Before grasping, tight-bbox object A.",
                f"- Once grasped, bbox the landing region immediately {side} of object B "
                "through transport and release—not B or the held A.",
            ]
        )
    elif name == "place_fan":
        recipe += "\n\n" + "\n".join(
            [
                "## Pad-side arm",
                "- Use the pad-side arm to grasp and place the fan: if the pad is on "
                "the left, use LEFT; if it is on the right, use RIGHT.",
            ]
        )
    elif name == "place_can_basket":
        recipe += "\n\n" + "\n".join(
            [
                "## Can then basket",
                "- Use the can-side arm to place the can; use the opposite arm to "
                "lift the basket.",
                "- The can-placement arm should lift the can high, then place it into "
                "the image-upper half of the basket opening.",
                "- For lifting, end the trajectory on the handle centered above the "
                "basket. Once securely grasped, use a short, slightly diagonal lift "
                "trajectory mirrored for the active arm, keeping the basket upright.",
            ]
        )
    elif name == "place_cans_plasticbox":
        recipe += "\n\n" + "\n".join(
            [
                "## Simultaneous grasp, sequential placement",
                "- Only on each arm's first grasp approach, if its TCP cannot be "
                "localized, enter at (0, 0.6) for LEFT or (1, 0.6) for RIGHT. "
                "When visible, start at that gripper's grasp center instead; "
                "do not reuse boundary entries for later approaches.",
                "- Grasp both cans together: LEFT takes the left can, RIGHT the "
                "right. Emit both arm paths when the grasp targets are visible; "
                "lift both before placing either.",
                "- For RIGHT, aim to the image-right of the can's center, "
                "keeping the grasp point on the can.",
                "- If RIGHT's grasp point is occluded, set its trajectory to null.",
                "- LEFT places and releases first while RIGHT holds. LEFT then "
                "withdraws as RIGHT places and releases in the remaining space.",
                "- Finish with both grippers open and clear. Use this order even "
                "if the instruction lists the cans sequentially.",
            ]
        )
    elif name == "place_object_basket":
        recipe += "\n\n" + "\n".join(
            [
                "## Object then basket",
                "- Use the object-side arm to place and release the object; use only "
                "the opposite arm to grasp and lift the basket.",
                "- After the placing arm clears the basket, grasp the basket securely "
                "near the active arm, then use a short, slightly outward diagonal lift "
                "mirrored for the active arm while keeping the basket upright.",
                "- During the basket lift, emit a trajectory only for the lifting arm.",
            ]
        )
    elif name == "scan_object":
        recipe += "\n\n" + "\n".join(
            [
                "## Simultaneous grasp",
                "- Grasp the scanner and the object simultaneously: use the scanner-side "
                "arm for the scanner and the opposite arm for the object.",
                "- During the initial grasp, emit trajectories for both arms.",
            ]
        )
    elif name == "stack_bowls_three":
        recipe += "\n\n" + "\n".join(
            [
                "## Sequential bowl stacking",
                "- Handle exactly one bowl at a time; never pick up or hold two "
                "unplaced bowls simultaneously.",
                "- Establish the bottom bowl first. For each remaining bowl: grasp "
                "one bowl, center it above the current stack, lower it gently, open "
                "the gripper, and withdraw the arm clear.",
                "- After every placement, wait for the bowl to settle and visually "
                "verify a stable concentric stack before approaching the next bowl.",
                "- Report complete only after all three bowls are visibly nested and "
                "both grippers are open and clear of the stack.",
            ]
        )
    elif name == "put_bottles_dustbin":
        recipe += "\n\n" + "\n".join(
            [
                "## Bottle handling",
                "- Always start with the leftmost bottle. Then among the remaining bottles, "
                "grasp the nearer one first (usually larger image y). Finish each bottle's "
                "grasp, transport, and release before touching another; keep the inactive "
                "arm open and still.",
                "- Side-grasp each bottle at mid-body from the outer side.",
                "- LEFT carries image-left bottles directly to the dustbin. RIGHT grasps "
                "image-right bottles, hands them to LEFT, then LEFT deposits them.",
                "- Track only the active bottle with a tight bbox. Confirm it moves with "
                "the gripper before transport; release inside the dustbin opening.",
            ]
        )
    elif name == "put_object_cabinet":
        recipe += "\n\n" + "\n".join(
            [
                "## Object and lower-drawer handling",
                "- Use exactly two persistent bbox targets throughout every guide "
                "decision: (1) the instructed object and (2) the lower drawer handle. "
                "Keep their label order stable, and do not bbox the cabinet body or "
                "an upper drawer.",
                "- The arm on the object's image side grasps and keeps holding the "
                "object. The opposite arm grasps the lower drawer handle and pulls "
                "the drawer outward; never swap these roles after a failed attempt.",
                "- Execute in order: grasp the object; grasp and pull the lower handle "
                "with the other arm; lift the object; place and release it inside the "
                "open lower drawer.",
            ]
        )
    elif name == "dump_bin_bigbin":
        recipe += "\n\n" + "\n".join(
            [
                "## Small-bin handling",
                "- Pinch the rim with one finger inside and one outside. If initially "
                "RIGHT, use the RIGHT hand to set it upright at table center, release, "
                "then regrasp with the LEFT; if LEFT, use the LEFT hand directly.",
                "- Carry it upright toward image upper-left with the LEFT hand, then "
                "tip it decisively through a large angle until empty.",
                "- Keep a tight bbox on the small bin while visible; if it goes "
                "off-screen during pouring, use null and continue.",
            ]
        )
    elif name == "turn_switch":
        recipe += (
            "\n\n## Arm selection\n"
            "- If the instruction does not name an arm, choose from the direction the "
            "switch faces—not from its image-left/right position."
        )
    if name in _TWO_PERSISTENT_BBOX_TASKS:
        recipe += "\n\n" + "\n".join(
            [
                "## Two persistent bbox targets",
                "- Use exactly two persistent bbox targets throughout every guide "
                "decision. Identify and label both targets from the live instruction, "
                "task recipe, and current image.",
                "- Keep this label order stable. If a target is temporarily occluded "
                "or off-screen, retain its label and list position with a null bbox; "
                "never replace it with the destination or background.",
            ]
        )
    if name in _PLACE_ON_TARGET_TASKS:
        recipe += (
            "\n\n## Placement bbox\n"
            "- Before grasping, bbox the item; once grasped, bbox destination B "
            "through transport and release—not the held item."
        )
    elif name in _PLACE_AT_LANDING_REGION_TASKS:
        recipe += (
            "\n\n## Placement bbox\n"
            "- Before grasping, bbox the item; once grasped, bbox its final landing "
            "region through transport and release—not the held item."
        )
    if table_surface_z_m is not None:
        recipe = "\n".join(
            [
                recipe,
                "",
                "## Episode workspace geometry",
                f"- Table surface: world-frame z = {float(table_surface_z_m):.4f} m.",
                "- This is a fixed environment calibration value, not object state.",
            ]
        )
    checker = _extract_check_success_source(name)
    if checker is None:
        return recipe
    return "\n".join(
        [
            recipe,
            "",
            "## Native success checker (automatically loaded)",
            "This is static task source, not runtime object state. Treat it as the "
            "authoritative success rule. Values read from `self` remain hidden; "
            "judge progress from RGB and measured robot state only.",
            "```python",
            checker,
            "```",
        ]
    )


def _extract_check_success_source(task_name: str) -> str | None:
    """Read check_success from envs/<task>.py without importing task code."""
    if not _SAFE_TASK_NAME.fullmatch(task_name):
        return None
    task_file = _ENVS_ROOT / f"{task_name}.py"
    try:
        source = task_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(task_file))
    except (OSError, SyntaxError, UnicodeError):
        return None

    preferred_class: ast.ClassDef | None = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == task_name:
            preferred_class = node
            break
    classes = [preferred_class] if preferred_class is not None else [
        node for node in tree.body if isinstance(node, ast.ClassDef)
    ]
    for class_node in classes:
        for node in class_node.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "check_success":
                segment = ast.get_source_segment(source, node)
                if segment:
                    return textwrap.dedent(segment).strip()
    return None


def _generic_recipe(task_name: str, *, instruction: str | None = None) -> str:
    lines = [
        f"# Task recipe: {task_name}",
        "",
        "Follow the original live instruction.",
        "RoboTwin reports native success separately; visual completion alone is not success.",
        "Do not assume access to hidden object coordinates, segmentation truth, or reward queries.",
    ]
    if instruction:
        lines.extend(["", f"Live instruction: {instruction}"])
    return "\n".join(lines)


__all__ = ["build_task_recipe"]
