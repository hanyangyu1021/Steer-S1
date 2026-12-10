# RoboDojo GPT harness: task recipes

Overview of how task recipes are constructed for the RoboDojo VLM planner. How
to launch evaluations is covered in
[benchmarks/robodojo/README.md](../benchmarks/robodojo/README.md).

## Recipe construction

Recipes are built by `build_task_recipe(description, task)` in
`benchmarks/robodojo/gpt/task_recipe.py`:

1. **Camera convention and official description**: states that the LEFT arm
   appears on the image left and the RIGHT arm on the image right of the fixed
   head camera, then includes RoboDojo's official Detail Description verbatim
   (extracted from `obs["extra_info"]["detailed_instruction"]` by
   `detailed_instruction()`).
2. **Place-target boxing (`PLACE_TARGET_TASKS`)**: if `boxes_place_target(task)`
   matches (stripping `_random` / `_by_language` suffixes), appends
   `This task boxes place targets.` so the planner includes placement-target
   boxes matching the finetune annotations.
3. **Task notes (`TASK_NOTES`)**: if the task (or its base name without
   `_random`) has an entry in `TASK_NOTES`, appends a concise `# Task notes`
   section with task-specific execution constraints.

## Guidelines for adding or tuning task notes

Base any task note on the training demonstrations: the WAM follows its demo
prior, so plans that contradict the demonstrations are executed poorly.

- Demo videos: `RoboDojo/data/RoboDojo_hdf5/<task>/arx_x5/preview_video/`
- Subtask annotations: `RoboDojo/data/sam3_active_bbox/<task>/arx_x5/annotations/`
- Bbox review videos: `RoboDojo/data/sam3_active_bbox/<task>/arx_x5/reviews/`

Each WAM chunk is 32 simulator steps, so an episode allows
`ceil(step_lim / 32)` planning decisions (where `step_lim` is the task's step
limit in RoboDojo).

Keep `TASK_NOTES` short and focused on high-leverage priors that are not obvious
from the official description alone:

- **Arm assignment & cross-side transfer**: e.g., mid-air handoff vs. tabletop
  transfer (`arrange_largest_number`, `classify_objects`, `fasten_screws`,
  `make_kong`, `make_toast`, `plug_in_charger`, `pour_balls_into_vase`,
  `sort_nesting_dolls_by_size`, `store_laptop_and_headphones`).
- **Ordering & phasing**: e.g., stacking base-first (`stack_blocks`,
  `stack_blocks_by_language`), peg/tube/tile order (`insert_tubes`,
  `make_kong`, `play_stacking_toy`), multi-stage assembly (`build_tower`,
  `fold_clothes`, `pack_objects_into_box`), or moving-belt lead
  (`pick_from_conveyor_by_image`).
- **Verification & recovery**: e.g., turn-taking waits (`play_tic_tac_toe`),
  re-checking placement before finishing (`organize_table`, `swap_blocks`), or
  recovering from grasping a different unsorted item (`classify_objects`,
  `classify_objects_by_language`).

Unit tests covering `detailed_instruction()`, `build_task_recipe()`, and
`boxes_place_target()` live in
`benchmarks/robodojo/gpt/test_detailed_instruction.py` and
`benchmarks/robodojo/gpt/test_place_bbox.py`.
