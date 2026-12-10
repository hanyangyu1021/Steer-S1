# RoboTwin observation semantics

`head_camera` is the fixed overview and is always supplied. `left_camera` and
`right_camera`, when supplied by the active configuration, are wrist views and
move with their corresponding arms. Never assume that an omitted camera is
available. Images are RGB only; no depth, segmentation, collision, contact, or
object-state truth is supplied.

All robot geometry uses the shared RoboTwin world frame.
`current_eef.left/right` contains the measured absolute control-frame position,
`quaternion_wxyz`, and current gripper value. `current_tcp.left/right` contains
the measured gripper-center pose: this is the point between the fingers that
must reach and move with the object. On this robot the TCP is 0.12 m forward
from the EEF along the EEF's local +x axis, with the same orientation. Action
targets remain EEF targets; use the TCP only to judge actual finger/object
alignment and clearance. Fixed arm-base and camera poses are intentionally
omitted from each repeated state packet; localize from current RGB and measured
EEF/TCP poses.

Treat measurements and fresh images as evidence; do not treat earlier targets
as confirmed execution.

The compact text packet includes a unique `request_id`, zero-based decision
number, current EEFs, optional `last_execution` feedback (micro-steps executed,
environment-step delta, planner rejection, native success flag), budgets, and
the stage-memory update request. Static instruction, geometry conventions, and
motion limits live in developer instructions instead of being repeated.

The persistent Codex thread retains recent image turns. When that image window
is refreshed, old images are dropped and the host replays one bounded stage
summary plus recent compact action records. Historical actions are context,
never pending commands.

A static task recipe is injected once per episode. It lists public success
conditions distilled from RoboTwin's native checker. It is not live object
truth, segmentation, reward, or a direct `check_success()` query.

Prefer short moves that create an observable improvement. Preserve clearance
for fingers and held objects before lateral motion. Align above a destination,
lower, release only when supported, and withdraw vertically before moving
sideways. Completion requires fresh visual evidence plus RoboTwin's native
success signal; visual plausibility alone is insufficient.
