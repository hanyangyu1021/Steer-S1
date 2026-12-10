# Dual-arm EEF action contract

RoboTwin uses one 16-value end-effector command:

`left position xyz, left quaternion wxyz, left gripper, right position xyz,
right quaternion wxyz, right gripper`.

The JSON response expresses each arm separately:

- `position`: absolute environment-frame metres, length 3;
- `quaternion_wxyz`: absolute unit quaternion `[w,x,y,z]`, length 4;
- `gripper_closed`: boolean; true maps to 0 and false maps to 1.

The normalized gripper convention is `0=closed`, `1=open`. A close command
drives toward fully closed but physical contact may stop the fingers around an
object; a measured value above zero can therefore be evidence of an intervening
object, but RGB and lift behavior must confirm the grasp.

The active task recipe provides the episode's table-surface world `z` once.
Use it as a collision reference together with RGB; do not copy a fixed grasp
height from another robot benchmark.

For the Aloha-AgileX embodiment, these `quaternion_wxyz` values are the native
RoboTwin top-down grasp references:

- canonical straight down: `[-0.5, 0.5, -0.5, -0.5]`;
- left arm, slight reach-friendly tilt: `[-0.61239, 0.353523, -0.61239, -0.353524]`;
- right arm, slight reach-friendly tilt: `[-0.353523, 0.61239, -0.353524, -0.61239]`.

With the canonical straight-down orientation, an EEF `z` approximately 0.12 m
above the table surface places the grasp region at tabletop level. Treat this
as an approach reference, not a universal object target: stop above it,
reobserve, and descend in millimetre-scale corrections. The listed
quaternions are references, not a mandatory grasp policy. Choose top-down,
side, or another task-compatible orientation from current RGB, reachable
geometry, a stable contact region, and the manipulation that must follow.

Return `mode=act` with these targets to move. Return `mode=give_up` and
`target=null` only when repeated visible evidence shows that completion is no
longer recoverable; the host then executes nothing and ends the episode.

Every target is local to the latest measured state. Per arm, translation must
not exceed 0.10 m and quaternion angular distance must not exceed 0.5 rad.
Both arms are always present. Holding an arm means repeating its measured
position and quaternion, not inventing a neutral pose.

The host rejects stale request IDs, malformed or non-finite numbers, non-unit
quaternions, and out-of-bound motion before simulator execution. Each dual-arm
micro-step is planned atomically: if either arm is unreachable, neither arm nor
gripper moves. Accepted targets are executed with a closed-loop micro-stepper:
each measured ACK
advances at most 0.02 m / 0.1 rad toward your target before the next planning
sample. A valid target is not proof of collision clearance, contact, grasp,
arrival, or task success.
