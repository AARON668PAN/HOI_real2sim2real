"""The HU_D04 pose limits this project asks retargeting to respect, in one place.

`docs/Motion Generation第一阶段计划.md` names two of these but leaves both without numbers:
section 2.2 lists "torso pitch" under 软约束 and the quality table lists "驼背 / torso" with
the definition "torso pitch/roll 相对任务阶段的可接受区间" -- an interval nobody filled in.
The numbers here are that interval, chosen from the measured distribution rather than
picked: over 300 unconstrained clips `waist_pitch` sat on its 45 deg URDF limit for >=75%
of them and the pelvis dropped to 26 cm.

Everything lands in `RobotConfig.MANUAL_LB / MANUAL_UB / MANUAL_COST`, which
`create_task_constants` copies into the task constants and the retargeter writes straight
into `q_a_lb / q_a_ub / Q_diag` (`interaction_mesh_retargeter.py:182-195`). That makes them
**robot-level and per-frame** -- they hold for walking, standing and carrying alike, unlike
the object-warp augmentation which only acts while the object is down.

Measured effect at (waist_cost 0.15, root_floor 0.75) on sub3_largebox_017:

    waist pitch mean   21.3 -> -0.8 deg      frames over 20 deg   61.8% -> 0%
    pelvis z min       69.0 -> 76.8 cm       knee max            99.6 -> 85.7 deg
    hand -> box surface  -3.88 -> -3.90 cm   sole penetration    -0.50 -> -0.49 cm

The last row is the point: the pose changed and the task did not.

The waist cost is now OFF by default, and that first table is why -- read it again. It says
the waist joint stopped moving, and nothing else about the torso. It was the wrong metric:
`waist_pitch` is a JOINT angle, and the pelvis of this robot is a free joint, so the torso's
world lean is `root pitch + waist_pitch` and the waist is only one of the two contributors.
Measured by FK, hip pitch moves the torso's world attitude by exactly 0.0 deg at any angle --
it swings the legs under the pelvis instead -- so pinning the waist does not reduce the lean,
it relocates it to the root. World torso tilt only went 34.0 -> 21.8 deg while hip pitch
compensated -37 deg, i.e. the robot went from bending to hinging at the hip with a rigid
spine. That reads as unnatural and is harder to execute on hardware than the split it
replaced.

Left alone, the retargeting already shares the bend. Measured over 240 unconstrained OMOMO
solves at each clip's deepest frame, as the angle from vertical:

    torso 101.5 deg  =  pelvis 80.5 (hip hinge)  +  waist_pitch 25.1 (spine),  waist share 24%

and waist_pitch reaches its 45 deg URDF limit on the deepest clips, so the spine is not
being ignored -- it is doing as much as the joint allows. The cost drove that share to zero.

Upstream never penalised waist pitch either, on any robot: `_manual_cost` there is
`{"19": 0.2, "20": 0.2}` for the g1 alone -- waist YAW and ROLL, which are pure twist and
side-lean and cost nothing to suppress. Pitch is the degree of freedom the task needs.

If a specified share is ever wanted (24% -> 35-40%, with ~45% the ceiling the joint limit
allows), the mechanism is a cost pulling waist_pitch toward a per-frame TARGET rather than
toward zero -- the human's own spine flexion is the natural target, and the demo joints carry
Spine/Chest/Neck even though the 15-row robot mapping has no spine row. `Q_diag` cannot
express a target, so that needs a term of its own.
"""

WAIST_PITCH_IDX = "21"   # q_a slot -- see the MANUAL_LB comment block in config_types/robot.py
ROOT_Z_IDX = "2"
ELBOW_IDX = ("27", "34")  # left, right

# How far past straight an elbow may go. A real one manages 5-10 deg; 0.05 rad is 2.9.
#
# This corrects a shipped bound rather than adding a preference. `RobotConfig._manual_ub`
# gives hu_d04 `"27": 1.4, "34": 1.4`, the same numbers as the g1 two blocks above -- but
# the two robots' elbows do not share a sign convention. Measured by FK, the angle at
# HU_D04's shoulder-elbow-wrist against elbow angle:
#
#       -140 deg -> 40      -90 -> 90      0 -> 179.8      +80.2 -> 99.8      +90 -> 90
#
# so zero is straight and NEGATIVE is anatomical flexion. An upper bound of +1.4 rad
# therefore does not cap flexion the way it does on the g1; it permits 80 deg of
# hyperextension, and permitting it is enough for the solver to use it. An interaction mesh
# sees joint POSITIONS, and reflecting the elbow through the shoulder-wrist axis puts the
# wrist in nearly the same place -- the classic elbow-flip ambiguity -- so the two branches
# cost almost the same and a per-frame SQP simply keeps whichever one frame 0 landed in.
# Measured: right elbow held in [+23.7, +80.2] deg for all 202 frames of
# s5__cubelarge_pass_1, and left in [+12.6, +80.2] for all 282 of s1__cylindermedium_
# inspect_1 -- entire clips with one arm bent backwards, sitting on the +1.4 bound.
#
# Bounding it away is the fix rather than a cost, because unlike the waist there is no
# task that wants a little of this.
ELBOW_UB = 0.05

SHOULDER_YAW_IDX = ("26", "33")  # left, right -- verified: these are also the qpos indices
SHOULDER_YAW_COST = 0.05

# Shoulder yaw spins the upper arm about its own long axis, and the interaction mesh maps
# three points per arm -- `shoulder_roll_link`, `elbow_link`, `hand_contact`. The first sits
# BEFORE this joint in the chain, so yaw cannot move it at all; the other two lie close to
# the axis it turns about, the more so the straighter the elbow. Measured on
# s5__cubelarge_pass_1 as the summed |d(mapped point)/d(joint)| in cm per rad, median over
# the clip:
#
#       shoulder_pitch 75.80    shoulder_roll 76.11    elbow 27.26    shoulder_yaw 5.01
#
# 15x less visible than either neighbour, which is the same null-space disease `_manual_cost`
# in config_types/robot.py documents for ankle roll and the wrists, and it ends the same way:
# right shoulder yaw sat within 1 deg of its 195 deg limit on 50% of that clip's frames.
#
# What that looks like is NOT an illegal elbow angle -- the elbow reads a perfectly legal
# -9.3 to +2.9 deg -- it is an arm rotated most of a half-turn at the shoulder, so the elbow
# ends up with nowhere to point. Signed offset of the elbow from the shoulder-wrist chord
# along the torso's forward axis, median (negative = elbow behind the arm, anatomical):
#
#       every other clip measured   -6.9 to -13.9 cm       this one   -1.7 cm
#
# i.e. the elbow is flattened into the shoulder-wrist plane. Fixing the elbow's own bound
# made this worse rather than better, and consistently so: a straight elbow puts the wrist
# nearer the yaw axis, which is what took yaw's sensitivity from 25.62 down to 5.01. One
# defect was hiding the other.
#
# A cost rather than a bound, unlike the elbow, because this joint does carry real signal
# (5 cm/rad is small, not zero) and reaching across the body genuinely uses it. Being
# quadratic in the absolute angle it is negligible near neutral -- 0.014 at 30 deg -- and
# comparable to the entire mesh objective out at 195 deg, which is exactly the shape wanted.
# Concentration says the same thing: over 90 deg on 42-48% of frames for the two clips that
# drift and 0% for the other twelve, so this is a defect to damp, not a range in use.

# Defaults, so every caller asking for "the constrained robot" gets the same robot.
WAIST_COST = 0.0        # withdrawn -- see the module docstring

# Withdrawn for the same reason as the waist cost, and the two turned out to be the same
# defect: a bound that looks like it limits how far the robot bends actually only says where
# the pelvis may be, and the lean goes somewhere else.
#
# Measured on the six OMOMO clips whose UNCONSTRAINED pelvis minimum is deepest (28-47 cm),
# waist cost off in both arms, medians at each clip's deepest frame:
#
#                   pelvis z min   torso lean   waist   waist share   knee max
#     floor 0.75        75.0 cm       118.1      44.8       38%        111.3
#     no floor          45.7 cm        97.5      28.4       30%        136.1
#
# Held off the floor, the robot cannot squat, so it reaches the box by folding over it: 20.6
# deg more torso lean, and the waist pinned at its own 45 deg URDF limit on 4 of the 6 clips.
# Released, it squats the way the subject did, the knees take it (111 -> 136 deg) and the
# torso comes back up. Sole penetration is -0.50 cm either way, so nothing was traded for it.
#
# The bound was never the right shape for the goal. "Do not hunch" is a statement about the
# TORSO's world attitude; `root z` is the pelvis's height, and those come apart exactly in
# the deep-squat case the bound was written for. If a limit on hunching is wanted, measure
# the torso.
#
# Watch the knee if this ever comes back: unbounded squats reach the 148 deg knee limit and
# sit on it for 3-8% of frames on the two deepest clips. That is the joint the squat is
# actually spending, and it is nearly out of room.
ROOT_FLOOR = None

# Dead as long as ROOT_FLOOR is None, and dead anyway now that the >= 80 cm object filter in
# build_task_subsets.py removes every chair from the subsets. Kept because it records why a
# blanket pelvis floor cannot work: sitting down puts the pelvis near 26 cm by definition, so
# the bound does not produce a politer motion there, it produces an infeasible QP.
NO_ROOT_FLOOR = {"whitechair", "woodchair", "chair"}


def gentle_robot_config(waist_cost=WAIST_COST, waist_ceiling=None, root_floor=ROOT_FLOOR,
                        object_name=None):
    """hu_d04's own manual bounds, plus a torso-pitch pull and a pelvis-height floor.

    `RobotConfig.MANUAL_LB/UB/COST` REPLACE the whole dict when overridden -- see
    `_manual_lb` in config_types/robot.py, which returns `self.manual_lb` outright with no
    merge -- so the defaults are read first and extended. Passing a bare {"21": ...} would
    silently drop the shipped ankle-roll and wrist regularisers, and those exist because
    without them the solver parks those joints on their limits (ankle roll was measured
    sitting on its bound 84% of a sequence).

    Why the waist gets a cost rather than a hard ceiling: a bound is what the joints that
    already carry a MANUAL_COST entry were suffering from. A cost expresses "prefer
    upright" and leaves the solver room to bend when the task actually needs it -- which,
    for reaching an object on the floor, it does.
    """
    from config_types.robot import RobotConfig

    base = RobotConfig(robot_type="hu_d04")
    lb, ub, cost = dict(base.MANUAL_LB), dict(base.MANUAL_UB), dict(base.MANUAL_COST)
    for i in ELBOW_IDX:
        ub[i] = ELBOW_UB       # not optional, and not a style choice -- see ELBOW_UB
    for i in SHOULDER_YAW_IDX:
        cost[i] = SHOULDER_YAW_COST      # null-space damping -- see SHOULDER_YAW_COST
    if waist_cost:
        cost[WAIST_PITCH_IDX] = waist_cost
    if waist_ceiling is not None:
        ub[WAIST_PITCH_IDX] = waist_ceiling
    if root_floor is not None and object_name not in NO_ROOT_FLOOR:
        lb[ROOT_Z_IDX] = root_floor
    return RobotConfig(robot_type="hu_d04", manual_lb=lb, manual_ub=ub, manual_cost=cost)
