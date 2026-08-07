"""Configuration types for retargeter settings."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FootLockConfig:
    """Configuration for explicit frame-range based foot locking constraints."""

    enable: bool = False
    """Whether to enforce explicit frame-range based foot locking constraints."""

    windows: dict[str, list[tuple[int, int] | tuple[int, int, float]]] | None = None
    """Per-foot inclusive frame windows for locking.
    Each window is (start, end) or (start, end, z_floor).
    If z_floor is given per-window, it overrides the global z_floor for that window.
    Example: {"L_Toe": [(30, 60, 0.15)], "R_Toe": [(10, 20), (80, 95, 0.30)]}"""

    z_floor: float = 0.0
    """Default floor height used by Z pinning constraints (overridden by per-window z)."""

    tolerance: float = 5e-3
    """Tolerance for the one-sided Z floor bound applied outside any window."""

    clearance: dict[str, tuple[float, ...]] | None = None
    """Per-foot-link, per-frame LOWER bound (metres) on that contact frame's world z.

    The mirror of `ceiling`, and the other half of saying what a foot may do rather than
    which human joint it should imitate. Raised above zero on a swing frame it forbids
    dragging; left at zero it is just the floor.

    Retargeting matches the robot's foot to a human's, and the two are not the same object:
    every `foot_contact_*` frame here is a point on the sole, while a mocap foot joint is a
    centre of rotation inside the ankle. Trying to reconcile them by choosing a better
    correspondence produced a robot on tiptoe with one choice and on its heels with the
    other. Constraining the foot directly sidesteps the question -- these bounds are hard
    and the shape match is soft, so the foot does what it is told and the residual is
    absorbed by the leg."""

    ceiling: dict[str, tuple[float, ...]] | None = None
    """Per-foot-link, per-frame upper bound (metres) on that contact frame's world z.

    One-sided, so unlike `windows` it is never in tension with the floor bound below it and
    cannot flatten a step: it says how high a foot may go, not where it must be.

    It exists for object augmentation. The interaction mesh is built in the object's frame,
    so moving the object up by h asks the whole robot -- feet included -- to move up by h,
    and every other constraint here is either one-sided downward (non-penetration) or acts
    on xy (foot sticking). Nothing forbids the robot from floating, and it does: raising a
    box by 30 cm on sub3_largebox_017 put the pelvis at 114.7 cm and the feet 30 cm off the
    ground. Feeding this the original solve's own per-frame foot heights plus a small margin
    says "you may not lift a foot any higher than the un-augmented motion did", which kills
    the float while leaving the step it actually took untouched.

    Only use it for a VERTICAL displacement. Being satisfied by the nominal pose makes it
    harmless when the augmentation does not change where the robot must stand, and useless
    otherwise: a horizontal object offset requires the robot to step across, a step needs a
    foot higher than the nominal had it at that frame, and this bound forbids it. Measured on
    sub8_suitcase_019 with a 0.2 m forward offset, the solve is infeasible with the ceiling
    and clean without it; 6 of 18 augmented solves failed that way before it was gated."""

    window_tolerance: float | None = None
    """Tolerance for the two-sided pin inside a window; falls back to `tolerance`.

    The two want opposite things and sharing one field makes the looser of them set the
    floor's slack. The floor bound wants to be tight -- it is the whole reason the shipped
    config holds sole penetration at the solver tolerance (-0.50 cm) instead of -4.12 cm.
    The window pin has to be loose: it acts on all three contact frames of a foot at once,
    so anything under a couple of cm forbids heel-off and toe-roll and either flattens the
    step or goes infeasible. Measured on sub3_largebox_017 with both at 3 cm, penetration
    came back to -2.91 cm -- the floor bound had simply been given 3 cm of slack."""


@dataclass(frozen=True)
class SelfCollisionConfig:
    """Configuration for self-collision avoidance constraints."""

    enable: bool = False
    """Whether to enforce self-collision constraints."""

    pairs: list[tuple[str, str]] = field(default_factory=list)
    """Body name pairs to check for self-collision.
    Example: [("left_elbow_link", "left_knee_link"), ("left_wrist_yaw_link", "left_knee_link")]"""

    windows: list[tuple[int, int]] | None = None
    """Inclusive frame windows during which self-collision is enforced.
    If None, enforced on all frames.
    Example: [(50, 120)] means only enforce on frames 50..120."""

    tolerance: float = 0.02
    """Minimum distance (meters) to maintain between body pairs."""

@dataclass(frozen=True)
class RetargeterConfig:
    """Configuration for retargeter parameters.

    These parameters control the retargeting optimization process.
    """

    q_a_init_idx: int = -7
    """Index in robot's configuration where optimization variables start.
    -7: starts from floating base, -3: starts from translation of floating base,
    0: starts from actuated DOF, 12: starts from waist, 15: starts from left shoulder"""

    activate_joint_limits: bool = True
    """Whether to enforce joint limits during retargeting."""

    activate_obj_non_penetration: bool = True
    """Whether to enforce object non-penetration constraints."""

    activate_foot_sticking: bool = True
    """Whether to enforce foot sticking constraints."""

    penetration_tolerance: float = 0.001
    """Tolerance for penetration when enforcing non-penetration constraints."""

    foot_sticking_tolerance: float = 1e-3
    """Tolerance for foot sticking constraints in x, y."""

    foot_sticking_ramp: int = 0
    """Frames over which the foot-sticking tolerance relaxes around a flag flip. 0 = off.

    Foot sticking is a hard xy box of +-1 mm that exists on the frames the human's foot is
    flagged planted and does not exist on the others. The flag is boolean, so at every flip
    two constraints appear or vanish between one frame and the next, and a per-frame SQP with
    a single trust region has to absorb that in one step. Measured on sub16_trashcan_000, the
    five largest whole-body second differences in the clip sit exactly on the five flag flips,
    and the object augmentations make it worse because the robot has further to travel:

        original      joint 2nd-diff max 392 mrad     root 2nd-diff max  1.5 cm
        spin +35      505                             4.3
        spin +90      711                            11.1

    With a ramp the box widens toward `foot_sticking_release` as a flip approaches and closes
    again after, so the constraint fades in and out instead of switching."""

    foot_sticking_release: float = 0.05
    """Tolerance (m) at the flip itself, when `foot_sticking_ramp` is on. Wide enough to be
    no constraint at all; the ramp brings it back to `foot_sticking_tolerance`."""

    torso_lean_max: float | None = None
    """Radians. Ceiling on the torso's tilt from vertical. None = off.

    This exists because the two obvious ways of limiting how far the robot folds over both
    failed, and failed the same way -- see the module docstring of scripts/robot_limits.py.
    A cost on `waist_pitch` took the joint to zero and the hip compensated -37 deg; a 0.75 m
    floor under the pelvis raised the pelvis 29 cm and drove torso lean UP 20.6 deg with the
    waist pinned on its 45 deg URDF limit. Both are BOX bounds on one slot of q_a, and the
    lean is a property of several slots at once, so bounding any one of them relocates the
    lean rather than reducing it.

    What this bounds instead is the composed quantity: the world attitude of
    `torso_lean_body`, which sits at the end of the waist chain and therefore carries the
    free joint's own rotation AND all three waist joints. Pelvis and waist land on the same
    side of one inequality, so neither can pay for the other. Which of them gives way is
    left to the solver, and the height of the pelvis is left alone entirely -- squatting is
    not the defect, and forbidding it is what caused the defect last time.

    Measured over 68 clips at each one's deepest frame, torso lean is bimodal: median 18 deg
    for the 57 clips that stay upright, and a separate cluster at 57-80 deg for the 11 that
    fold. 60 deg (1.05 rad) sits in the gap."""

    torso_lean_body: str = "waist_pitch_link"
    """Body whose world attitude `torso_lean_max` bounds. Every frame in this model is z-up
    at qpos0, so the measure is the angle of the body's own +z from world +z, which is
    invariant to which way the robot is facing."""

    torso_lean_rate: float = 0.05
    """Radians per frame. How fast a clip that STARTS over the ceiling is walked back to it.

    The per-frame SQP has a single trust region, so demanding the whole violation be removed
    in one step is how a constraint makes a frame infeasible. Asking for `torso_lean_rate` of
    it instead keeps every step inside the trust region and reaches the ceiling within a few
    frames, which at 30 fps is under a tenth of a second."""

    foot_lock: FootLockConfig = field(default_factory=FootLockConfig)
    """Configuration for explicit frame-range based foot locking."""

    step_size: float = 0.2
    """Trust region for each SQP iteration."""

    visualize: bool = False
    """Whether to visualize the retargeting process."""

    debug: bool = False
    """Whether to enable debug mode."""

    self_collision: SelfCollisionConfig = field(default_factory=SelfCollisionConfig)
    """Configuration for self-collision avoidance."""

    w_nominal_tracking_init: float = 5.0
    """Initial weight for nominal tracking cost."""

    nominal_tracking_tau: float = 1e6
    """Time constant for the nominal tracking cost."""

    w_hand_position: float = 0.0
    """Weight for an absolute position cost pulling each hand's palm point toward the
    human's own palm position in the object's frame. 0 (default) disables it.

    The Laplacian shape-matching term has no absolute target for the arms -- it only
    matches relative structure, anchored locally by whichever object sample points end up
    near each robot vertex. For compact objects that anchor is usually enough. For long,
    thin objects (a floor lamp's pole, a coat stand's frame) area-proportional sampling
    puts almost no points near the actual grip regardless of sample count -- measured on
    floorlamp/clothesstand, a 20x increase in object_sample_count (300 -> 6000) moved the
    hand-to-object distance by under 1 cm while multiplying solve time ~10x. This weight
    is the direct fix for that case."""

    hand_palm_offset: float = 0.082
    """Distance (m) from the mapped hand frame, along the hand link's -z, to the point this
    cost actually matches -- the knuckle/palm region rather than the wrist.

    This robot's description bakes an open hand into `*_wrist_roll_link` (a 26.2 cm mesh)
    while the mapped frame `*_hand_contact` sits only 5.8 cm down it, essentially at the
    wrist. 0.082 puts the point at the mesh's widest cross-section (~8.6 x 5.8 cm, the
    knuckle row) and matches the human's own wrist-to-MCP span of 8-9 cm.

    Why not wrist-to-wrist: a wrist frame lies on the wrist roll axis, so its position is
    nearly invariant to roll and the cost can be satisfied at any palm heading. Measured
    with a wrist-only target, the solver spent 71 deg of roll that turned the palm from 62
    to 72 deg away from facing the object, and the hand surface never got closer. Putting
    the point off the axis couples position to orientation."""
