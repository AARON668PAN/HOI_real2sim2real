"""Retargeter settings: object height, foot policy, and SQP knobs.

Constraint stack (what is allowed to fight what). The Laplacian is a *soft*
object-frame shape match. Everything below is world-frame and hard. Do not
stack two hard bounds on the same axis of the same body.

  Laplacian          object frame, soft. Raising the object asks the whole
                     robot -- feet included -- to rise with it.
  object rest z      robot-side only. Demo mesh stays on the recorded pose.
                     `ObjectHeightConfig.z_min` is a floor under rest z, not
                     a lift amount. Tabletop already above it is left alone.
  object rotation    off by default. Do not rewrite the recorded pose;
                     drop clips that lean / slip / tumble in the hands
                     before the solve. `tilt_max` is an optional world-lean
                     cap if you really must warp a leftover clip.
  foot z floor       one-sided, every frame (`z >= z_floor`).
  foot z ceiling     one-sided, only when the object was *vertically* raised.
                     Source is human toe height after preprocess, not a
                     constant. A constant (3 cm / 5 cm / 10 cm) is a magnet:
                     stance saturates it. Horizontal object offsets must not
                     install a ceiling -- a step needs a foot higher than the
                     un-shifted clip had it.
  foot xy stick      tip of the sole only, on stance frames. Stance is SMPL-H
                     L_Toe / R_Toe XY speed after preprocess, not robot
                     contact. Heel/center still get floor/ceiling; three XY
                     boxes on a rigid sole chatter the ankle.
  joint limits / object non-penetration / (optional) torso lean
  contact IK         after the full SQP trajectory, arm-only, contact-gated.
                     Wrist position only by default. Not in the SQP loop:
                     IK q as the next-frame warm start drives the hand into
                     the object and the hard pen / foot-stick QP dies.

`FootConfig` / `ObjectHeightConfig` / `ObjectRotationConfig` are policy.
`FootLockConfig` is what the SQP actually reads (floor + optional ceiling
arrays). Pipeline materializes the latter after preprocess; do not rebuild
this recipe in a draft script.
"""

from __future__ import annotations

from dataclasses import dataclass, field


# Same number as mesh_utils.OBJECT_Z_MIN. Policy lives here; the warp lives there.
DEFAULT_OBJECT_Z_MIN = 0.40


@dataclass(frozen=True)
class ObjectHeightConfig:
    """Robot-side object rest height. The demo Laplacian stays on the recorded pose."""

    z_min: float | None = DEFAULT_OBJECT_Z_MIN
    """Metres. Floor under rest z after retargeting. None skips the warp.

    OMOMO largebox rests at ~19 cm (its own half-height). HU_D04 cannot squat
    to that pickup; 40 cm is the lowest rest the robot can reach. An object
    already at or above this (GRAB / ParaHome tabletop) is left alone.
    """

    blend: float = 0.7
    """Metres. Warp fades out this far above rest so a carry is not raised further."""


@dataclass(frozen=True)
class ObjectRotationConfig:
    """Robot-side object orientation. The demo Laplacian keeps the recorded quat."""

    tilt_max: float | None = None
    """Degrees. Optional world-lean cap. None = recorded orientation (default)."""


@dataclass(frozen=True)
class FootConfig:
    """World-frame foot policy. Arrays are filled by `pipeline.prepare_scene`."""

    floor: bool = True
    """One-sided world-z lower bound on every sole contact body, every frame."""

    z_floor: float = 0.0
    floor_tol: float = 5e-3
    """Slack on the floor bound (metres)."""

    stick: bool = True
    """XY anti-skate on stance. Phase from SMPL toe speed, not robot contact."""

    stick_tol: float = 1e-3
    """XY box half-width (metres) away from a flag flip."""

    stick_ramp: int = 8
    """Frames over which the XY box widens around a stance-flag flip. 0 = off.

    The flag is boolean, so without a ramp two constraints appear or vanish
    between one frame and the next. The per-frame SQP has a single trust
    region and absorbs that as a jump.
    """

    stick_release: float = 0.05
    """XY half-width (metres) at the flip itself when `stick_ramp` is on."""

    stick_on: tuple[str, ...] = ("tip",)
    """Which sole frames get the XY box. Heel/center still get floor/ceiling.

    Pinning heel+center+tip on a rigid sole is what chatters ankle roll.
    """

    ceiling: str = "human"
    """Foot z upper bound when the object was vertically raised.

    "human" -- per-foot, per-frame from scaled SMPL toe z:
        U[t] = max(toe_z[t] - stance_baseline, 0) + ceiling_margin
    "off"   -- never. Use only when the object is not raised (or for a
    two-pass experiment that installs a nominal ceiling itself).
    """

    ceiling_margin: float = 0.005
    """Metres added on top of the human toe band."""

    ankle_roll_smooth: float = 1.0
    """QP smoothness on ankle_roll joints. 0 keeps the default 0.2.

    Ankle roll is a null-space direction of the mesh (a point has no
    orientation). 0.2 lets it chatter against the XY stick; 1.0 damps it
    inside the QP so the floor still holds.
    """

    def to_lock(self, ceiling: dict[str, tuple[float, ...]] | None = None) -> FootLockConfig:
        """Materialize the SQP-facing z bounds. `ceiling` is the per-link arrays."""
        return FootLockConfig(
            enable=self.floor,
            z_floor=self.z_floor,
            tolerance=self.floor_tol,
            ceiling=ceiling,
        )


@dataclass(frozen=True)
class FootLockConfig:
    """SQP-facing one-sided world-z bounds on the sole contact bodies.

    Policy (`floor`, `ceiling="human"`, margins) lives on `FootConfig`. This
    object is what the solver stores after `prepare_scene` fills the arrays.
    """

    enable: bool = True
    """Whether to apply the floor (and optional ceiling) Z bounds."""

    z_floor: float = 0.0
    """Floor height for the one-sided lower bound on every frame."""

    tolerance: float = 5e-3
    """Slack on the one-sided floor bound."""

    ceiling: dict[str, tuple[float, ...]] | None = None
    """Per-foot-link, per-frame upper bound (metres) on that contact frame's world z.

    One-sided, so it is never in tension with the floor bound below it and cannot
    flatten a step: it says how high a foot may go, not where it must be.

    It exists because the interaction mesh is in the object's frame. Moving the
    object up by h asks the whole robot -- feet included -- to move up by h,
    and every other constraint is either one-sided downward or acts on xy.
    Nothing then forbids the robot from floating.

    Only use it for a VERTICAL displacement. A horizontal object offset requires
    the robot to step across; a step needs a foot higher than this bound allows.
    """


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
    """Solver knobs plus the scene policy (`object_height`, `foot`).

    `pipeline.build_retargeter_kwargs_from_config` maps this onto the SQP.
    `pipeline.prepare_scene` applies object height, tilt cap, foot ceiling,
    and stance flags after preprocess. Draft scripts should not reimplement
    that recipe.
    """

    object_height: ObjectHeightConfig = field(default_factory=ObjectHeightConfig)
    """Robot-side rest height. Coupled to `foot.ceiling` when a vertical raise happens."""

    object_rotation: ObjectRotationConfig = field(default_factory=ObjectRotationConfig)
    """Optional world-lean cap. Default is recorded orientation; filter clips instead."""

    foot: FootConfig = field(default_factory=FootConfig)
    """World-frame foot policy (floor, XY stick, optional z ceiling)."""

    q_a_init_idx: int = -7
    """Index in robot's configuration where optimization variables start.
    -7: starts from floating base, -3: starts from translation of floating base,
    0: starts from actuated DOF, 12: starts from waist, 15: starts from left shoulder"""

    activate_joint_limits: bool = True
    """Whether to enforce joint limits during retargeting."""

    activate_obj_non_penetration: bool = True
    """Whether to enforce object non-penetration constraints."""

    penetration_tolerance: float = 0.001
    """Tolerance for penetration when enforcing non-penetration constraints."""

    torso_lean_max: float | None = None
    """Radians. Ceiling on the torso's tilt from vertical. None = off.

    This exists because the two obvious ways of limiting how far the robot folds over both
    failed, and failed the same way -- see the module docstring of configs/limits.py.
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

    hand_contact_ik: bool = True
    """After the full SQP trajectory, arm-only IK onto the human wrist in the
    object's frame. The Laplacian has no absolute hand target; this is the
    contact correspondence, not a QP cost. Off during SQP so the next frame
    does not warm-start from a hand already inside the object mesh."""

    contact_ik_threshold: float = 0.15
    """Metres. IK a hand only while the human wrist is this close to the object
    samples. 0 disables the gate and IK's every frame."""

    hand_ik_snap: bool = False
    """Snap the hand IK target from the human wrist onto the object's AABB
    surface (object-frame projection). The GRAB/ParaHome small-object fix:
    demos hold those in the fingers, so the raw wrist target floats ~10 cm off
    the surface. Position-only; leave palm/pen off with it for now. Keep False
    for OMOMO -- large objects are wrist-held and already contact-tight."""

    hand_ik_snap_margin: float = 0.0
    """Metres pushed back out along the outward normal after the snap
    (palm-thickness allowance)."""

    hand_ik_palm: bool = False
    """Align the palm plane to the object. Off: AABB nearest-face flips at
    corners and the wrist chatters. HU_D04 has no finger joints anyway."""

    hand_ik_w_palm: float = 0.05
    """Weight on (1 − n·n*)². Position (metres²) stays the primary term."""

    hand_ik_pen: bool = False
    """One-sided: the wrist_roll collision mesh may not go through the object.
    No extra clearance — that would magnetize the hand off the surface."""

    hand_ik_w_pen: float = 80.0
    """Weight on max(0, margin − signed_distance)²."""

    hand_ik_pen_margin: float = 0.002
    """Metres. Allowed overlap before the penalty starts."""
