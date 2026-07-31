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
    """Tolerance for Z floor pinning constraints."""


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
