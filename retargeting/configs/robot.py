"""Configuration types for robot retargeting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, TypedDict

import numpy as np


# Default values per robot type
class RobotDefaults(TypedDict):
    robot_dof: int
    robot_height: float
    object_name: str


_ROBOT_DEFAULTS: dict[str, RobotDefaults] = {
    "g1": {"robot_dof": 29, "robot_height": 1.32, "object_name": "ground"},
    "t1": {"robot_dof": 23, "robot_height": 1.2, "object_name": "ground"},
    # LimX HU_D04. 31 dof = the G1's 29 (legs 6+6, waist 3, arms 7+7, same joint names)
    # plus head yaw/pitch. Height measured off the model's own meshes at zero pose --
    # the same measurement puts the G1 at 1.323, matching its 1.32 entry above.
    "hu_d04": {"robot_dof": 31, "robot_height": 1.613, "object_name": "ground"},
}


def _default_robot_defaults() -> dict[str, RobotDefaults]:
    """Copy robot defaults so each config instance can be customized safely."""
    return {name: defaults.copy() for name, defaults in _ROBOT_DEFAULTS.items()}


def _validate_robot_type(robot_type: str, robot_defaults: Mapping[str, RobotDefaults] | None = None) -> None:
    """Validate that robot_type exists in robot defaults."""
    if robot_defaults is None:
        robot_defaults = _ROBOT_DEFAULTS

    if robot_type not in robot_defaults:
        available = ", ".join(sorted(robot_defaults.keys()))
        raise ValueError(
            f"Invalid robot_type: '{robot_type}'. "
            f"Available robot types: {available}. "
            f"Add your robot to RobotConfig.robot_defaults "
            f"(default defined by _ROBOT_DEFAULTS in config_types/robot.py)"
        )


@dataclass(frozen=True)
class RobotConfig:
    """Unified configuration for all robot constants (G1, T1) using tyro.

    Example usage:
        # From CLI:
        config = tyro.cli(RobotConfig)  # --robot-type g1 --robot-dof 30

        # With defaults:
        config = RobotConfig(robot_type="g1")

        # Access values:
        robot_dof = config.ROBOT_DOF
        robot_height = config.ROBOT_HEIGHT
    """

    # Robot type selector - determines which defaults to use
    # Use str instead of Literal to allow dynamic robot types via _ROBOT_DEFAULTS
    robot_type: str = "g1"
    robot_defaults: dict[str, RobotDefaults] = field(default_factory=_default_robot_defaults)

    def __post_init__(self) -> None:
        """Validate robot_type after initialization."""
        _validate_robot_type(self.robot_type, self.robot_defaults)

    # Robot configuration (optional overrides)
    robot_dof: int | None = None
    robot_height: float | None = None
    robot_name: str | None = None
    robot_urdf_file: str | None = None

    # Joint definitions (optional overrides)
    foot_sticking_links: list[str] | None = None

    # Manual joint limits
    manual_lb: dict[str, float] | None = None
    manual_ub: dict[str, float] | None = None
    manual_cost: dict[str, float] | None = None

    # Nominal tracking indices
    nominal_tracking_indices: np.ndarray | None = None

    # Basic robot properties
    def _robot_dof(self) -> int:
        """Get robot DOF - use override if provided, else use robot_type default."""
        if self.robot_dof is not None:
            return self.robot_dof
        return self.robot_defaults[self.robot_type]["robot_dof"]

    ROBOT_DOF = property(
        _robot_dof,
        doc="Get robot DOF - use override if provided, else use robot_type default.",
    )

    def _robot_height(self) -> float:
        """Get robot height - use override if provided, else use robot_type default."""
        if self.robot_height is not None:
            return self.robot_height
        return self.robot_defaults[self.robot_type]["robot_height"]

    ROBOT_HEIGHT = property(
        _robot_height,
        doc="Get robot height - use override if provided, else use robot_type default.",
    )

    def _robot_name(self) -> str:
        """Get robot name - use override if provided, else compute from robot_type and DOF."""
        if self.robot_name is not None:
            return self.robot_name
        return f"{self.robot_type}_{self.ROBOT_DOF}dof"

    ROBOT_NAME = property(
        _robot_name,
        doc="Get robot name - use override if provided, else compute from robot_type and DOF.",
    )

    def _robot_urdf_file(self) -> str:
        """Get robot URDF file path."""
        if self.robot_urdf_file is not None:
            return self.robot_urdf_file
        return f"models/{self.robot_type}/{self.robot_type}_{self.ROBOT_DOF}dof.urdf"

    ROBOT_URDF_FILE = property(_robot_urdf_file, doc="Get robot URDF file path.")

    def _foot_sticking_links(self) -> list[str]:
        """Get foot sticking links - use override if provided, else use robot_type default."""
        if self.foot_sticking_links is not None:
            return self.foot_sticking_links

        if self.robot_type == "g1":
            return [
                "left_ankle_roll_sphere_1_link",
                "right_ankle_roll_sphere_1_link",
                "left_ankle_roll_sphere_2_link",
                "right_ankle_roll_sphere_2_link",
                "left_ankle_roll_sphere_3_link",
                "right_ankle_roll_sphere_3_link",
                "left_ankle_roll_sphere_4_link",
                "right_ankle_roll_sphere_4_link",
            ]
        if self.robot_type == "t1":
            return [
                "left_foot_sphere_1_link",
                "right_foot_sphere_1_link",
                "left_foot_sphere_2_link",
                "right_foot_sphere_2_link",
                "left_foot_sphere_3_link",
                "right_foot_sphere_3_link",
                "left_foot_sphere_4_link",
                "right_foot_sphere_4_link",
                "left_foot_sphere_5_link",
                "right_foot_sphere_5_link",
            ]
        if self.robot_type == "hu_d04":
            # This robot ships its own contact frames on the sole, so there is no need to
            # bolt on sphere links the way g1 and t1 do: heel, centre and tip per foot.
            # Renamed side-first by scripts/make_hu_d04_models.py -- the solver only
            # applies foot sticking to keys containing "left"/"right".
            return [
                "left_foot_contact_heel",
                "right_foot_contact_heel",
                "left_foot_contact_center",
                "right_foot_contact_center",
                "left_foot_contact_tip",
                "right_foot_contact_tip",
            ]
        raise ValueError(f"Invalid robot type: {self.robot_type}")

    FOOT_STICKING_LINKS = property(
        _foot_sticking_links,
        doc="Get foot sticking links - use override if provided, else use robot_type default.",
    )

    def _manual_lb(self) -> dict[str, float]:
        """Get manual lower bounds."""
        if self.manual_lb is not None:
            return self.manual_lb

        base: dict[str, float] = {"3": -1.0, "4": -1.0, "5": -1.0, "6": -1.0}  # quaternion bounds

        if self.robot_type == "g1":
            base.update(
                {
                    "20": -0.3,  # waist roll
                    "21": -0.1,  # waist pitch
                    "26": -0.1,  # right wrist
                    "27": -0.1,
                    "28": -0.05,
                    "33": -0.1,  # left wrist
                    "34": -0.1,
                    "35": -0.05,
                }
            )

        if self.robot_type == "hu_d04":
            # Legs and waist land on the same slots as the g1; the arms sit two later
            # because head yaw/pitch occupy q_a[22:24].
            base.update(
                {
                    "20": -0.3,  # waist roll
                    "21": -0.1,  # waist pitch
                    # Wrist bounds are matched by AXIS, not by slot. The g1's arm ends
                    # roll -> pitch -> yaw; this robot's ends yaw -> pitch -> roll, so
                    # copying the g1's numbers positionally freezes the wrong joint --
                    # it put the g1's yaw bound (+-0.05, i.e. +-2.9 deg) on wrist ROLL,
                    # which then sat on its limit for 92% of the sequence.
                    #
                    # These are deliberately far narrower (8-31x) than the joint's own
                    # range. I removed them once, on the grounds that they were saturated
                    # 84% of the time -- that was the wrong metric. Saturation against a
                    # narrow bound is not a defect if the bound is what keeps the wrist
                    # smooth, and it is: RMS second difference of the wrist angles on
                    # tripod, clamped vs unbounded vs unbounded-plus-a-hand-cost, is
                    # 39.5 / 77.1 / 150.5 mrad, and wrist roll sweeps 16 / 33 / 48 deg.
                    # The unbounded versions read as a hand shaking on screen.
                    "28": -0.05,  # left wrist yaw   <- g1 "28"
                    "29": -0.1,   # left wrist pitch <- g1 "27"
                    "30": -0.1,   # left wrist roll  <- g1 "26"
                    "35": -0.05,  # right wrist yaw
                    "36": -0.1,   # right wrist pitch
                    "37": -0.1,   # right wrist roll
                    "12": -0.175,  # ankle roll -- see the note in _manual_cost
                    "18": -0.175,
                }
            )

        return base

    MANUAL_LB = property(_manual_lb, doc="Get manual lower bounds.")

    def _manual_ub(self) -> dict[str, float]:
        """Get manual upper bounds."""
        if self.manual_ub is not None:
            return self.manual_ub

        base: dict[str, float] = {"3": 1.0, "4": 1.0, "5": 1.0, "6": 1.0}  # quaternion bounds

        if self.robot_type == "g1":
            base.update(
                {
                    "20": 0.3,  # waist roll
                    "25": 1.4,  # right elbow
                    "26": 0.2,  # right wrist
                    "27": 0.3,
                    "28": 0.05,
                    "32": 1.4,  # elbow
                    "33": 0.2,  # left wrist
                    "34": 0.3,
                    "35": 0.05,
                }
            )

        if self.robot_type == "hu_d04":
            base.update(
                {
                    "20": 0.3,  # waist roll
                    "27": 1.4,  # left elbow
                    "28": 0.05,  # left wrist yaw   -- axis-matched, see _manual_lb
                    "29": 0.3,   # left wrist pitch
                    "30": 0.2,   # left wrist roll
                    "34": 1.4,   # right elbow
                    "35": 0.05,  # right wrist yaw
                    "36": 0.3,   # right wrist pitch
                    "37": 0.2,   # right wrist roll
                    "12": 0.175,  # ankle roll
                    "18": 0.175,
                }
            )

        return base

    MANUAL_UB = property(_manual_ub, doc="Get manual upper bounds.")

    def _manual_cost(self) -> dict[str, float]:
        """Get manual cost weights."""
        if self.manual_cost is not None:
            return self.manual_cost

        if self.robot_type == "g1":
            return {"19": 0.2, "20": 0.2}  # waist yaw, waist roll
        if self.robot_type == "hu_d04":
            # Waist sits at the same q_a slots as the G1's: 7 base + 12 leg joints = 19.
            # Ankle roll (q_a 12/18) is a null-space direction of the interaction-mesh
            # objective: locking it across its whole range moves the total cost by under
            # 5%, so nothing in the formulation asks for a flat sole and the solver lets
            # it drift onto the joint limit. The framework's own regulariser is the fix;
            # the bounds in _manual_lb/_manual_ub then just cap the residual drift.
            #
            # The wrists (28-30 / 35-37) have the same disease, structurally: the mesh
            # carries one vertex per hand and a point has no orientation, so the axis
            # running through it is invisible. Measured |d(vertex)/d(joint)| at the zero
            # pose: wrist yaw 0.00 cm/rad, roll 5.80, pitch 12.30 -- yaw is exactly on the
            # axis. Undamped, the solver parks them on the bounds (right wrist roll sat on
            # its limit 93% of the sequence, which reads as the hand flipped over).
            # A cost pulls them back toward neutral instead; yaw costs nothing at all to
            # centre, since the objective genuinely cannot see it.
            return {
                "19": 0.2, "20": 0.2,   # waist yaw, waist roll
                "12": 0.1, "18": 0.1,   # ankle roll
                "28": 0.1, "29": 0.05, "30": 0.1,   # left wrist yaw / pitch / roll
                "35": 0.1, "36": 0.05, "37": 0.1,   # right wrist yaw / pitch / roll
            }
        return {}

    MANUAL_COST = property(_manual_cost, doc="Get manual cost weights.")

    def _nominal_tracking_indices(self) -> np.ndarray:
        """Get nominal tracking indices."""
        if self.nominal_tracking_indices is not None:
            return self.nominal_tracking_indices

        if self.robot_type == "g1":
            return np.arange(19)
        if self.robot_type == "t1":
            return np.concatenate([np.arange(7), np.arange(11, 23)])
        if self.robot_type == "hu_d04":
            # Same span as the g1: q_a[0:7] floating base + q_a[7:19] both legs. Without
            # this the legs get no nominal-pose term at all and the ankles chatter --
            # measured 20 mrad median second-difference on ankle pitch versus the g1's 7.
            return np.arange(19)
        # Default: return empty array if robot type not defined (nominal tracking not used)
        return np.array([], dtype=int)

    NOMINAL_TRACKING_INDICES = property(
        _nominal_tracking_indices,
        doc="Get nominal tracking indices.",
    )
