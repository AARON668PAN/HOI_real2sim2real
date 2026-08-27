"""Library assembly: configs + loader output -> solver kwargs and a PreparedScene.

Not a CLI. Batch drivers live in `scripts/`. Corpus dialects live in `loaders/`.
SQP / IK / mesh helpers live in `utils/`.

`prepare_scene` is the only place object height, tilt cap, foot ceiling, and
stance flags are applied. Callers must not rebuild that recipe.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .configs import MotionDataConfig, RetargeterConfig, RobotConfig
from .configs.retargeter import FootLockConfig
from .loaders import LOADERS
from .utils.mesh_utils import (
    dampen_object_tilt,
    ensure_object_z_min,
    estimate_human_orientation,
    extract_foot_sticking_sequence_velocity,
    foot_ceiling_from_human,
    load_object_data,
    preprocess_motion_data,
    transform_from_human_to_world,
)
from .utils.solver import InteractionMeshRetargeter

logger = logging.getLogger(__name__)
PKG_DIR = os.path.dirname(os.path.abspath(__file__))


def _create_task_constants_raw(
    robot_config: RobotConfig,
    motion_data_config: MotionDataConfig,
    task_config: SimpleNamespace,
    task_type: str,
) -> SimpleNamespace:
    task_constants = SimpleNamespace()
    for attr in dir(robot_config):
        if attr.isupper() and not attr.startswith("_"):
            setattr(task_constants, attr, getattr(robot_config, attr))
    for attr, value in motion_data_config.legacy_constants().items():
        setattr(task_constants, attr, value)

    if task_type == "robot_only":
        obj_name = getattr(task_config, "object_name", None) or "ground"
        task_constants.OBJECT_NAME = obj_name
        task_constants.OBJECT_URDF_FILE = None
        task_constants.OBJECT_MESH_FILE = None
    elif task_type == "object_interaction":
        obj_name = getattr(task_config, "object_name", None) or "largebox"
        task_constants.OBJECT_NAME = obj_name
        task_constants.OBJECT_URDF_FILE = f"models/{obj_name}/{obj_name}.urdf"
        task_constants.OBJECT_MESH_FILE = f"models/{obj_name}/{obj_name}.obj"
        task_constants.OBJECT_URDF_TEMPLATE = f"models/templates/{obj_name}.urdf.jinja"
    else:
        raise ValueError(f"Unknown task type: {task_type}")
    return task_constants


def create_task_constants(robot_config, motion_data_config, task_config, task_type):
    """Upstream namesake, plus: pin relative model paths to this package."""
    c = _create_task_constants_raw(robot_config, motion_data_config, task_config, task_type)
    for a in ("ROBOT_URDF_FILE", "OBJECT_URDF_FILE", "OBJECT_MESH_FILE",
              "OBJECT_URDF_TEMPLATE", "SCENE_XML_FILE"):
        v = getattr(c, a, None)
        if isinstance(v, str) and v and not os.path.isabs(v):
            setattr(c, a, os.path.join(PKG_DIR, v))
    return c


def create_ground_points(
    x_range: tuple[float, float], y_range: tuple[float, float], size: int,
) -> np.ndarray:
    x = np.linspace(x_range[0], x_range[1], size)
    y = np.linspace(y_range[0], y_range[1], size)
    X, Y = np.meshgrid(x, y)
    return np.stack([X.flatten(), Y.flatten(), np.zeros_like(X.flatten())], axis=1)


def setup_object_data(
    task_type: str,
    constants: SimpleNamespace,
    object_dir: Path | None,
    smpl_scale: float,
    task_config: SimpleNamespace,
    augmentation: bool,
    object_scale_augmented: np.ndarray | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
    """Ground samples or object-surface samples + URDF path."""
    del object_dir, augmentation, object_scale_augmented
    logger.info("Setting up object data for task: %s", task_type)
    if task_type == "robot_only":
        rng = task_config.ground_range
        if np.isscalar(rng):
            rng = (-float(rng), float(rng))
        ground_pts = create_ground_points(rng, rng, task_config.ground_size)
        return ground_pts, ground_pts, None
    if task_type == "object_interaction":
        if constants.OBJECT_MESH_FILE is None:
            raise ValueError("OBJECT_MESH_FILE not set for object_interaction task")
        object_local_pts, object_local_pts_demo = load_object_data(
            constants.OBJECT_MESH_FILE, smpl_scale=smpl_scale,
            sample_count=task_config.object_sample_count,
        )
        return object_local_pts, object_local_pts_demo, constants.OBJECT_URDF_FILE
    raise ValueError(f"Unknown task type: {task_type}")


def load_motion_data(
    task_type: str,
    data_format: str,
    data_path: Path,
    task_name: str,
    constants: SimpleNamespace,
    motion_data_config: MotionDataConfig,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Loader dispatcher. Returns (human_joints, object_poses [qwxyz+xyz], scale).

    Dialects stay in `loaders/`. This only picks the loader and unpacks the dict.
    """
    del task_type, motion_data_config
    data_path = Path(data_path)
    if data_format == "smplh":
        d = LOADERS["omomo"](task_name, constants.ROBOT_HEIGHT, data_dir=str(data_path))
    elif data_format in LOADERS:
        d = LOADERS[data_format](task_name, constants.ROBOT_HEIGHT)
    else:
        raise ValueError(
            f"unknown data_format {data_format!r}; add a loader in retargeting/loaders"
        )
    return d["human_joints"], d["obj_pose"], d["scale"]


def _compute_q_init_base(
    task_type: str,
    data_format: str,
    human_joints: np.ndarray,
    object_poses: np.ndarray,
    constants: SimpleNamespace,
    retargeter: InteractionMeshRetargeter | None = None,
) -> np.ndarray:
    """q_init in MuJoCo order: [xyz, qwxyz, zeros(ROBOT_DOF)]."""
    del retargeter
    if task_type == "robot_only" and data_format == "lafan":
        spine_joint_idx = constants.DEMO_JOINTS.index("Spine1")
        human_quat_init = estimate_human_orientation(human_joints, constants.DEMO_JOINTS)
        return np.concatenate(
            [human_joints[0, spine_joint_idx, :3], human_quat_init, np.zeros(constants.ROBOT_DOF)]
        )
    _, human_quat_init = transform_from_human_to_world(
        human_joints[0, 0, :], object_poses[0], np.array([0.0, 0.0, 0.0])
    )
    return np.concatenate(
        [human_joints[0, 0, :3], human_quat_init, np.zeros(constants.ROBOT_DOF)]
    )


def convert_object_poses_to_mujoco_order(object_poses: np.ndarray) -> np.ndarray:
    """[qw, qx, qy, qz, x, y, z] -> MuJoCo [x, y, z, qw, qx, qy, qz]."""
    return object_poses[:, [4, 5, 6, 0, 1, 2, 3]]


def build_retargeter_kwargs_from_config(
    retargeter_config: RetargeterConfig,
    constants: SimpleNamespace,
    object_urdf_path: str | None,
    task_type: str,
) -> dict:
    """Map RetargeterConfig onto InteractionMeshRetargeter kwargs."""
    foot = retargeter_config.foot
    kwargs = {
        "task_constants": constants,
        "object_urdf_path": object_urdf_path,
        "q_a_init_idx": retargeter_config.q_a_init_idx,
        "activate_joint_limits": retargeter_config.activate_joint_limits,
        "activate_obj_non_penetration": retargeter_config.activate_obj_non_penetration,
        "activate_foot_sticking": foot.stick,
        "foot_lock": foot.to_lock(),
        "penetration_tolerance": retargeter_config.penetration_tolerance,
        "foot_sticking_tolerance": foot.stick_tol,
        "foot_sticking_ramp": foot.stick_ramp,
        "foot_sticking_release": foot.stick_release,
        "foot_stick_on": foot.stick_on,
        "ankle_roll_smooth": foot.ankle_roll_smooth,
        "self_collision": retargeter_config.self_collision,
        "step_size": retargeter_config.step_size,
        "visualize": retargeter_config.visualize,
        "debug": retargeter_config.debug,
        "w_nominal_tracking_init": retargeter_config.w_nominal_tracking_init,
        "hand_contact_ik": retargeter_config.hand_contact_ik,
        "contact_ik_threshold": retargeter_config.contact_ik_threshold,
        "hand_ik_snap": retargeter_config.hand_ik_snap,
        "hand_ik_snap_margin": retargeter_config.hand_ik_snap_margin,
        "hand_ik_palm": retargeter_config.hand_ik_palm,
        "hand_ik_w_palm": retargeter_config.hand_ik_w_palm,
        "hand_ik_pen": retargeter_config.hand_ik_pen,
        "hand_ik_w_pen": retargeter_config.hand_ik_w_pen,
        "hand_ik_pen_margin": retargeter_config.hand_ik_pen_margin,
        "torso_lean_max": retargeter_config.torso_lean_max,
        "torso_lean_body": retargeter_config.torso_lean_body,
        "torso_lean_rate": retargeter_config.torso_lean_rate,
    }
    if task_type == "climbing":
        kwargs["nominal_tracking_tau"] = retargeter_config.nominal_tracking_tau
    return kwargs


@dataclass
class PreparedScene:
    """Output of `prepare_scene`: demo vs robot object poses, foot lock, stance flags."""

    human: np.ndarray
    object_poses: np.ndarray
    """Demo object poses in MuJoCo order [x, y, z, qw, qx, qy, qz]. Laplacian source."""

    object_poses_augmented: np.ndarray
    """Robot-side object poses in MuJoCo order (possibly rest-raised / tilt-capped)."""

    object_poses_raw: np.ndarray
    """Demo object poses in [qw, qx, qy, qz, x, y, z] after preprocess. For q_init."""

    foot_sticking: list
    foot_lock: FootLockConfig
    z_rest: float
    lift: float
    ceiling: dict[str, tuple[float, ...]] | None

    def summary(self) -> str:
        rest_cm = self.z_rest * 100.0
        robot_cm = (self.z_rest + self.lift) * 100.0
        line = f"obj {rest_cm:.1f}->{robot_cm:.1f} cm"
        if self.ceiling and "left_foot_contact_tip" in self.ceiling:
            band_l = np.asarray(self.ceiling["left_foot_contact_tip"]) * 100
            band_r = np.asarray(self.ceiling["right_foot_contact_tip"]) * 100
            line += (
                f"  U_L {band_l.min():.2f}/{np.median(band_l):.2f}/{band_l.max():.2f}"
                f"  U_R {band_r.min():.2f}/{np.median(band_r):.2f}/{band_r.max():.2f}"
            )
        elif self.lift > 1e-9:
            line += "  (no foot ceiling)"
        return line


def prepare_scene(
    human_joints: np.ndarray,
    object_poses: np.ndarray,
    retargeter: InteractionMeshRetargeter,
    motion_config: MotionDataConfig,
    retargeter_config: RetargeterConfig,
    *,
    scale: float,
) -> PreparedScene:
    """Preprocess, raise the object, optional tilt cap, foot ceiling, stance flags.

    Object poses in are [qw, qx, qy, qz, x, y, z]. Object poses out are MuJoCo order.
    """
    toe_names = motion_config.toe_names
    human, object_poses, _ = preprocess_motion_data(
        human_joints, retargeter, toe_names, scale=scale, object_poses=object_poses,
    )
    human = np.asarray(human)
    object_poses = np.asarray(object_poses)

    height = retargeter_config.object_height
    z_rest = float(np.percentile(object_poses[:, -1], 5))
    lift = 0.0
    object_robot = object_poses
    if height.z_min is not None:
        object_robot, z_rest, lift, _ = ensure_object_z_min(
            object_poses, z_min=height.z_min, blend=height.blend,
        )

    rotation = retargeter_config.object_rotation
    if rotation.tilt_max is not None:
        object_robot = dampen_object_tilt(object_robot, tilt_max_deg=rotation.tilt_max)

    foot = retargeter_config.foot
    ceiling = None
    if foot.ceiling == "human" and lift > 1e-9:
        ceiling = foot_ceiling_from_human(
            human, retargeter.demo_joints, toe_names, margin=foot.ceiling_margin,
        )
    elif foot.ceiling not in ("human", "off"):
        raise ValueError(f"FootConfig.ceiling must be 'human' or 'off', got {foot.ceiling!r}")

    foot_lock = foot.to_lock(ceiling=ceiling)
    retargeter._init_foot_lock(foot_lock)

    stick = extract_foot_sticking_sequence_velocity(human, retargeter.demo_joints, toe_names)
    stick[0][toe_names[0]] = False
    stick[0][toe_names[1]] = False

    return PreparedScene(
        human=human,
        object_poses=convert_object_poses_to_mujoco_order(object_poses),
        object_poses_augmented=convert_object_poses_to_mujoco_order(object_robot),
        object_poses_raw=object_poses,
        foot_sticking=stick,
        foot_lock=foot_lock,
        z_rest=z_rest,
        lift=lift,
        ceiling=ceiling,
    )
