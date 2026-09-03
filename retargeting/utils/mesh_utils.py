"""
Utility functions for the kinematic retargeting system.
"""

from __future__ import annotations

import os
import pickle
import re
from pathlib import Path

import numpy as np
try:
    import smplx  # type: ignore
except ImportError:
    smplx = None  # only load_smpl_motion needs it
import torch
import trimesh
try:
    from jinja2 import Template
except ImportError:
    Template = None  # only needed for scaled-URDF rendering (augmentation)
from scipy.spatial import Delaunay  # type: ignore[import-untyped]
from scipy.spatial.transform import Rotation as R  # type: ignore[import-untyped]  # noqa: N817


def load_intermimic_data(file_path):
    """
    Load and preprocess InterMimic data.

    Args:
        file_path (str): Path to the .pt file.

    Returns:
        tuple: (human_joints, object_poses) - processed data.
    """
    intermimic_data = torch.load(file_path, map_location="cpu").detach().numpy()
    human_joints = intermimic_data[:, 162 : 162 + 52 * 3].reshape(-1, 52, 3)
    # Reorder quaternion from [qx, qy, qz, qw] to [qw, qx, qy, qz]
    object_poses = intermimic_data[:, 318:325][:, [6, 3, 4, 5, 0, 1, 2]]
    return human_joints, object_poses


def calculate_scale_factor(task_name, robot_height):
    """Calculate scale factor based on human height."""
    with open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "resources/omomo_subject_heights.pkl"), "rb") as f:
        height_dict = pickle.load(f)
    sub_name = task_name.split("_")[0]
    human_height = height_dict[sub_name]
    return robot_height / human_height


def find_grip_point(obj_mesh, human_joints, object_poses, demo_joints, contact_threshold=0.15):
    """Where a human hand actually grips this object, in the object's own raw local
    (canonical mesh) frame -- unscaled, since it is meant to be sampled from `obj_mesh`
    directly, before smpl_scale is applied.

    Checks both wrists per frame (whichever is closer that frame; a sequence can start
    with one hand and never touch with the other) against the object's own mesh surface,
    not just its origin -- some of these objects (a 1.7 m floor lamp) are large enough
    that origin-distance would badly misjudge contact. Returns the median local-frame
    position over frames within `contact_threshold`, or None if no frame ever gets that
    close (a completely non-contact sequence, or a threshold that's too tight for this
    particular clip).
    """
    from scipy.spatial import cKDTree  # local import: only this function needs it

    if "L_Wrist" not in demo_joints or "R_Wrist" not in demo_joints:
        return None
    lw, rw = demo_joints.index("L_Wrist"), demo_joints.index("R_Wrist")
    tree = cKDTree(np.asarray(obj_mesh.vertices))

    candidates = []
    for t in range(len(human_joints)):
        quat, trans = object_poses[t, 0:4], object_poses[t, 4:7]
        for idx in (lw, rw):
            local = transform_points_world_to_local(quat, trans, human_joints[t, idx:idx + 1])[0]
            dist, _ = tree.query(local)
            if dist < contact_threshold:
                candidates.append(local)
    if not candidates:
        return None
    return np.median(np.asarray(candidates), axis=0)


# Robot cannot fold to a floor pickup. OMOMO largebox rests at ~19 cm (its own
# half-height); HU_D04's waist/knee limits make that a squat. The policy number
# is ObjectHeightConfig.z_min (same default). This constant is the warp helper's
# fallback -- callers should pass the config value.
OBJECT_Z_MIN = 0.40

FOOT_CONTACT_BODIES = tuple(
    f"{s}_foot_contact_{p}"
    for s in ("left", "right")
    for p in ("heel", "center", "tip")
)


def warp_object_z(object_poses, lift, blend=0.7, skip_above=None):
    """Height-gated z offset on object poses in [qw, qx, qy, qz, x, y, z] order.

    offset(t) = lift * clip(1 - (z(t) - z_rest) / blend, 0, 1)

    Resting object gets the full lift (it sits on an implied pedestal). Once it
    is `blend` above rest the offset is zero, so a carry is not raised further.
    Requires lift < blend so the warped trajectory stays monotone.

    Returns (warped, z_rest, offset). offset is all zeros when skip_above fires.
    """
    if lift < 0:
        raise ValueError(f"lift must be >= 0, got {lift}")
    z = np.asarray(object_poses[:, -1], dtype=float)
    z_rest = float(np.percentile(z, 5))
    if lift <= 1e-9 or (skip_above is not None and z_rest >= skip_above):
        return object_poses.copy(), z_rest, np.zeros(len(z))
    if lift >= blend:
        raise ValueError(f"lift ({lift}) must be < blend ({blend})")
    offset = lift * np.clip(1.0 - (z - z_rest) / blend, 0.0, 1.0)
    out = object_poses.copy()
    out[:, -1] = z + offset
    return out, z_rest, offset


def ensure_object_z_min(object_poses, z_min=OBJECT_Z_MIN, blend=0.7):
    """Raise a floor-resting object so rest z is at least `z_min`.

    lift = max(0, z_min - z_rest). Returns (warped, z_rest, lift, offset).
    """
    z_rest = float(np.percentile(np.asarray(object_poses[:, -1], dtype=float), 5))
    lift = max(0.0, float(z_min) - z_rest)
    if lift <= 1e-9:
        return object_poses.copy(), z_rest, 0.0, np.zeros(len(object_poses))
    blend = max(float(blend), lift + 0.05)
    out, z_rest, offset = warp_object_z(object_poses, lift, blend, skip_above=None)
    return out, z_rest, lift, offset


def _quat_hemisphere(q):
    """Flip signs so successive quaternions stay in the same hemisphere."""
    out = np.asarray(q, dtype=float).copy()
    for i in range(1, len(out)):
        if float(np.dot(out[i], out[i - 1])) < 0.0:
            out[i] *= -1.0
    return out


def _rest_rotation(object_poses):
    """Mean orientation of the lowest-z frames (object sitting)."""
    q = _quat_hemisphere(np.asarray(object_poses[:, :4], dtype=float))
    z = np.asarray(object_poses[:, -1], dtype=float)
    rest = np.where(z <= float(np.percentile(z, 20)) + 1e-9)[0]
    if rest.size < 1:
        rest = np.arange(min(5, len(q)))
    q_rest = R.from_quat(q[rest], scalar_first=True).mean().as_quat(scalar_first=True)
    if float(np.dot(q_rest, q[int(rest[0])])) < 0.0:
        q_rest = -q_rest
    return R.from_quat(q_rest, scalar_first=True)


def _swing_twist(object_poses):
    """R = swing * twist * R_rest. Twist is signed yaw about world +Z."""
    poses = np.asarray(object_poses, dtype=float)
    q = _quat_hemisphere(poses[:, :4])
    R_rest = _rest_rotation(poses)
    R_delta = R.from_quat(q, scalar_first=True) * R_rest.inv()
    qd = R_delta.as_quat(scalar_first=True)
    tw = np.stack([qd[:, 0], np.zeros(len(qd)), np.zeros(len(qd)), qd[:, 3]], axis=1)
    n = np.linalg.norm(tw, axis=1, keepdims=True)
    ident = n[:, 0] < 1e-8
    n = np.maximum(n, 1e-12)
    tw = tw / n
    tw[ident] = np.array([1.0, 0.0, 0.0, 0.0])
    R_twist = R.from_quat(tw, scalar_first=True)
    R_swing = R_delta * R_twist.inv()
    yaw = np.unwrap(2.0 * np.arctan2(tw[:, 3], tw[:, 0]))
    return R_rest, R_swing, R_twist, R_swing.magnitude(), yaw


def object_tilt_deg(object_poses):
    """Per-frame lean of the rest-up axis from world +Z, in degrees."""
    return np.degrees(_swing_twist(object_poses)[3])


def object_yaw_deg(object_poses):
    """Signed yaw about world +Z relative to rest, unwrapped, in degrees."""
    return np.degrees(_swing_twist(object_poses)[4])


def dampen_object_tilt(object_poses, tilt_max_deg=5.0):
    """Clamp world-frame lean (pitch/roll). Recorded yaw is kept.

    Demo Laplacian / contact IK keep the recorded quat so the grip stays
    on the same local faces. Same split as the rest-height warp.
    """
    poses = np.asarray(object_poses, dtype=float)
    if tilt_max_deg is None:
        return poses.copy()
    cap = np.radians(float(tilt_max_deg))
    if cap < 0.0:
        raise ValueError(f"tilt_max_deg must be >= 0, got {tilt_max_deg}")
    R_rest, R_swing, R_twist, tilt, _yaw = _swing_twist(poses)
    scale = np.ones(len(tilt))
    over = tilt > cap + 1e-9
    scale[over] = cap / np.maximum(tilt[over], 1e-12)
    R_swing = R.from_rotvec(R_swing.as_rotvec() * scale[:, None])
    out = poses.copy()
    out[:, :4] = _quat_hemisphere((R_swing * R_twist * R_rest).as_quat(scalar_first=True))
    return out


def foot_ceiling_from_nominal(model, q_nominal, margin=0.005, names=FOOT_CONTACT_BODIES):
    """Per-contact-body, per-frame foot z ceiling = un-lifted solve + margin.

    A constant ceiling (e.g. 10 cm) lets the mesh park every sole on that
    number: the object-frame match wants the whole robot to rise with the
    box, the floor bound only stops penetration, and the solver saturates
    the upper bound. The un-lifted motion's own foot heights keep stance
    on the ground and still let through whatever step it already took.
    """
    import mujoco

    d = mujoco.MjData(model)
    ids = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in names}
    z = {n: [] for n in names}
    for t in range(len(q_nominal)):
        d.qpos[:] = q_nominal[t]
        mujoco.mj_forward(model, d)
        for n, b in ids.items():
            z[n].append(float(d.xpos[b][2]) + margin)
    return {n: tuple(v) for n, v in z.items()}


def foot_ceiling_from_human(
    human_joints,
    demo_joints,
    toe_names,
    margin=0.005,
    names=FOOT_CONTACT_BODIES,
    stance_percentile=5.0,
):
    """One-pass foot z ceiling from already-scaled human toe heights.

    After preprocess the toes sit on the floor; leftover z is that foot's lift.
    A constant ceiling is a magnet (stance saturates it). Per frame, per side:

        U[t] = max(toe_z[t] - stance_baseline, 0) + margin

    `stance_baseline` is the per-foot `stance_percentile` of toe z so a 1 cm
    residual plant does not become a 1 cm hover. Do not put a floor on U
    (e.g. max(..., 0.03)) -- that recreates the magnet. Human joints are
    already smpl_scale'd; do not scale again.

    Heel/center/tip share the band: SMPL has one toe joint, not three sole
    frames. Heel-off taller than the toe lift is clipped; that is the gap
    versus copying a nominal robot solve.
    """
    names = tuple(names)
    ceil = {}
    for toe in toe_names:
        idx = list(demo_joints).index(toe)
        z = np.asarray(human_joints[:, idx, 2], dtype=float)
        baseline = float(np.percentile(z, stance_percentile))
        band = np.maximum(z - baseline, 0.0) + float(margin)
        tl = toe.lower()
        if tl.startswith("l") or "left" in tl:
            side = "left"
        elif tl.startswith("r") or "right" in tl:
            side = "right"
        else:
            raise ValueError(f"cannot map toe name {toe!r} to left/right")
        for p in ("heel", "center", "tip"):
            key = f"{side}_foot_contact_{p}"
            if key in names:
                ceil[key] = tuple(float(x) for x in band)
    missing = [n for n in names if n not in ceil]
    if missing:
        raise ValueError(f"foot_ceiling_from_human missing {missing}")
    return ceil


def wrist_contact_mask(human_joints, object_poses, demo_joints, obj_pts_local, threshold=0.15):
    """Per-frame, per-hand: wrist within `threshold` of the object samples.

    `object_poses` is [qw, qx, qy, qz, x, y, z]. Returns dict L_Wrist/R_Wrist -> [T] bool.
    """
    from scipy.spatial import cKDTree

    out = {}
    tree = cKDTree(np.asarray(obj_pts_local))
    T = len(human_joints)
    for key in ("L_Wrist", "R_Wrist"):
        if key not in demo_joints:
            continue
        idx = demo_joints.index(key)
        flags = np.zeros(T, dtype=bool)
        for t in range(T):
            local = transform_points_world_to_local(
                object_poses[t, 0:4], object_poses[t, 4:7], human_joints[t, idx : idx + 1]
            )[0]
            dist, _ = tree.query(local)
            flags[t] = dist < threshold
        out[key] = flags
    return out


def load_object_data(
    object_file,
    smpl_scale=0.714,
    bounding_box_oriented=False,
    sample_count=50,
    seed=42,
    surface_weights=None,
    use_face_normals=False,
):
    """
    Loads an object mesh and samples points from its surface.

    Args:
        object_file (str): Path to the object mesh file.
        smpl_scale (float): Scale factor for SMPL compatibility.
        bounding_box_oriented (bool): Whether to use oriented bounding box vertices.
        sample_count (int): Number of points to sample from the surface.
        seed (int): Random seed for sampling.
        surface_weights: Weight function for sampling. If use_face_normals=True,
                        should take (face_normal, face_center) as arguments.
        use_face_normals (bool): Whether to use face-normal-based sampling.

    Returns:
        tuple: (points, points_scaled) - original and scaled point arrays.

    Note: grip-focused sampling (extra points drawn with a Gaussian weight around where
    the hand actually grips) was implemented here and removed. Sample density near the
    grip was never the reason the hand missed its target -- rendering the points showed
    the grip region already well covered, raising the total 300 -> 6000 moved the
    hand-to-object distance under 1 cm, and adding 100 grip-focused points moved it
    11.60 -> 11.48 cm. scripts/postprocess_ik.py addresses the real cause instead
    (11.66 -> 0.0005 cm). find_grip_point above is kept: it is a useful primitive and
    scripts/render_samples.py still visualises this.
    """
    print("Loading and sampling object mesh...")
    obj_mesh = trimesh.load(object_file, force="mesh")

    if bounding_box_oriented:
        points = obj_mesh.bounding_box_oriented.vertices
    elif surface_weights is not None:
        if use_face_normals:
            # Use face-normal-based weighted sampling
            points = weighted_surface_sampling_by_face_normal(obj_mesh, sample_count, surface_weights, seed)
        else:
            # Use center-based weighted sampling
            points = weighted_surface_sampling(obj_mesh, sample_count, surface_weights, seed)
    else:
        points, _ = trimesh.sample.sample_surface_even(obj_mesh, sample_count, seed=seed)

    points = np.array(points)
    points_scaled = points * smpl_scale
    return points, points_scaled


def weighted_surface_sampling(mesh, sample_count, weight_func, seed=42):
    """
    Sample points from mesh surface with custom weighting.

    Args:
        mesh: Trimesh object
        sample_count: Number of points to sample
        weight_func: Function that takes (x,y,z) and returns weight
        seed: Random seed

    Returns:
        np.ndarray: Sampled points
    """
    np.random.seed(seed)

    faces = mesh.faces
    vertices = mesh.vertices

    face_areas = []
    face_centers = []

    for face in faces:
        v1, v2, v3 = vertices[face]
        area = 0.5 * np.linalg.norm(np.cross(v2 - v1, v3 - v1))
        face_areas.append(area)

        center = (v1 + v2 + v3) / 3.0
        face_centers.append(center)

    face_areas = np.array(face_areas)
    face_centers = np.array(face_centers)

    weights = np.array([weight_func(center) for center in face_centers])
    weighted_areas = face_areas * weights

    total_weighted_area = np.sum(weighted_areas)
    face_probs = weighted_areas / total_weighted_area

    sampled_face_indices = np.random.choice(len(faces), size=sample_count, p=face_probs)

    sampled_points = []
    for face_idx in sampled_face_indices:
        face = faces[face_idx]
        v1, v2, v3 = vertices[face]

        r1, r2 = np.random.random(2)
        if r1 + r2 > 1:
            r1, r2 = 1 - r1, 1 - r2

        point = v1 + r1 * (v2 - v1) + r2 * (v3 - v1)
        sampled_points.append(point)

    return np.array(sampled_points)


def weighted_surface_sampling_by_face_normal(mesh, sample_count, weight_func, seed=42):
    """
    Sample points from mesh surface with weighting based on face normals.

    Args:
        mesh: Trimesh object
        sample_count: Number of points to sample
        weight_func: Function that takes face_normal and face_center and returns weight
        seed: Random seed

    Returns:
        np.ndarray: Sampled points
    """
    np.random.seed(seed)

    faces = mesh.faces
    vertices = mesh.vertices

    face_areas = []
    face_centers = []
    face_normals = []

    for face in faces:
        v1, v2, v3 = vertices[face]
        area = 0.5 * np.linalg.norm(np.cross(v2 - v1, v3 - v1))
        face_areas.append(area)

        center = (v1 + v2 + v3) / 3.0
        face_centers.append(center)

        normal = np.cross(v2 - v1, v3 - v1)
        normal = normal / np.linalg.norm(normal)
        face_normals.append(normal)

    face_areas = np.array(face_areas)
    face_centers = np.array(face_centers)
    face_normals = np.array(face_normals)

    weights = np.array([weight_func(normal, center) for normal, center in zip(face_normals, face_centers)])
    weighted_areas = face_areas * weights

    total_weighted_area = np.sum(weighted_areas)
    face_probs = weighted_areas / total_weighted_area

    sampled_face_indices = np.random.choice(len(faces), size=sample_count, p=face_probs)

    sampled_points = []
    for face_idx in sampled_face_indices:
        face = faces[face_idx]
        v1, v2, v3 = vertices[face]

        r1, r2 = np.random.random(2)
        if r1 + r2 > 1:
            r1, r2 = 1 - r1, 1 - r2

        point = v1 + r1 * (v2 - v1) + r2 * (v3 - v1)
        sampled_points.append(point)

    return np.array(sampled_points)


def preprocess_motion_data(
    human_joints,
    retargeter,
    foot_names,
    scale=0.714,
    mat_height=0.1,
    object_poses=None,
):
    """
    Preprocess human joints and object poses for retargeting.

    Args:
        human_joints (np.ndarray): Human joint positions.
        object_poses (np.ndarray): Object poses.
        retargeter: Retargeting object with smplh_joint2idx attribute.
        scale (float): Scaling factor.
        normalize_height (bool): Whether to normalize human joint heights.

    Returns:
        tuple: (human_joints_scaled, object_poses_scaled, object_moving_frame_idx).
    """
    # Normalize human joint heights
    toe_indices = [
        retargeter.demo_joints.index(foot_names[0]),
        retargeter.demo_joints.index(foot_names[1]),
    ]
    z_min = human_joints[:, toe_indices, 2].min()
    if z_min >= mat_height:
        # On a mat.
        z_min -= mat_height
    human_joints[:, :, 2] -= z_min

    # Scale human joints
    human_joints = human_joints * scale

    if object_poses is not None:
        object_poses[:, -3:-1] = object_poses[:, -3:-1] * scale
        object_z0 = object_poses[0, -1]
        dz_scale = (object_poses[:, -1] - object_z0) * scale
        object_poses[:, -1] = object_z0 + dz_scale

        object_moving_frame_idx = extract_object_first_moving_frame(object_poses)

        return human_joints, object_poses, object_moving_frame_idx

    return human_joints


def extract_object_first_moving_frame(object_poses, vel_threshold=0.0025):
    """Extract the first frame where the object starts moving."""
    object_vel = np.diff(object_poses, axis=0)
    object_vel_norm = np.linalg.norm(object_vel, axis=1)
    return np.argmax(object_vel_norm > vel_threshold)


def extract_foot_sticking_sequence(smpl_joints, demo_joints, foot_names, smpl_contact_threshold_relative=0.01):
    """
    Extract contact sequence from SMPL joint data.

    Args:
        smpl_joints (np.ndarray): SMPL joint positions.
        smplh_joint2idx (dict): Mapping from joint names to indices.
        smpl_contact_threshold_relative (float): The foot is in the air if z is
        larger than z_min + smpl_contact_threshold_relative.

    Returns:
        list: List of contact dictionaries for each frame.
    """
    z_L_min = smpl_joints[:, demo_joints.index(foot_names[0]), 2].min()
    z_R_min = smpl_joints[:, demo_joints.index(foot_names[1]), 2].min()

    return [
        {
            foot_names[0]: smpl_joints_i[demo_joints.index(foot_names[0]), 2]
            <= z_L_min + smpl_contact_threshold_relative,
            foot_names[1]: smpl_joints_i[demo_joints.index(foot_names[1]), 2]
            <= z_R_min + smpl_contact_threshold_relative,
        }
        for smpl_joints_i in smpl_joints
    ]


def augment_object_poses(
    object_poses,
    object_moving_frame_idx,
    human_initial_root,
    local_translation=None,
    rotation_initial=0,
    translation_tau=50,
    rotation_tau=25,
):
    """
    Augment object poses with translation and rotation.

    Args:
        object_poses (np.ndarray): Original object poses array.
        object_moving_frame_idx (int): Index of first moving frame.
        human_initial_root (np.ndarray): Initial human root position.
        local_translation (np.ndarray): Translation vector in human frame.
        rotation_initial (float): Initial rotation angle.

    Returns:
        np.ndarray: Augmented object poses.
    """

    if local_translation is None:
        local_translation = np.array([0, 0, 0])

    N = len(object_poses)
    object_poses_augmented = object_poses.copy()

    if (local_translation != 0).any():
        world_translation, _ = transform_from_human_to_world(human_initial_root, object_poses[0], local_translation)
        object_poses_augmented[:object_moving_frame_idx, -3:] += world_translation
        object_poses_augmented[object_moving_frame_idx:, -3:] += (
            world_translation
            * np.exp(
                (object_moving_frame_idx - np.arange(object_moving_frame_idx, len(object_poses))) / translation_tau
            )[:, None]
        )

    if rotation_initial != 0:
        rotation_list = np.zeros(N)
        rotation_list[:] = rotation_initial
        rotation_list[object_moving_frame_idx:] = rotation_initial * np.exp(
            (object_moving_frame_idx - np.arange(object_moving_frame_idx, N)) / rotation_tau
        )
        # LOCAL FIX: scipy used to read a 1-D `angles` against a single-axis `seq` as N
        # rotations about that axis. The Cython rewrite validates angles.shape[-1]
        # against the number of axes instead, so a length-N array now reads as N axes:
        #   ValueError: Expected last dimension of `angles` to match number of sequence
        #   axes specified, got 124.
        # (N, 1) is unambiguous on both. Same class of breakage as the torch semantics
        # change recorded in docs/rtx5090.md -- the code did not change, the
        # library's reading of it did.
        rotation = R.from_euler("z", rotation_list[:, None])
        object_quat = R.from_quat(object_poses[:, :4], scalar_first=True)
        object_quat_rotated = (rotation * object_quat).as_quat(scalar_first=True)
        object_poses_augmented[:, :4] = object_quat_rotated

    return object_poses_augmented


def transform_from_human_to_world(human_initial_root, object_initial_pose, local_translation):
    """
    Transform translation into a world frame coordinate system.

    Human frame definition:
    - Origin: human_initial_root
    - X-axis: Vector from human_initial_root[:2] to object_initial_pose[:2]
    - Z-axis: Pointing upwards [0, 0, 1]
    - Y-axis: Cross product of Z and X (right-handed coordinate system)

    Args:
        human_initial_root (np.ndarray): Human joint positions with shape (3).
        object_initial_pose (np.ndarray): Object poses with shape (7) [x, y, z, qw, qx, qy, qz].
        local_translation (np.ndarray): Local translation with shape (3).

    Returns:
        tuple: (world_translation, quaternion) - transformed translation and rotation.
    """
    human_to_object_2d = object_initial_pose[-3:-1] - human_initial_root[:2]
    x_axis_2d = human_to_object_2d / np.linalg.norm(human_to_object_2d)
    x_axis = np.array([x_axis_2d[0], x_axis_2d[1], 0.0])
    z_axis = np.array([0.0, 0.0, 1.0])
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)

    rotation_matrix = np.column_stack([x_axis, y_axis, z_axis])
    quat = R.from_matrix(rotation_matrix).as_quat(scalar_first=True)
    return rotation_matrix @ local_translation, quat


def transform_points_world_to_local(quat, trans, points_world):
    """
    Transform points from world frame to local frame.

    Args:
        quat (np.ndarray): Object quaternion [qw, qx, qy, qz] (scalar-last format).
        trans (np.ndarray): Object translation [x, y, z] in world frame.
        points_world (np.ndarray): Points in world frame, shape (N, 3).

    Returns:
        np.ndarray: Points in local frame, shape (N, 3).
    """
    transform_matrix = trimesh.transformations.quaternion_matrix(quat)
    transform_matrix[:3, 3] = trans
    inverse_transform_matrix = np.linalg.inv(transform_matrix)

    hom_points = np.hstack([points_world, np.ones((points_world.shape[0], 1))])
    transformed_points_hom = (inverse_transform_matrix @ hom_points.T).T
    return transformed_points_hom[:, :3]


def create_interaction_mesh(vertices: np.ndarray):
    """
    Creates a tetrahedral mesh from human and object points using Delaunay triangulation.

    Args:
        vertices (np.ndarray): (num_vertices, 3) array.

    Returns:
        tuple: (vertices, tetrahedra) - combined points and generated tetrahedra.
    """
    tri = Delaunay(vertices)
    return vertices, tri.simplices


def transform_points_local_to_world(quat, trans, points_local):
    """Transform points from local frame to world frame."""
    transform_matrix = trimesh.transformations.quaternion_matrix(quat)
    transform_matrix[:3, 3] = trans
    hom_points = np.hstack([points_local, np.ones((points_local.shape[0], 1))])
    transformed_points_hom = (transform_matrix @ hom_points.T).T
    return transformed_points_hom[:, :3]


def get_adjacency_list(tetrahedra, num_vertices):
    """Creates an adjacency list from the tetrahedra."""
    adj = [set() for _ in range(num_vertices)]
    for tet in tetrahedra:
        for i in range(4):
            for j in range(i + 1, 4):
                u, v = tet[i], tet[j]
                adj[u].add(v)
                adj[v].add(u)
    return [list(s) for s in adj]


def calculate_laplacian_coordinates(vertices, adj_list, epsilon=1e-6, uniform_weight=True):
    """
    Calculates the Laplacian coordinates for each vertex in the mesh.

    Args:
        vertices (np.ndarray): (N, 3) array of vertex positions.
        adj_list (list of lists): Adjacency list for the mesh.
        epsilon (float): Small value to prevent division by zero.
        uniform_weight (bool): Whether to use uniform weights.

    Returns:
        np.ndarray: (N, 3) array of Laplacian coordinates.
    """
    laplacian = np.zeros_like(vertices)

    for i in range(len(vertices)):
        neighbors_indices = adj_list[i]
        if len(neighbors_indices) > 0:
            vi = vertices[i]
            neighbor_positions = vertices[neighbors_indices]
            distances = np.linalg.norm(vi - neighbor_positions, axis=1)

            if uniform_weight:
                weights = np.ones_like(distances)
            else:
                weights = 1.0 / (1.5 * distances + epsilon)

            sum_of_weights = np.sum(weights)
            weighted_sum_of_neighbors = np.sum(weights[:, np.newaxis] * neighbor_positions, axis=0)
            center_of_neighbors = weighted_sum_of_neighbors / sum_of_weights
            laplacian[i] = vi - center_of_neighbors

    return laplacian


def calculate_laplacian_matrix(vertices, adj_list, epsilon=1e-6, uniform_weight=True):
    """
    Calculates the Laplacian matrix for the mesh with optional weight schemes.

    Args:
        vertices (np.ndarray): (N, 3) array of vertex positions.
        adj_list (list of lists): Adjacency list for the mesh.
        epsilon (float): Small value to prevent division by zero.
        uniform_weight (bool): If True, use uniform weights; if False, use distance-based weights.

    Returns:
        np.ndarray: (N, N) Laplacian matrix.
    """
    N = len(vertices)
    laplacian_matrix = np.zeros((N, N))

    for i in range(N):
        neighbors_indices = adj_list[i]
        if len(neighbors_indices) > 0:
            if uniform_weight:
                weights = np.ones(len(neighbors_indices)) / len(neighbors_indices)
            else:
                vi = vertices[i]
                neighbor_positions = vertices[neighbors_indices]
                distances = np.linalg.norm(vi - neighbor_positions, axis=1)
                weights = 1.0 / (distances + epsilon)
                sum_weights = np.sum(weights)
                weights = weights / sum_weights

            laplacian_matrix[i, i] = 1.0

            for j, neighbor_idx in enumerate(neighbors_indices):
                laplacian_matrix[i, neighbor_idx] = -weights[j]

    return laplacian_matrix


def find_standing_pose(q: np.ndarray):
    """Find standing pose from current configuration q."""
    q_standing = np.copy(q)
    # rpy_vector = RollPitchYaw(Quaternion(q[:4])).vector()
    # standing_quat = RollPitchYaw(0, 0, rpy_vector[2]).ToQuaternion()
    # quat = standing_quat.wxyz()
    # if np.dot(quat, q[:4]) < 0:
    #     quat = -quat
    # q_standing[:4] = quat
    # q_standing[6] = 0.76  # slightly shorter than the height of G1 pelvis due to bending
    # q_standing[7 : 7 + 29] = Q_A_STANDING
    q_standing[19:22] = 0.0
    return q_standing


def load_smpl_motion(model_path, motion_file):
    """
    Loads SMPL model and motion data, then computes joint positions.

    Args:
        model_path (str): Path to the SMPL model directory.
        motion_file (str): Path to the .npz motion file (AMASS format).

    Returns:
        numpy.ndarray: A (num_frames, num_joints, 3) array of 3D joint positions.
        smplx.SMPL: The loaded SMPL model object.
    """
    print("Loading SMPL model and motion...")
    model = smplx.SMPL(model_path=model_path, gender="neutral", ext="pkl").to("cpu")
    motion_data = np.load(motion_file)

    num_frames = motion_data["poses"].shape[0]
    body_pose = torch.from_numpy(motion_data["poses"][:, 3:]).float()
    global_orient = torch.from_numpy(motion_data["poses"][:, :3]).float()
    betas = torch.from_numpy(motion_data["betas"][:1, :]).float().repeat(num_frames, 1)
    trans = torch.from_numpy(motion_data["trans"]).float()

    output = model(betas=betas, body_pose=body_pose, global_orient=global_orient, transl=trans)
    return output.joints.detach().numpy(), model


def create_top_surface_weight_function(up_direction=None, angle_threshold=30):
    """
    Create a weight function that prioritizes top-facing surfaces.

    Args:
        up_direction: Vector pointing upward (default: [0, 0, 1])
        angle_threshold: Maximum angle in degrees from up_direction to be considered "top"

    Returns:
        Function that takes (face_normal, face_center) and returns weight
    """
    if up_direction is None:
        up_direction = np.array([0, 0, 1])
    else:
        up_direction = up_direction / np.linalg.norm(up_direction)
    cos_threshold = np.cos(np.radians(angle_threshold))

    def top_surface_weight(face_normal, face_center):
        cos_angle = np.dot(face_normal, up_direction)

        if cos_angle >= cos_threshold:
            if face_center[2] >= 0.9:
                return 20.0
            return 1.0
        if cos_angle >= 0:
            return 1.0
        return 0.1

    return top_surface_weight


def scale_points_in_object_axes_frame(points, scale_factors, object_axes):
    """Scale points in the object axes frame."""
    return (points @ object_axes.T * scale_factors) @ object_axes


def create_scaled_object_mesh_and_urdf(
    scale_factors, object_vertices, object_faces, object_axes, object_urdf, save_dir="generated_objects/"
):
    """
    Create a scaled object mesh and URDF file.

    Args:
        scale_factors (tuple): Scale factors for x, y, z dimensions.
        save_dir (str): Directory to save the files.

    Returns:
        str: Path to the created URDF file.
    """
    object_file_name = f"largebox_scaled_{scale_factors[0]}_{scale_factors[1]}_{scale_factors[2]}"
    scaled_vertices = scale_points_in_object_axes_frame(object_vertices, scale_factors, object_axes)
    mesh = trimesh.Trimesh(vertices=scaled_vertices, faces=object_faces)

    mesh_subdir = f"{save_dir}/meshes"
    os.makedirs(mesh_subdir, exist_ok=True)

    mesh_file_name = f"{mesh_subdir}/{object_file_name}.obj"
    if not Path(mesh_file_name).exists():
        mesh.export(mesh_file_name)

    urdf_file_name = f"{save_dir}/{object_file_name}.urdf"
    if not Path(urdf_file_name).exists():
        with open(object_urdf) as f:
            template = Template(f.read(), autoescape=True)
        rendered_urdf = template.render(scale_x=scale_factors[0], scale_y=scale_factors[1], scale_z=scale_factors[2])
        with open(urdf_file_name, "w") as f:
            f.write(rendered_urdf)

    return urdf_file_name


def create_scaled_multi_boxes_urdf(
    urdf_path: str,
    new_scale: tuple,
    output_path: str | None = None,
):
    """Read multi_boxes.urdf and generate scaled version."""
    if output_path is None:
        sx, sy, sz = new_scale
        output_path = urdf_path.replace(".urdf", f"_scaled_{sx:.2f}_{sy:.2f}_{sz:.2f}.urdf")

    if Path(output_path).exists():
        return output_path

    with open(urdf_path) as f:
        content = f.read()

    pattern = r'scale="[^"]*"'
    replacement = f'scale="{new_scale[0]} {new_scale[1]} {new_scale[2]}"'
    content = re.sub(pattern, replacement, content)

    with open(output_path, "w") as f:
        f.write(content)

    return output_path


def create_scaled_multi_boxes_xml(
    xml_path: str,
    new_scale: tuple,
    output_path: str | None = None,
):
    """Read multi_boxes.urdf and generate scaled version."""
    if output_path is None:
        sx, sy, sz = new_scale
        output_path = xml_path.replace(".xml", f"_scaled_{sx:.2f}_{sy:.2f}_{sz:.2f}.xml")

    with open(xml_path) as f:
        content = f.read()

    pattern = r'scale="[^"]*"'
    replacement = f'scale="{new_scale[0]} {new_scale[1]} {new_scale[2]}"'
    content = re.sub(pattern, replacement, content)

    with open(output_path, "w") as f:
        f.write(content)

    return output_path


def create_new_scene_xml_file(
    ori_scene_xml_path: str,
    new_scale: tuple,
    new_object_asset_xml_path: str,
    output_path: str | None = None,
):
    if output_path is None:
        sx, sy, sz = new_scale
        output_path = ori_scene_xml_path.replace(".xml", f"_scaled_{sx:.2f}_{sy:.2f}_{sz:.2f}.xml")

    with open(ori_scene_xml_path) as f:
        content = f.read()

    new_asset = new_object_asset_xml_path.split("/")[-1]
    pattern = r'file="box_assets\.xml"'
    replacement = f'file="{new_asset}"'
    content = re.sub(pattern, replacement, content)

    with open(output_path, "w") as f:
        f.write(content)

    return output_path


def extract_foot_sticking_sequence_velocity(smpl_joints, demo_joints, foot_names, velocity_threshold=0.01):
    """
    Extract contact sequence from SMPL joint data based on x,y velocity of toe joints.

    Args:
        smpl_joints (np.ndarray): SMPL joint positions of shape (T, N, 3).
        demo_joints (list): List of joint names.
        foot_names (list): List of foot joint names [left_foot, right_foot].
        velocity_threshold (float): Threshold for xy velocity to determine contact.

    Returns:
        list: List of contact dictionaries for each frame.
    """

    left_toe_idx = demo_joints.index(foot_names[0])
    right_toe_idx = demo_joints.index(foot_names[1])

    # Check xy velocities
    left_toe_positions = smpl_joints[:, left_toe_idx, :2]
    right_toe_positions = smpl_joints[:, right_toe_idx, :2]

    left_toe_velocity = np.linalg.norm(np.diff(left_toe_positions, axis=0), axis=1)
    right_toe_velocity = np.linalg.norm(np.diff(right_toe_positions, axis=0), axis=1)

    left_toe_velocity = np.concatenate([[velocity_threshold + 1], left_toe_velocity])
    right_toe_velocity = np.concatenate([[velocity_threshold + 1], right_toe_velocity])

    return [
        {"L_Toe": left_toe_velocity[i] <= velocity_threshold, "R_Toe": right_toe_velocity[i] <= velocity_threshold}
        for i in range(len(smpl_joints))
    ]


def rescale_limbs_to_robot(human_joints, demo_joints, robot_mjcf, joint_map, foot_names=("L_Toe", "R_Toe")):
    """Rebuild the human's limb lengths to the robot's, feet kept on the floor.

    `smpl_scale = robot_height / human_height` aligns total stature and nothing else, so
    it leaves the *proportions* wrong whenever a robot is not shaped like a person.
    HU_D04's leg measures 85.2 cm against the 71.8 cm of the human it tracks -- 13.5 cm
    of excess -- where the G1's is only 1.6-3.4 cm off, which is why the same pipeline
    behaves so differently on the two. The excess has to go somewhere, and it surfaces as
    the pelvis riding 2.5 cm high on some sequences, the feet 3.7 cm into the floor on
    others, and ankle roll pinned to its limit.

    This rewrites each limb chain to the robot's own segment lengths, keeping every bone
    direction from the capture, then lifts the whole skeleton so the lowest toe returns
    to where it started. Feet stay on the floor and the pelvis rises by the excess, which
    puts the hands higher above a floor-standing object than the human's were -- exactly
    the situation a taller person is in, and something the interaction-mesh term is meant
    to resolve by bending more.

    Opt-in via R2SR_SEGMENT_SCALE=1; the default path is untouched.
    """
    import mujoco

    m = mujoco.MjModel.from_xml_path(robot_mjcf)
    d = mujoco.MjData(m)
    d.qpos[:] = 0
    if m.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE:
        d.qpos[3] = 1.0
    mujoco.mj_forward(m, d)

    def body_pos(name):
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            raise ValueError(f"{name} not in {robot_mjcf}")
        return d.xpos[bid].copy()

    # Chains as (parent human joint, child human joint) walked root-outwards.
    chains = [
        [("Pelvis", "L_Hip"), ("L_Hip", "L_Knee"), ("L_Knee", "L_Ankle"), ("L_Ankle", "L_Toe")],
        [("Pelvis", "R_Hip"), ("R_Hip", "R_Knee"), ("R_Knee", "R_Ankle"), ("R_Ankle", "R_Toe")],
        [("Pelvis", "L_Shoulder"), ("L_Shoulder", "L_Elbow"), ("L_Elbow", "L_Wrist")],
        [("Pelvis", "R_Shoulder"), ("R_Shoulder", "R_Elbow"), ("R_Elbow", "R_Wrist")],
    ]

    out = human_joints.copy()
    idx = {n: demo_joints.index(n) for n in demo_joints}
    for chain in chains:
        for parent, child in chain:
            if parent not in joint_map or child not in joint_map:
                continue
            target = np.linalg.norm(body_pos(joint_map[parent]) - body_pos(joint_map[child]))
            v = out[:, idx[child]] - out[:, idx[parent]]
            n = np.linalg.norm(v, axis=-1, keepdims=True)
            shift = v * (target / np.maximum(n, 1e-9)) - v
            # Everything distal to this bone rides along, so the chain stays connected.
            distal = [c for _, c in chain[chain.index((parent, child)):]]
            for name in distal:
                out[:, idx[name]] += shift

    before = min(human_joints[:, idx[f], 2].min() for f in foot_names)
    after = min(out[:, idx[f], 2].min() for f in foot_names)
    out[:, :, 2] += before - after
    return out


def transform_y_up_to_z_up(points):
    """
    Transform points from y-up to z-up coordinate system.

    Transformation:
    - Y-axis (up) becomes Z-axis (up)
    - Z-axis (forward) becomes Y-axis (forward)
    - X-axis (right) stays X-axis (right)

    Args:
        points (np.ndarray): Points with shape (..., 3) where last dimension is [x, y, z]

    Returns:
        np.ndarray: Transformed points with shape (..., 3) where last dimension is [x, y, z]
    """
    # Create transformation matrix
    # [x, y, z] -> [x, z, y]
    transform_matrix = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]])

    # Apply transformation
    if points.ndim == 1:
        return transform_matrix @ points
    if points.ndim == 2:
        return (transform_matrix @ points.T).T
    if points.ndim == 3:
        original_shape = points.shape
        points_reshaped = points.reshape(-1, 3)
        transformed = (transform_matrix @ points_reshaped.T).T
        return transformed.reshape(original_shape)
    raise ValueError(f"Unsupported number of dimensions: {points.ndim}")


def estimate_human_orientation(human_joints, joint_names, frame_idx=0):
    """
    Estimate the human's global orientation quaternion based on joint positions.

    This function estimates the human's orientation by looking at the direction
    from the pelvis (Hips) to the spine/chest, and the direction from left to right hip.

    Args:
        human_joints (np.ndarray): Human joint positions with shape (frames, joints, 3)
        joint_names (list): List of joint names corresponding to the joint positions
        frame_idx (int): Frame index to estimate orientation from (default: 0)

    Returns:
        np.ndarray: Quaternion [w, x, y, z] representing the human's global orientation
    """
    # For LAFAN
    if "Hips" in joint_names:
        hips_idx = joint_names.index("Hips")
        spine_idx = joint_names.index("Spine")
        left_hip_idx = joint_names.index("LeftUpLeg")
        right_hip_idx = joint_names.index("RightUpLeg")
    else:
        # For SMPLH (OMOMO_new)
        hips_idx = joint_names.index("Pelvis")
        spine_idx = joint_names.index("Spine")
        left_hip_idx = joint_names.index("L_Hip")
        right_hip_idx = joint_names.index("R_Hip")

    hips_pos = human_joints[frame_idx, hips_idx]
    spine_pos = human_joints[frame_idx, spine_idx]
    left_hip_pos = human_joints[frame_idx, left_hip_idx]
    right_hip_pos = human_joints[frame_idx, right_hip_idx]

    # Calculate forward direction (from hips to spine)
    forward_vec = hips_pos - spine_pos
    forward_vec[2] = 0  # Project to horizontal plane (ignore vertical component)
    if np.linalg.norm(forward_vec) > 1e-6:
        forward_vec = forward_vec / np.linalg.norm(forward_vec)
    else:
        # If spine is directly above hips, use a default forward direction
        forward_vec = np.array([0, 1, 0])

    # Calculate right direction (from left hip to right hip)
    left_vec = left_hip_pos - right_hip_pos
    left_vec[2] = 0  # Project to horizontal plane
    if np.linalg.norm(left_vec) > 1e-6:
        left_vec = left_vec / np.linalg.norm(left_vec)
    else:
        # If hips are aligned vertically, use a default right direction
        left_vec = np.array([1, 0, 0])

    # Ensure left_vec is perpendicular to forward_vec
    left_vec = left_vec - np.dot(left_vec, forward_vec) * forward_vec
    if np.linalg.norm(left_vec) > 1e-6:
        left_vec = left_vec / np.linalg.norm(left_vec)
    else:
        # Fallback if vectors are parallel
        left_vec = np.array([1, 0, 0])

    # Calculate up direction (cross product to ensure orthogonality)
    up_vec = np.cross(forward_vec, left_vec)
    up_vec = up_vec / np.linalg.norm(up_vec)
    forward_vec = np.cross(left_vec, up_vec)
    forward_vec = forward_vec / np.linalg.norm(forward_vec)

    rotation_matrix = np.column_stack([forward_vec, left_vec, up_vec])
    assert np.linalg.det(rotation_matrix) > 0
    rotation = R.from_matrix(rotation_matrix)
    return rotation.as_quat(scalar_first=True)
