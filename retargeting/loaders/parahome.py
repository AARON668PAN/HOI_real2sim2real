"""ParaHome -> unified loader contract, via its SMPL-X fit (NOT the Xsens rig).

ParaHome ships both a 73-joint Xsens skeleton and a SMPL-X fit of the same
capture. The Xsens route is rejected on measured foot geometry: jBallFoot is a
metatarsal joint centre with a median height of 10 cm, and chasing it put the
robot on tiptoe (+7..18 deg ankle) or on its heels (-30..-43) depending on the
mapping row. The SMPL-X L_Foot is toe surface and matches the robot's
foot_contact_tip (+13.1/-6.2 cm off the ankle vs the robot's +15.4/-6.3).

Height from the MESH extent, same reason as the GRAB loader. Windowed by
design: a ParaHome sequence is a median-151 s household recording of which a
carry segment is ~5 s; whole-sequence solving is 25x wasted QP.
"""
import os
import pickle

import numpy as np

_HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = os.path.join(_HOID, "data/raw/parahome")
SMPLX_MODELS = os.path.join(_HOID, "data/raw/smplx_models")


def load(seq_id, obj, robot_height, window=(0, 10 ** 9)):
    """`seq_id` like "s1", `obj` like "book" -> dict (see loaders/__init__)."""
    import torch
    import smplx
    from scipy.spatial.transform import Rotation as R

    pose = pickle.load(open(f"{BASE}/smplx_seq/{seq_id}/smplx_pose.pkl", "rb"))
    par = pickle.load(open(f"{BASE}/smplx_seq/{seq_id}/smplx_params.pkl", "rb"))
    ot = pickle.load(open(f"{BASE}/seq/{seq_id}/object_transformations.pkl", "rb"))

    a, b = window
    b = min(b, pose["body_pose"].shape[0] - 1, max(ot))
    T = list(range(a, b + 1))
    m = smplx.create(SMPLX_MODELS, model_type="smplx", gender=str(par["gender"]),
                     use_pca=False, flat_hand_mean=True,
                     num_betas=par["beta"].shape[1], batch_size=len(T))
    with torch.no_grad():
        out = m(betas=par["beta"].float().repeat(len(T), 1),
                body_pose=pose["body_pose"][T].float(),
                global_orient=pose["global_orient"][T].float(),
                transl=pose["transl"][T].float())
        J = out.joints.numpy()[:, :22]
        V = out.vertices.numpy()
    height = float(np.median(V[:, :, 2].max(axis=1) - V[:, :, 2].min(axis=1)))

    M = np.array([ot[t][f"{obj}_base"] for t in T])
    quat = R.from_matrix(M[:, :3, :3]).as_quat(scalar_first=True)
    obj_pose = np.concatenate([quat, M[:, :3, 3]], axis=1)
    return {
        "human_joints": J.astype(np.float64),
        "demo_joints": "smplx",
        "obj_pose": obj_pose.astype(np.float64),
        "object": obj,
        "scale": robot_height / height,
        "fps": 30.0,
    }
