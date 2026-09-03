"""OMOMO (InterMimic .pt) -> unified loader contract.

The .pt rows carry a flat feature vector; human joints live at [162:162+156]
in InterMimic's SMPLH_DEMO_JOINTS order (52 joints -- wrists at 17/36, fingers
18:33 / 37:52), the object pose at [318:325] as [x,y,z, qx,qy,qz,qw]. Scale
comes from the shipped per-subject height table (real statures, not estimates).
"""
import os
import pickle

import numpy as np

_HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(_HOID, "data/raw/omomo")
HEIGHTS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "resources/omomo_subject_heights.pkl")


def load(seq_id, robot_height, data_dir=DATA):
    """`seq_id` like "sub10_largebox_000" -> dict (see loaders/__init__)."""
    import torch
    pt = os.path.join(data_dir, f"{seq_id}.pt")
    raw = torch.load(pt, map_location="cpu").detach().numpy()
    human_joints = raw[:, 162:162 + 52 * 3].reshape(-1, 52, 3)
    obj = raw[:, 318:325][:, [6, 3, 4, 5, 0, 1, 2]]     # -> [qw,qx,qy,qz, x,y,z]
    sub = seq_id.split("_")[0]
    height = pickle.load(open(HEIGHTS, "rb"))[sub]
    return {
        "human_joints": human_joints.astype(np.float64),
        "demo_joints": "smplh",
        "obj_pose": obj.astype(np.float64),
        "object": seq_id.split("_")[1],
        "scale": robot_height / float(height),
        "fps": 30.0,
    }
