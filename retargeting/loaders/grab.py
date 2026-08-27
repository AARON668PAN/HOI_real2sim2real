"""GRAB -> unified loader contract. Decodes SMPL-X from GRAB's params.

The quirks this loader owns (measured, do not simplify away):
  * 120 fps -> 30 (step 4): the solver is a QP per frame, 4x frames buys nothing.
  * height from the decoded MESH extent, not the joints: SMPL-X's Head joint
    sits at the skull base and under-reads stature 13-14%, which flips the
    scale from shrinking the human onto the robot to stretching them onto it.
    Median over frames, so a mid-crouch first frame cannot poison the clip.
  * SMPL-X's first 22 joints are exactly SMPLX_DEMO_JOINTS order -- no permutation.
"""
import os

import numpy as np

_HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GRAB = os.path.join(_HOID, "data/raw/grab/GRAB")
SMPLX_MODELS = os.path.join(_HOID, "data/raw/smplx_models")


def load(seq_id, robot_height, step=4, window=None):
    """`seq_id` like "s1/airplane_pass_1" -> dict (see loaders/__init__).

    `window` is inclusive 30 fps indices after `step` (select_grab output).
    """
    import torch
    import trimesh
    import smplx
    from scipy.spatial.transform import Rotation as R

    sbj, name = seq_id.split("/")
    d = np.load(os.path.join(GRAB, "grab", sbj, f"{name}.npz"), allow_pickle=True)
    p = d["body"].item()["params"]
    T = list(range(0, int(d["n_frames"]), step))
    if window is not None:
        a, b = window
        T = T[a:b + 1]
        if not T:
            raise ValueError(f"{seq_id}: empty window {window}")
    vt = trimesh.load(os.path.join(GRAB, d["body"].item()["vtemp"]),
                      process=False).vertices
    m = smplx.create(SMPLX_MODELS, model_type="smplx", gender=str(d["gender"]),
                     use_pca=True, num_pca_comps=int(d["n_comps"]),
                     flat_hand_mean=True,
                     v_template=torch.tensor(vt, dtype=torch.float32),
                     batch_size=len(T))
    kw = {k: torch.tensor(np.asarray(p[k])[T], dtype=torch.float32)
          for k in ("transl", "global_orient", "body_pose",
                    "left_hand_pose", "right_hand_pose")}
    with torch.no_grad():
        out = m(**kw)
        J = out.joints.numpy()[:, :22]
        V = out.vertices.numpy()
    height = float(np.median(V[:, :, 2].max(axis=1) - V[:, :, 2].min(axis=1)))

    o = d["object"].item()["params"]
    quat = R.from_rotvec(np.asarray(o["global_orient"])[T]).as_quat(scalar_first=True)
    obj = np.concatenate([quat, np.asarray(o["transl"])[T]], axis=1)
    return {
        "human_joints": J.astype(np.float64),
        "demo_joints": "smplx",
        "obj_pose": obj.astype(np.float64),
        "object": d["object"].item()["object_mesh"] if "object_mesh" in d["object"].item()
                  else name.split("_")[0],
        "scale": robot_height / height,
        "fps": 120.0 / step,
    }
