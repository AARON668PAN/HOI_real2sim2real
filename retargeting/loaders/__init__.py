"""One loader per source dataset; every dialect dies here.

Contract -- each module's `load(...)` returns a dict:

    human_joints  [T, J, 3] float64, metres, z-up, world frame
    demo_joints   "smplx" | "smplh" -- which DEMO_JOINTS table names the J rows
    obj_pose      [T, 7] float64, [qw, qx, qy, qz, x, y, z] (pipeline order),
                  or None (robot-only sources)
    object        object name (mesh lookup key), or None
    scale         ROBOT_HEIGHT / human_height
    fps           frames per second AFTER any loader-side resampling

Past the loader, the world speaks one language: solver, utils.carve and build never
see a dataset name.

    bones     SOMA-Uniform BVH (robot-only walking; pelvis/foot calibration)
    grail     GRAIL recon pkl (SMPL-X params -> 22 joints, obj R/t, contact window)
    omomo     InterMimic .pt (52-joint smplh layout, height table)

grab / parahome are shelved (2026-08-27) in retargeting/pending/loaders/.
"""
from . import grail, omomo
from .bones import bvh_to_j22, calibrate, load, stance_windows

LOADERS = {"omomo": omomo.load, "grail": grail.load}

__all__ = ["bvh_to_j22", "calibrate", "load", "stance_windows",
           "LOADERS", "grail", "omomo"]
