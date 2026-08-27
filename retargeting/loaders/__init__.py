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
    omomo     InterMimic .pt (52-joint smplh layout, height table)
    grab      SMPL-X decode, 120->30 fps, mesh-extent height
    parahome  SMPL-X fit route (Xsens rejected: foot geometry), windowed
"""
from . import grab, omomo, parahome
from .bones import bvh_to_j22, calibrate, load, stance_windows

LOADERS = {"omomo": omomo.load, "grab": grab.load, "parahome": parahome.load}

__all__ = ["bvh_to_j22", "calibrate", "load", "stance_windows",
           "LOADERS", "omomo", "grab", "parahome"]
