"""Solve methods. Policy stays in configs/; callers go through pipeline.py.

    solver       interaction-mesh SQP
    hand_ik      lexicographic arm IK after each SQP frame
    carve        cut solved qpos into carry-only clips (CLI in scripts/)
    mesh_utils   Laplacian / height warp / stance
    mujoco_utils geom meshes in world
"""
