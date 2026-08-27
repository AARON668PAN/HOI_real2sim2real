"""Why floorlamp/whitechair fail with lift=0: geometry + constraint ablation."""
from __future__ import annotations

import os
import sys
import tempfile
import traceback

os.environ.setdefault("MUJOCO_GL", "disable")
os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as R

HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HOID)

from retargeting.configs import MotionDataConfig
from retargeting.configs.limits import gentle_robot_config
from retargeting.configs.retargeter import FootConfig, RetargeterConfig
from retargeting.loaders.omomo import load
from retargeting.pipeline import (
    _compute_q_init_base,
    build_retargeter_kwargs_from_config,
    create_task_constants,
    prepare_scene,
    setup_object_data,
)
from retargeting.scripts.solve_corpus import _solver_for
from retargeting.utils.solver import InteractionMeshRetargeter

MODELS = os.path.join(HOID, "retargeting/models")
ROBOT_H = 1.613
LW, RW, LTOE, RTOE = 17, 36, 4, 8
PAIRS = [
    ("floorlamp", "sub11_floorlamp_006", "FAIL"),
    ("floorlamp", "sub14_floorlamp_012", "OK"),
    ("whitechair", "sub16_whitechair_013", "FAIL"),
    ("whitechair", "sub4_whitechair_035", "OK"),
]


def world_mesh(obj, pose_xyz_qwxyz):
    m = trimesh.load(os.path.join(MODELS, obj, f"{obj}.obj"), force="mesh")
    v = np.asarray(m.vertices)
    rot = R.from_quat(pose_xyz_qwxyz[[4, 5, 6, 3]])  # xyzw
    return rot.apply(v) + pose_xyz_qwxyz[:3]


def tilt_deg(pose_xyz_qwxyz):
    rot = R.from_quat(pose_xyz_qwxyz[[4, 5, 6, 3]])
    up = rot.apply([0, 0, 1])
    return float(np.degrees(np.arccos(np.clip(up[2], -1, 1))))


def geom(obj, cid, kind):
    from types import SimpleNamespace
    d = load(cid, ROBOT_H)
    rc = gentle_robot_config(root_floor=0.75, posture=True, hip_yaw_cost=0.2)
    mc = MotionDataConfig(data_format="smplh", robot_type="hu_d04")
    rcfg = RetargeterConfig(foot=FootConfig(stick=True))
    pack = _solver_for("omomo", obj, rc, rcfg, mc)
    scene = prepare_scene(d["human_joints"], d["obj_pose"], pack["rt"], mc, rcfg,
                          scale=d["scale"])
    h, op = scene.human, scene.object_poses
    T = len(h)
    pelvis = h[:, 0, 2]
    wrists = 0.5 * (h[:, LW, 2] + h[:, RW, 2])
    toes = np.minimum(h[:, LTOE, 2], h[:, RTOE, 2])
    obj_z = op[:, 2]
    tilts = np.array([tilt_deg(op[t]) for t in range(0, T, max(T // 20, 1))])
    stick = scene.foot_sticking
    n_stick = sum(int(s[mc.toe_names[0]]) + int(s[mc.toe_names[1]]) for s in stick)

    # object world AABB vs human torso cylinder
    lo_z, hi_z, pen, near = [], [], [], []
    for t in (0, T // 4, T // 2, 3 * T // 4, T - 1):
        w = world_mesh(obj, op[t])
        lo_z.append(w[:, 2].min())
        hi_z.append(w[:, 2].max())
        # min dist from pelvis/chest/head to object
        body = h[t, [0, 9, 12, 15]]
        dmin = np.sqrt(((w[None] - body[:, None]) ** 2).sum(-1)).min()
        near.append(dmin)
        # torso overlap: any object vertex inside 20cm of pelvis xy, z in [0.4, 1.6]
        xy = np.linalg.norm(w[:, :2] - h[t, 0, :2], axis=1)
        overlap = ((xy < 0.22) & (w[:, 2] > 0.40) & (w[:, 2] < 1.60)).mean()
        pen.append(overlap)

    print(f"\n=== {kind} {obj} {cid}  T={T} scale={d['scale']:.3f} ===")
    print(f"  rest {scene.z_rest*100:.1f}cm  lift {scene.lift*100:.1f}cm  {scene.summary()}")
    print(f"  pelvis z  {pelvis.min()*100:.0f}–{pelvis.max()*100:.0f} cm  "
          f"(root_floor hard 75cm: {(pelvis < 0.75).mean()*100:.0f}% frames below)")
    print(f"  wrist  z  {wrists.min()*100:.0f}–{wrists.max()*100:.0f} cm")
    print(f"  obj COM z {obj_z.min()*100:.0f}–{obj_z.max()*100:.0f} cm")
    print(f"  obj mesh z {min(lo_z)*100:.0f}–{max(hi_z)*100:.0f} cm  (sampled frames)")
    print(f"  tilt from +Z  p50={np.median(tilts):.0f}  max={tilts.max():.0f} deg")
    print(f"  foot stick {n_stick}/{2*T} soles  toe_z {toes.min()*100:.1f}–{toes.max()*100:.1f} cm")
    print(f"  min body–mesh dist {min(near)*100:.1f} cm   "
          f"torso-overlap frac {max(pen):.3f}")
    return scene, pack, d


def try_solve(obj, cid, *, root_floor, posture, stick, pen, joint_limits, Tmax=12, tag=""):
    d = load(cid, ROBOT_H)
    rc = gentle_robot_config(root_floor=root_floor, posture=posture, hip_yaw_cost=0.2)
    mc = MotionDataConfig(data_format="smplh", robot_type="hu_d04")
    rcfg = RetargeterConfig(
        foot=FootConfig(stick=stick),
        activate_obj_non_penetration=pen,
        activate_joint_limits=joint_limits,
    )
    pack = _solver_for("omomo", obj, rc, rcfg, mc)
    scene = prepare_scene(d["human_joints"], d["obj_pose"], pack["rt"], mc, rcfg,
                          scale=d["scale"])
    T = min(Tmax, len(scene.human))
    orig = pack["rt"].iterate

    def wrapped(*a, **k):
        try:
            return orig(*a, **k)
        except RuntimeError as e:
            raise RuntimeError(f"frame {k.get('frame_idx', a[-1] if a else '?')}: {e}") from e

    pack["rt"].iterate = wrapped
    qi = _compute_q_init_base(
        "object_interaction", "smplh", scene.human, scene.object_poses_raw, pack["c"], pack["rt"])
    try:
        pack["rt"].retarget_motion(
            human_joint_motions=scene.human[:T],
            object_poses=scene.object_poses[:T],
            object_poses_augmented=scene.object_poses_augmented[:T],
            object_points_local_demo=pack["opts"] * d["scale"],
            object_points_local=pack["opts"],
            foot_sticking_sequences=scene.foot_sticking[:T],
            q_a_init=qi, q_nominal_list=None, original=True,
            dest_res_path=os.path.join(tempfile.gettempdir(), f"diag_{cid}.npz"),
        )
        print(f"  ABLATE {tag:28s} OK through f{T-1}")
        return True
    except Exception as e:
        msg = str(e).split("\n")[0]
        print(f"  ABLATE {tag:28s} FAIL  {msg[:120]}")
        return False


def main():
    for obj, cid, kind in PAIRS:
        geom(obj, cid, kind)

    print("\n=== constraint ablation (first 12 frames) ===")
    for obj, cid in (("floorlamp", "sub11_floorlamp_006"),
                     ("whitechair", "sub16_whitechair_013")):
        print(f"\n-- {obj} {cid} --")
        recipes = [
            dict(tag="baseline (corpus)", root_floor=0.75, posture=True, stick=True, pen=True, joint_limits=True),
            dict(tag="no object pen", root_floor=0.75, posture=True, stick=True, pen=False, joint_limits=True),
            dict(tag="no foot stick", root_floor=0.75, posture=True, stick=False, pen=True, joint_limits=True),
            dict(tag="root_floor=None", root_floor=None, posture=True, stick=True, pen=True, joint_limits=True),
            dict(tag="posture=False (no knee/hip cap)", root_floor=0.75, posture=False, stick=True, pen=True, joint_limits=True),
            dict(tag="no joint limits", root_floor=0.75, posture=True, stick=True, pen=True, joint_limits=False),
            dict(tag="no pen + no stick", root_floor=0.75, posture=True, stick=False, pen=False, joint_limits=True),
            dict(tag="only laplacian+floor", root_floor=None, posture=False, stick=False, pen=False, joint_limits=False),
        ]
        for r in recipes:
            try_solve(obj, cid, **r)


if __name__ == "__main__":
    main()
