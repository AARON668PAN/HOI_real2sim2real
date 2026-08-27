"""Find the first infeasible frame and probe which hard constraint is blocking."""
from __future__ import annotations

import os
import sys
import tempfile

os.environ.setdefault("MUJOCO_GL", "disable")
os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as R

HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HOID)

from dataclasses import replace

from retargeting.configs import MotionDataConfig
from retargeting.configs.limits import gentle_robot_config
from retargeting.configs.retargeter import FootConfig, RetargeterConfig
from retargeting.loaders.omomo import load
from retargeting.pipeline import _compute_q_init_base, prepare_scene
from retargeting.scripts.solve_corpus import _solver_for

MODELS = os.path.join(HOID, "retargeting/models")
ROBOT_H = 1.613
CLIPS = [
    ("floorlamp", "sub11_floorlamp_006"),
    ("whitechair", "sub16_whitechair_013"),
]


def principal_up_deg(obj, pose):
    m = trimesh.load(os.path.join(MODELS, obj, f"{obj}.obj"), force="mesh")
    axis = np.eye(3)[int(np.argmax(m.extents))]
    rot = R.from_quat(pose[[4, 5, 6, 3]])
    world = rot.apply(axis)
    return float(np.degrees(np.arccos(np.clip(abs(world[2]), 0, 1))))


def dump_frame(obj, scene, t):
    h, op = scene.human, scene.object_poses
    print(
        f"    f{t:03d} pelvis={h[t,0,2]*100:.0f}cm  "
        f"wristL={h[t,17,2]*100:.0f} R={h[t,36,2]*100:.0f}  "
        f"objCOM={op[t,2]*100:.0f}cm  "
        f"long-axis-from-up={principal_up_deg(obj, op[t]):.0f}deg  "
        f"stick={scene.foot_sticking[t]}"
    )


def run(obj, cid):
    d = load(cid, ROBOT_H)
    rc = gentle_robot_config(root_floor=0.75, posture=True, hip_yaw_cost=0.2)
    mc = MotionDataConfig(data_format="smplh", robot_type="hu_d04")
    rcfg = RetargeterConfig(foot=FootConfig(stick=True))
    pack = _solver_for("omomo", obj, rc, rcfg, mc)
    scene = prepare_scene(d["human_joints"], d["obj_pose"], pack["rt"], mc, rcfg,
                          scale=d["scale"])
    rt = pack["rt"]
    orig = rt.solve_single_iteration
    hit = {"frame": None, "probe": None}

    def probe_once(kwargs, **flags):
        saved = {k: getattr(rt, k) for k in flags}
        fl_en = rt.foot_lock.enable
        for k, v in flags.items():
            setattr(rt, k, v)
        if "foot_lock_enable" in flags:
            rt.foot_lock.enable = flags["foot_lock_enable"]
        try:
            orig(**kwargs)
            return True
        except RuntimeError:
            return False
        finally:
            for k, v in saved.items():
                setattr(rt, k, v)
            rt.foot_lock.enable = fl_en

    def wrapped(**kwargs):
        try:
            return orig(**kwargs)
        except RuntimeError as e:
            t = kwargs.get("frame_idx")
            hit["frame"] = t
            q_last = kwargs.get("q_t_last")
            q_now = kwargs.get("q_a_n_last")
            print(f"\n  INFEASIBLE at frame {t}  ({e})")
            if q_last is not None:
                print(f"    robot pelvis z={float(q_last[2])*100:.1f}cm  "
                      f"obj z={float(q_last[40])*100:.1f}cm")
            dump_frame(obj, scene, t)
            saved_lock = rt.foot_lock
            saved_jac = rt._update_jacobians_and_phis_from_q

            def jac_none(q):
                rt.robot_data.qpos[:] = q
                import mujoco
                mujoco.mj_forward(rt.robot_model, rt.robot_data)
                return {}, {}

            def jac_no_obj(q):
                Js, phis = saved_jac(q)
                keep = lambda k: rt.object_name not in rt._geom_names[k[0]] and rt.object_name not in rt._geom_names[k[1]]
                return {k: v for k, v in Js.items() if keep(k)}, {k: v for k, v in phis.items() if keep(k)}

            tests = [
                ("no object-mesh pen", True, True, True, True, jac_no_obj),
                ("no all pen (obj+ground)", True, True, True, True, jac_none),
                ("no pen + no stick", True, False, True, True, jac_none),
                ("no pen/stick/floor/limits", False, False, False, False, jac_none),
                ("no foot stick (pen ON)", True, False, True, True, saved_jac),
            ]
            ok = []
            for name, lim, stick, floor, _, jac in tests:
                rt.activate_joint_limits = lim
                rt.activate_foot_sticking = stick
                rt.foot_lock = replace(saved_lock, enable=floor)
                rt._update_jacobians_and_phis_from_q = jac
                try:
                    orig(**kwargs)
                    print(f"    feasible IF {name}")
                    ok.append(name)
                except RuntimeError:
                    print(f"    still infeasible: {name}")
            rt.activate_joint_limits = True
            rt.activate_foot_sticking = True
            rt.foot_lock = saved_lock
            rt._update_jacobians_and_phis_from_q = saved_jac
            hit["probe"] = ok
            raise RuntimeError(f"frame {t}: infeasible; unblocked by {ok}") from e

    rt.solve_single_iteration = wrapped
    qi = _compute_q_init_base(
        "object_interaction", "smplh", scene.human, scene.object_poses_raw, pack["c"], rt)
    print(f"\n=== {obj} {cid}  T={len(scene.human)} ===")
    dump_frame(obj, scene, 0)
    dump_frame(obj, scene, len(scene.human) // 2)
    dump_frame(obj, scene, len(scene.human) - 1)
    try:
        rt.retarget_motion(
            human_joint_motions=scene.human,
            object_poses=scene.object_poses,
            object_poses_augmented=scene.object_poses_augmented,
            object_points_local_demo=pack["opts"] * d["scale"],
            object_points_local=pack["opts"],
            foot_sticking_sequences=scene.foot_sticking,
            q_a_init=qi, q_nominal_list=None, original=True,
            dest_res_path=os.path.join(tempfile.gettempdir(), f"diag2_{cid}.npz"),
        )
        print("  unexpected: full clip solved")
    except RuntimeError as e:
        print(" ", e)


def main():
    for obj, cid in CLIPS:
        run(obj, cid)


if __name__ == "__main__":
    main()
