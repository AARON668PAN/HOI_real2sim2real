"""GRAIL pilot: object-aware solve with the palm IK'd onto a proxy box.

Same SQP as the corpus solve (wrist-mapped interaction mesh), then the post-SQP
arm IK drives the robot PALM CENTRE onto the object's surface:

  object     GRAIL obj_R/obj_t (real trajectory) carrying a proxy box whose
             extents are the object-local AABB of the contact-point union;
             the box is centred on that AABB, so the box frame = object frame
             shifted by the AABB centre.
  IK gate    GRAIL's annotated interaction window x per-frame non-empty contact
             (overrides the 15 cm wrist-to-object distance gate, which never
             opens on GRAIL: the recon's hand floats ~10 cm off the object).
  IK target  human palm (loader hand_point="palm") in the object frame, snapped
             onto the box surface (+margin); palm-plane alignment and the
             one-sided penetration term on.
  IK body    `hand_contact` moved to the palm centre (-0.115) at runtime.

    MUJOCO_GL=disable python retargeting/scripts/grail_ik_pilot.py <seq> [<seq> ...] [--out DIR]
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

import mujoco

HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HOID)

from retargeting.configs import MotionDataConfig, RobotConfig                    # noqa: E402
from retargeting.configs.retargeter import ObjectHeightConfig, RetargeterConfig  # noqa: E402
from retargeting.loaders import grail                                            # noqa: E402
from retargeting.pipeline import (_compute_q_init_base, build_retargeter_kwargs_from_config,  # noqa: E402
                                  create_task_constants, prepare_scene, setup_object_data)
from retargeting.utils.fakebox import ensure_fakebox_assets                      # noqa: E402
from retargeting.utils.solver import InteractionMeshRetargeter                   # noqa: E402

PALM_Z = -0.115
LOCK_MARGIN = 0.02   # palm centre sits this far outside the locked face (≈ half palm thickness)
RAMP = 12          # frames to blend the arm IK in/out at each gate edge (kills the switch-on spike)
SETTLE = 15        # frame 0 is replicated this many times before the clip so the SQP converges from its zero-joint
                   # init BEFORE the motion starts (else the first ~10 frames are a 5 rad/s / 54 cm/s catch-up lunge);
                   # the copies are trimmed from the output
ARM_COLS = {"L_Wrist": slice(7 + 17, 7 + 24), "R_Wrist": slice(7 + 24, 7 + 31)}   # actuated arm joints in qpos
DEFAULT_OUT = os.path.join(HOID, "data/processed/v1/grail_ik")


# Penetration proxy for the IK: the hand's collision mesh is one convex hull that includes the
# thumb (+4.2 cm on the palm side), so the palm can never come closer than the thumb. Ray-cast
# on the mesh: palm front surface y=+1.7 cm, back -2.0, finger front +1.2; thumb at x>+2.
# Two thin boxes (palm + fingers, thumb excluded) replace the hull for the penetration term.
_SLABS_RIGHT = [("palm", (-0.010, -0.0015, -0.110), (0.025, 0.0185, 0.050)),
                ("fingers", (-0.010, 0.0, -0.190), (0.025, 0.012, 0.030))]


def build_pen_model(xml_path, palm_z):
    """Scene model + non-colliding slab geoms under both wrist links (left = mirror in x,y)."""
    spec = mujoco.MjSpec.from_file(xml_path)
    gids = {}
    for side, sx in (("right", 1.0), ("left", -1.0)):
        body = spec.body(f"{side}_wrist_roll_link")
        for nm, pos, half in _SLABS_RIGHT:
            g = body.add_geom(name=f"{side}_{nm}_slab", type=mujoco.mjtGeom.mjGEOM_BOX,
                              pos=[sx * pos[0], sx * pos[1], pos[2]], size=list(half),
                              contype=0, conaffinity=0, group=3, rgba=[1, 0, 1, 0.3])
    model = spec.compile()
    for side in ("left", "right"):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_hand_contact")
        model.body_pos[bid, 2] = palm_z
        gids[side] = tuple(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_{nm}_slab") for nm, _, _ in _SLABS_RIGHT)
    return model, gids


class LockedFaceIK(InteractionMeshRetargeter):
    """v3 hand IK: the grasp face is chosen from the ROBOT's side at the first IK frame and
    locked in the object frame for the whole hold; the human palm only picks the in-face
    position. Gate edges ramp the TARGET (SQP palm -> locked target) so the penetration term
    stays active instead of interpolating joints through the box."""

    ramp_w = None          # {key: float[T]} weight 0..1 (set by the pilot), None = hard gate
    w_finger = 0.0         # finger-direction term OFF (v7): a horizontal wrap grasp is natural for a 6.6 cm bottle
    step_max = 0.10        # rad per frame per joint (3 rad/s @30fps): no null-space jumps
    w_pos = 100.0          # position term scale: 1 cm -> 0.01, so 30 deg of palm tilt ~ 1 cm, 90 deg ~ 7 cm
    pen_model = None       # slab model (build_pen_model); None = hull penetration on robot_model
    pen_data = None
    slab_gids = None
    pen_obj_gid = -1
    ik_target = None       # filled per frame for the diagnostic render

    def _apply_hand_contact_ik(self, q, human_frame, object_pose_demo, object_pose_aug,
                               frame_idx=0, max_iter=80):
        from scipy.spatial.transform import Rotation
        from retargeting.utils.hand_ik import solve_arm
        scene = self._arm_ik
        if not scene or not scene.specs or self.object_name == "ground":
            return q
        if not hasattr(self, "_lock"):
            self._lock = {}
        lo, hi = self._ik_snap_aabb
        half = 0.5 * (np.asarray(hi) - np.asarray(lo))
        q_out = np.asarray(q, dtype=float).copy()
        self.robot_data.qpos[:] = q_out
        mujoco.mj_forward(self.robot_model, self.robot_data)
        R = Rotation.from_quat(np.asarray(object_pose_aug[3:7])[[1, 2, 3, 0]]).as_matrix()
        t = np.asarray(object_pose_aug[0:3], float)
        for key, spec in scene.specs.items():
            mask = None if self._ik_contact is None else self._ik_contact.get(key)
            if mask is not None and not bool(mask[min(frame_idx, len(mask) - 1)]):
                self._ik_warm[key] = None
                self._lock.pop(key, None)
                continue
            palm_sqp = self.robot_data.xpos[spec.hid].copy()
            if key not in self._lock:                      # first IK frame of this hold: lock the face
                # v6: the grasp face is the SIDE face (cap/bottom excluded) whose outward normal points
                # most towards the robot's shoulder -- independent of where the SQP palm happens to be
                side = "right" if key == "R_Wrist" else "left"
                rs = self.robot_data.xpos[mujoco.mj_name2id(self.robot_model, mujoco.mjtObj.mjOBJ_BODY, "right_shoulder_pitch_link")]
                ls = self.robot_data.xpos[mujoco.mj_name2id(self.robot_model, mujoco.mjtObj.mjOBJ_BODY, "left_shoulder_pitch_link")]
                ref = (rs - ls) if side == "right" else (ls - rs)      # v9b: OUTER side face (lateral), not the face facing the shoulder
                long_ax = int(np.argmax(half))
                cands = [(i, s_) for i in range(3) if i != long_ax for s_ in (1.0, -1.0)]
                ax, sgn = max(cands, key=lambda c_: float(np.dot(R @ (c_[1] * np.eye(3)[c_[0]]), ref)))
                loc = np.zeros(3); loc[ax] = sgn
                # fingers run along the longer in-face axis, signed to stay closest to the current finger direction
                others = [i for i in range(3) if i != ax]
                fax = max(others, key=lambda i: half[i])
                f_now = self.robot_data.xmat[spec.hid].reshape(3, 3) @ np.array([0.0, 0.0, -1.0])
                fsg = 1.0 if np.dot(f_now, R @ np.eye(3)[fax]) >= 0 else -1.0
                self._lock[key] = (ax, float(np.sign(loc[ax]) or 1.0), fax, fsg)
            ax, sg, fax, fsg = self._lock[key]
            idx = self.demo_joints.index(key)
            hloc = R.T @ (np.asarray(human_frame[idx], float) - t)          # human palm, object frame
            tgt_loc = np.clip(hloc, -half + 0.01, half - 0.01)             # in-face position from the human
            tgt_loc[ax] = sg * (half[ax] + LOCK_MARGIN)                      # on the locked face
            tgt = R @ tgt_loc + t
            n_des = -(R @ (sg * np.eye(3)[ax]))                              # palm faces into the box
            f_des = R @ (fsg * np.eye(3)[fax])                                # fingers along the box's long axis
            w = 1.0 if self.ramp_w is None else float(self.ramp_w[key][min(frame_idx, len(self.ramp_w[key]) - 1)])
            tgt = (1.0 - w) * palm_sqp + w * tgt
            if self.ik_target is not None:
                self.ik_target[key][frame_idx] = tgt
            model, data, sp, obj_gid = self.robot_model, self.robot_data, spec, scene.obj_gid
            if self.pen_model is not None:
                import dataclasses
                side = "right" if key == "R_Wrist" else "left"
                model, data, obj_gid = self.pen_model, self.pen_data, self.pen_obj_gid
                sp = dataclasses.replace(spec, hand_gids=self.slab_gids[side])
            q_out, self._ik_warm[key] = solve_arm(
                model, data, q_out, sp, tgt, self._ik_warm.get(key),
                palm_desired=n_des if self.hand_ik_palm else None, w_palm=self.hand_ik_w_palm * w,
                obj_gid=obj_gid, w_pen=self.hand_ik_w_pen * self.w_pos if self.hand_ik_pen else 0.0,
                pen_margin=self.hand_ik_pen_margin, max_iter=max_iter,
                finger_desired=f_des, w_finger=self.w_finger * w, step_max=self.step_max, w_pos=self.w_pos)
        return q_out


def proxy_box(raw):
    """(name, dims, centre_local) from the object-local contact-point union."""
    cp = raw["obj_data"]["obj_contact_points"]
    pts = [v for h in cp for v in cp[h].values() if len(v)]
    pts = np.concatenate(pts).astype(float)
    lo, hi = pts.min(0), pts.max(0)
    dims = np.maximum(hi - lo, 0.03)
    name = "grailbox_" + "x".join(f"{int(round(d * 1000)):03d}" for d in dims)
    return name, dims, 0.5 * (lo + hi)


def ramp_blend(q_ik, q_pre, masks):
    """Blend IK arm joints in/out over RAMP frames around each contact run."""
    q = q_ik.copy()
    for key, m in masks.items():
        cols = ARM_COLS[key]
        w = m.astype(float)
        edges = np.flatnonzero(np.diff(np.concatenate([[0], m.astype(int), [0]])))
        for k in range(0, len(edges), 2):
            s0, s1 = edges[k], edges[k + 1]           # run = [s0, s1)
            for i in range(RAMP):
                if s0 - 1 - i >= 0:
                    w[s0 - 1 - i] = max(w[s0 - 1 - i], (RAMP - i) / (RAMP + 1) * 0)   # keep 0 before the run
                if s0 + i < s1:
                    w[s0 + i] = min(w[s0 + i], (i + 1) / (RAMP + 1))
                if s1 - 1 - i >= s0:
                    w[s1 - 1 - i] = min(w[s1 - 1 - i], (i + 1) / (RAMP + 1))
        q[:, cols] = (1 - w)[:, None] * q_pre[:, cols] + w[:, None] * q_ik[:, cols]
    return q


def solve(seq, out_dir, rc, mc, w_palm=0.5, ramp=True, lock_face=False, attach_hand=False):
    out = os.path.join(out_dir, seq + ".npz")
    if os.path.isfile(out):
        print(f"  skip {seq}")
        return out
    t0 = time.time()
    d = grail.load(seq, rc.ROBOT_HEIGHT, hand_point="palm", attach_hand_to_object=attach_hand)
    raw = grail.read_raw(seq)
    if SETTLE > 0:   # settle: replicate frame 0 (human + object) in front of the clip
        d["human_joints"] = np.concatenate([np.repeat(d["human_joints"][:1], SETTLE, axis=0), d["human_joints"]], axis=0)
        d["obj_pose"] = np.concatenate([np.repeat(d["obj_pose"][:1], SETTLE, axis=0), d["obj_pose"]], axis=0)
        d["window"] = (d["window"][0] + SETTLE, d["window"][1] + SETTLE)
    name, dims, c_local = proxy_box(raw)
    ensure_fakebox_assets(name, dims)
    # object frame -> box frame (box mesh is centred): t_box = R c + t
    op = d["obj_pose"].copy()
    from scipy.spatial.transform import Rotation
    Rm = Rotation.from_quat(op[:, [1, 2, 3, 0]]).as_matrix()
    op[:, 4:7] = op[:, 4:7] + np.einsum("tij,j->ti", Rm, c_local)

    tc = SimpleNamespace(object_name=name, object_dir=None, object_sample_count=300,
                         ground_range=1.0, ground_size=10)
    c = create_task_constants(rc, mc, tc, "object_interaction")
    opts, _, obj_urdf = setup_object_data("object_interaction", c, None, 1.0, tc, augmentation=False)
    rcfg = RetargeterConfig(object_height=ObjectHeightConfig(z_min=None),
                            hand_ik_snap=True, hand_ik_snap_margin=0.01,
                            hand_ik_palm=True, hand_ik_w_palm=w_palm, hand_ik_pen=True)
    cls = LockedFaceIK if lock_face else InteractionMeshRetargeter
    kw = build_retargeter_kwargs_from_config(rcfg, c, obj_urdf, "object_interaction")
    rt = cls(**kw)
    for side in ("left", "right"):
        bid = mujoco.mj_name2id(rt.robot_model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_hand_contact")
        rt.robot_model.body_pos[bid, 2] = PALM_Z
    if lock_face:
        from retargeting.utils.hand_ik import _object_geom_id
        rt.pen_model, rt.slab_gids = build_pen_model(rt.robot_model_path.replace(".urdf", "_w_" + name + ".xml"), PALM_Z)
        rt.pen_data = mujoco.MjData(rt.pen_model)
        rt.pen_obj_gid = _object_geom_id(rt.pen_model, name)
        assert rt.pen_obj_gid >= 0, name
    # IK gate from GRAIL's own annotation instead of the wrist-distance threshold.
    a, b = d["window"]
    T = len(d["human_joints"])
    cp = raw["obj_data"]["obj_contact_points"]
    masks = {}
    for key, hand in (("L_Wrist", "left_hand"), ("R_Wrist", "right_hand")):
        m = np.zeros(T, bool)
        for t in range(a, b):
            v = cp[hand].get(t - SETTLE)
            m[t] = v is not None and len(v) > 0
        masks[key] = m
    if lock_face:
        # target-space ramp: IK also runs on RAMP frames before/after each run, with weight ramping
        ramp_w, ext = {}, {}
        for key, m in masks.items():
            w = m.astype(float); e = m.copy()
            edges = np.flatnonzero(np.diff(np.concatenate([[0], m.astype(int), [0]])))
            for k in range(0, len(edges), 2):
                s0, s1 = edges[k], edges[k + 1]
                for i in range(RAMP):
                    if s0 - 1 - i >= 0:
                        e[s0 - 1 - i] = True; w[s0 - 1 - i] = (RAMP - i) / (RAMP + 1)
                    if s1 + i < T:
                        e[s1 + i] = True; w[s1 + i] = (RAMP - i) / (RAMP + 1)
            ramp_w[key], ext[key] = w, e
        rt.ramp_w = ramp_w
        rt.ik_target = {k: np.full((T, 3), np.nan) for k in masks}
        gate = ext
    else:
        gate = masks
    rt._wrist_contact_mask = lambda *args, **kw: {k: v for k, v in gate.items() if k in rt._arm_ik.specs}

    scene = prepare_scene(d["human_joints"], op, rt, mc, rcfg, scale=d["scale"])
    qi = _compute_q_init_base("object_interaction", "smplx", scene.human, scene.object_poses_raw, c, rt)
    os.makedirs(out_dir, exist_ok=True)
    rt.retarget_motion(
        human_joint_motions=scene.human, object_poses=scene.object_poses,
        object_poses_augmented=scene.object_poses_augmented,
        object_points_local_demo=opts * d["scale"], object_points_local=opts,
        foot_sticking_sequences=scene.foot_sticking, q_a_init=qi,
        q_nominal_list=None, original=True, dest_res_path=out)
    z = np.load(out, allow_pickle=True)
    S_ = SETTLE
    trim = lambda x: np.asarray(x)[S_:] if np.ndim(x) >= 1 and len(np.asarray(x)) == T else x
    if lock_face:
        tgt_all = rt.ik_target["R_Wrist"] if d["side"] == "right" else rt.ik_target["L_Wrist"]
        np.savez(out, qpos=trim(z["qpos"]), qpos_pre_ik=trim(z["qpos_pre_ik"]), human_joints=trim(z["human_joints"]), fps=30, cost=trim(z["cost"]),
                 ik_target=trim(tgt_all),
                 ik_face=np.array(list(rt._lock.get("R_Wrist" if d["side"] == "right" else "L_Wrist", (-1, 0, -1, 0)))))
    elif ramp and "qpos_pre_ik" in z.files:
        qb = ramp_blend(np.asarray(z["qpos"], float), np.asarray(z["qpos_pre_ik"], float), masks)
        np.savez(out, qpos=qb, qpos_ik=z["qpos"], qpos_pre_ik=z["qpos_pre_ik"], human_joints=z["human_joints"], fps=30, cost=z["cost"])
    meta = {"seq": seq, "attach_hand": attach_hand, "w_palm": w_palm, "ramp": RAMP if ramp else 0, "lock_face": lock_face, "pen_geom": "palm+finger slabs" if lock_face else "hand hull", "step_max": LockedFaceIK.step_max if lock_face else None, "w_pos": LockedFaceIK.w_pos if lock_face else 1.0, "face_rule": "side face facing the shoulder" if lock_face else None, "snap_margin": LOCK_MARGIN if lock_face else 0.01, "side": d["side"], "proxy": name, "dims": dims.tolist(), "centre_local": c_local.tolist(),
            "window": [a - SETTLE, b - SETTLE], "settle": SETTLE, "ik_frames": {k: int(v.sum()) for k, v in masks.items()},
            "scale": d["scale"], "scene": scene.summary(), "s": round(time.time() - t0, 1)}
    if lock_face:
        meta["locked_face"] = [list(v) for v in rt._lock.values()] if hasattr(rt, "_lock") else []
    txt = json.dumps(meta, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    with open(out[:-4] + "_meta.json", "w") as f:
        f.write(txt)
    print(f"  meta {out[:-4] + '_meta.json'} {os.path.getsize(out[:-4] + '_meta.json')} bytes", flush=True)
    print(f"  -> {out}  proxy {name} ik_frames {meta['ik_frames']} {scene.summary()} ({meta['s']:.0f}s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seq", nargs="+")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--w-palm", type=float, default=0.5)
    ap.add_argument("--no-ramp", action="store_true", help="hard IK switch-on (the v1 pilot)")
    ap.add_argument("--lock-face", action="store_true", help="v3: robot-side grasp face locked per hold, target-space ramp")
    ap.add_argument("--attach-hand", action="store_true", help="v9: loader puts the HUMAN palm on the object face first (grail.attach_hand)")
    args = ap.parse_args()
    for v in ("OMP", "MKL", "OPENBLAS", "NUMEXPR"):
        os.environ.setdefault(f"{v}_NUM_THREADS", "1")
    rc = RobotConfig(robot_type="hu_d04")
    mc = MotionDataConfig(data_format="smplx", robot_type="hu_d04")
    for seq in args.seq:
        solve(seq, args.out, rc, mc, w_palm=args.w_palm, ramp=not args.no_ramp, lock_face=args.lock_face, attach_hand=args.attach_hand)


if __name__ == "__main__":
    main()
