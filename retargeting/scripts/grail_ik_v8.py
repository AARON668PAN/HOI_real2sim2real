"""GRAIL grasp IK v8: whole-window joint optimisation against a LOCKED grasp frame.

GRAIL analogue of the fakebox weld (retargeting/utils/fakebox.mount_box) and of the
BONES grip_ik_palm (HOI/sample/grip_ik_render.py): the hand pose relative to the
box (face, in-face position, palm normal, knuckle line) is fixed once at the first
contact frame; every frame's 6-DoF hand target is T_box(t) * T_rel. The arm joints of
the whole clip are optimised jointly (Adam, torch FK) with acceleration smoothing,
so the per-frame L-BFGS jitter of the v3..v7 pilots cannot appear.

usage: python retargeting/scripts/grail_ik_v8.py <seq> [--src data/processed/v1/grail_ik_v7] [--out ...]
"""
import argparse
import json
import os
import sys
import time

import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation

HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HOID)
from HOI.utils.fk import ForwardKinematics          # noqa: E402
from HOI.utils.paths import URDF                    # noqa: E402
from retargeting.loaders import grail               # noqa: E402

PALM = np.array([0.0, 0.0, -0.115])   # palm point in the wrist frame
PALM_SURF = 0.017                     # palm surface is this far in front of the palm point (+y, ray-cast)
GAP = 0.005                           # air between palm surface and box face
RAMP = 12                             # frames of target-space blend before each contact run
BODY = {"right": {"wrist": 31, "shoulder": 25, "elbow": 28, "arm": list(range(24, 31)), "psign": 1.0},
        "left": {"wrist": 24, "shoulder": 18, "elbow": 21, "arm": list(range(17, 24)), "psign": -1.0}}
R_SH, L_SH = 25, 18   # shoulder_pitch bodies (FK order)
FACE_RULE = "lateral"  # outer side face (normal along L->R shoulder for the right hand); "shoulder" = face facing the shoulder
W = dict(pos=100.0, rot=8.0, acc=100.0, vel=1.0, reg=0.02, off=10.0, lim=1000.0, pen=1000.0, elbow=1.0,
         twist=0.4,    # knuckle-line (twist about the palm normal) alignment; < rot lets the grip twist slowly as the forearm rises
         wrist=0.5)    # wrist yaw^2 + pitch^2 (0 = hand along the forearm); trades against elbow/twist, not against contact
# elbow: the 7-dof arm's elbow swivel is a null-space dof and otherwise drifts out/up ("chicken wing") when the
# hand is at chest height. ELBOW_MODE "sqp": keep the swivel direction of the SQP pose (which tracks the human's
# elbow) -- minimal change in the arm's own coordinates; "down": gravity prior (elbow straight down).
ELBOW_MODE = "sqp"
# penetration proxy (wrist frame): palm + finger slabs (thumb excluded), sampled as point grids
_SLABS = [((-0.010, -0.0015, -0.110), (0.025, 0.0185, 0.050)), ((-0.010, 0.0, -0.190), (0.025, 0.012, 0.030))]


def slab_points(psign=1.0, n=3):
    pts = []
    for c, h in _SLABS:
        g = [np.linspace(-1, 1, n) * h[i] + c[i] for i in range(3)]
        pts.append(np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3))
    pts = np.concatenate(pts)
    pts[:, :2] *= psign          # left hand = mirror in x, y
    return pts


def arm_limits(xml, side):
    m = mujoco.MjModel.from_xml_path(xml)
    names = [f"{side}_{n}_joint" for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_yaw", "wrist_pitch", "wrist_roll")]
    r = np.array([m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in names])
    return r[:, 0], r[:, 1]


def gate_weights(mask):
    w = mask.astype(float)
    starts = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int)])) == 1)
    for s in starts:
        for k in range(1, RAMP):
            t = s - k
            if t >= 0 and not mask[t]:
                w[t] = max(w[t], 1.0 - k / RAMP)
    return w


def lock_grasp_frame(R_box_a, t_box_a, half, shoulder, R_hand_sqp_a, human_loc_med, psign, knuckle=None, inface="human"):
    """(p_rel, R_rel, face) -- hand pose in the box frame, fixed for the hold.

    knuckle: None = seed the knuckle line from the SQP hand pose; else a box-frame axis
    vector (e.g. +-e_long -> fingers across the box, +-e_side -> fingers along it).
    inface: "human" = median human palm position on the face, "center" = face centre.
    """
    long_ax = int(np.argmax(half))
    cands = [(i, s) for i in range(3) if i != long_ax for s in (1.0, -1.0)]
    # `shoulder` is the reference direction: lateral body axis (FACE_RULE lateral) or shoulder - box centre
    ax, sg = max(cands, key=lambda c: float(np.dot(R_box_a @ (c[1] * np.eye(3)[c[0]]), shoulder)))
    p_rel = np.clip(human_loc_med, -(half - 0.01), half - 0.01) if inface == "human" else np.zeros(3)
    p_rel[ax] = sg * (half[ax] + PALM_SURF + GAP)
    n = -(R_box_a @ (sg * np.eye(3)[ax]))                         # palm normal: into the box
    x = (R_hand_sqp_a @ np.array([1.0, 0.0, 0.0])) if knuckle is None else (R_box_a @ np.asarray(knuckle, float))
    x = x - np.dot(x, n) * n
    if np.linalg.norm(x) < 0.2:
        x = R_box_a @ np.eye(3)[long_ax]
        x = x - np.dot(x, n) * n
    x /= np.linalg.norm(x)
    y = psign * n                                                 # hand +y (right) / -y (left) is the palm normal
    z = np.cross(x, y)
    R_des = np.stack([x, y, z], axis=1)
    R_rel = R_box_a.T @ R_des
    f = R_des @ np.array([0.0, 0.0, -1.0])
    fsg = 1.0 if np.dot(f, R_box_a @ np.eye(3)[long_ax]) >= 0 else -1.0
    return p_rel, R_rel, (ax, sg, long_ax, fsg)


def solve(seq, src, out_dir, iters=500, init="v7", device="cpu", w_rot=None, w_pen=None, seed="sqp", inface="human", w_elbow=None, w_twist=None, w_wrist=None):
    """seed: "sqp" = knuckle line from the SQP pose; "auto" = try +-e_long, +-e_side (box frame) and keep the lowest loss."""
    t0 = time.time()
    if w_rot is not None:
        W["rot"] = float(w_rot)
    if w_pen is not None:
        W["pen"] = float(w_pen)
    if w_elbow is not None:
        W["elbow"] = float(w_elbow)
    if w_twist is not None:
        W["twist"] = float(w_twist)
    if w_wrist is not None:
        W["wrist"] = float(w_wrist)
    z = np.load(os.path.join(src, seq + ".npz"))
    meta = json.load(open(os.path.join(src, seq + "_meta.json")))
    q0 = np.asarray(z["qpos_pre_ik"], float)
    q_init = np.asarray(z["qpos"], float) if init == "v7" else q0
    H = np.asarray(z["human_joints"], float)
    side = meta["side"]; B = BODY[side]
    half = 0.5 * np.asarray(meta["dims"], float)
    T = len(q0)
    a, b = meta["window"]
    raw = grail.read_raw(seq)
    cp = raw["obj_data"]["obj_contact_points"][f"{side}_hand"]
    mask = np.zeros(T, bool)
    for t in range(a, b):
        v = cp.get(t)
        mask[t] = v is not None and len(v) > 0
    w = gate_weights(mask)
    g = w > 0
    xml = os.path.join(HOID, "retargeting/models/hu_d04", f"hu_d04_31dof_w_{meta['proxy']}.xml")
    lo, hi = arm_limits(xml, side)

    fk = ForwardKinematics(URDF, device=device)
    with torch.no_grad():
        pos0, rot0 = fk.from_qpos(torch.as_tensor(q0[:, :45], dtype=torch.float32, device=device))
    pos0, rot0 = pos0.cpu().numpy().astype(float), rot0.cpu().numpy().astype(float)
    palm_sqp = pos0[:, B["wrist"]] + np.einsum("tij,j->ti", rot0[:, B["wrist"]], PALM)
    t_box = q0[:, 38:41]
    R_box = Rotation.from_quat(q0[:, [42, 43, 44, 41]]).as_matrix()
    fa = int(np.flatnonzero(mask)[0])
    hidx = 21 if side == "right" else 20                          # SMPLX_DEMO_JOINTS wrist slot (= palm point in this lane)
    hloc = np.einsum("tji,tj->ti", R_box[mask], H[mask, hidx] - t_box[mask])
    long_ax = int(np.argmax(half))
    if FACE_RULE == "lateral":
        lat = pos0[fa, R_SH] - pos0[fa, L_SH]
        ref_dir = lat if side == "right" else -lat
    else:
        ref_dir = pos0[fa, B["shoulder"]] - t_box[fa]
    if seed == "sqp":
        cands = [None]
    else:
        # face axis is decided inside lock_grasp_frame; in-face axes = the other two
        _, _, face0 = lock_grasp_frame(R_box[fa], t_box[fa], half, ref_dir, rot0[fa, B["wrist"]], np.median(hloc, axis=0), B["psign"], inface=inface)
        side_ax = [i for i in range(3) if i not in (face0[0], long_ax)][0]
        cands = [s_ * np.eye(3)[i] for i in (long_ax, side_ax) for s_ in (1.0, -1.0)]
    best = None
    for kn in cands:
        p_rel, R_rel, face = lock_grasp_frame(R_box[fa], t_box[fa], half, ref_dir, rot0[fa, B["wrist"]],
                                              np.median(hloc, axis=0), B["psign"], knuckle=kn, inface=inface)
        p_tgt = t_box + np.einsum("tij,j->ti", R_box, p_rel)
        R_tgt = R_box @ R_rel
        p_t = (1.0 - w)[:, None] * palm_sqp + w[:, None] * p_tgt      # target-space ramp
        res = _optimise(q0, q_init, B, w, g, lo, hi, fk, p_t, R_tgt, t_box, R_box, half, iters, device)
        print(f"    knuckle {None if kn is None else np.round(kn).tolist()}: loss {res['hist'][-1]['loss']:.2f} (pos {res['hist'][-1]['pos']:.2f} rot {res['hist'][-1]['rot']:.2f} lim {res['hist'][-1]['lim']:.3f})", flush=True)
        if best is None or res["hist"][-1]["loss"] < best[0]["hist"][-1]["loss"]:
            best = (res, kn, p_rel, R_rel, face, p_t, R_tgt)
    res, kn, p_rel, R_rel, face, p_t, R_tgt = best
    q, hist = res["q"], res["hist"]

    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, seq + ".npz")
    ik_target = np.where(g[:, None], p_t, np.nan)
    np.savez(out, qpos=q, qpos_pre_ik=q0, human_joints=H, fps=30, ik_target=ik_target, ik_face=np.array(face, float),
             ik_rot_target=R_tgt, gate_w=w)
    meta.update({"version": "v8 locked grasp frame + whole-window Adam", "src": src, "init": init, "iters": iters, "weights": W,
                 "seed": seed, "knuckle": None if kn is None else np.round(kn).tolist(), "inface": inface, "face_rule": FACE_RULE, "elbow_mode": ELBOW_MODE,
                 "ramp": RAMP, "palm_surf": PALM_SURF, "gap": GAP, "p_rel": p_rel.tolist(), "R_rel": R_rel.tolist(),
                 "locked_face": [list(face)], "first_contact_frame": fa, "history": hist, "s": round(time.time() - t0, 1)})
    txt = json.dumps(meta, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    with open(out[:-4] + "_meta.json", "w") as f:
        f.write(txt)
    print(f"  -> {out}  face {face}  p_rel(cm) {np.round(p_rel*100,1).tolist()}  loss {hist[0]['loss']:.3f} -> {hist[-1]['loss']:.3f} "
          f"(pos {hist[-1]['pos']:.3f} rot {hist[-1]['rot']:.3f} acc {hist[-1]['acc']:.4f} lim {hist[-1]['lim']:.4f} pen {hist[-1]['pen']:.4f}) ({meta['s']:.0f}s)", flush=True)
    return out


def _optimise(q0, q_init, B, w, g, lo, hi, fk, p_t, R_tgt, t_box, R_box, half, iters, device):
    """Whole-window Adam over the arm correction delta; returns {"q": qpos, "hist": [...]}."""
    dev = torch.device(device)
    f32 = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)
    root_p, root_q = f32(q0[:, :3]), f32(q0[:, 3:7])
    qbase = f32(q0[:, 7:38])
    idx = torch.tensor(B["arm"], device=dev)
    delta = torch.tensor(q_init[:, 7:38][:, B["arm"]] - q0[:, 7:38][:, B["arm"]], dtype=torch.float32, device=dev, requires_grad=True)
    P, Rt, wt, gt = f32(p_t), f32(R_tgt), f32(w), f32(g.astype(float))
    LO, HI = f32(lo), f32(hi)
    palm_v, wr = f32(PALM), B["wrist"]
    SP = f32(slab_points(B["psign"]))                              # [N,3] wrist frame
    with torch.no_grad():                                          # SQP pose's elbow swivel direction (per frame)
        pos_s, rot_s = fk(root_p, root_q, qbase)
        palm_s = pos_s[:, wr] + torch.einsum("tij,j->ti", rot_s[:, wr], palm_v)
        ds = palm_s - pos_s[:, B["shoulder"]]; ds = ds / (ds.norm(dim=-1, keepdim=True) + 1e-9)
        es = pos_s[:, B["elbow"]] - pos_s[:, B["shoulder"]]; es = es - (es * ds).sum(-1, keepdim=True) * ds
        U_SQP = es / (es.norm(dim=-1, keepdim=True) + 1e-9)
    Tb, Rb, HALF = f32(t_box), f32(R_box), f32(half)
    opt = torch.optim.Adam([delta], lr=0.02)
    hist = []
    for it in range(iters):
        qq = qbase.index_copy(1, idx, qbase[:, idx] + delta)
        pos, rot = fk(root_p, root_q, qq)
        palm_p = pos[:, wr] + torch.einsum("tij,j->ti", rot[:, wr], palm_v)
        l_pos = W["pos"] * (gt * ((palm_p - P) ** 2).sum(-1)).sum()
        cosang = (rot[:, wr] * Rt).sum(1)                          # per-axis dot(R e_i, R_tgt e_i), [T,3]
        l_rot = W["rot"] * (wt * (1.0 - cosang[:, 1])).sum() \
            + W["twist"] * (wt * ((1.0 - cosang[:, 0]) + (1.0 - cosang[:, 2]))).sum()   # y = palm normal; x,z = twist
        l_acc = W["acc"] * ((delta[2:] - 2 * delta[1:-1] + delta[:-2]) ** 2).sum()
        l_vel = W["vel"] * ((delta[1:] - delta[:-1]) ** 2).sum()
        l_reg = W["reg"] * (delta ** 2).sum() + W["off"] * ((1.0 - gt)[:, None] * delta ** 2).sum()
        qa = qbase[:, idx] + delta
        l_lim = W["lim"] * (torch.relu(qa - HI) ** 2 + torch.relu(LO - qa) ** 2).sum()
        l_wr = W["wrist"] * (gt * (qa[:, 4] ** 2 + qa[:, 5] ** 2)).sum()                # wrist yaw, pitch
        # slab points into the box frame; depth = min over axes of (half - |loc|) when inside
        pw = pos[:, wr][:, None, :] + torch.einsum("tij,nj->tni", rot[:, wr], SP)          # [T,N,3]
        loc = torch.einsum("tji,tnj->tni", Rb, pw - Tb[:, None, :])
        depth = (HALF - loc.abs() + 0.002).min(-1).values                                   # [T,N]
        l_pen = W["pen"] * (gt[:, None] * torch.relu(depth) ** 2).sum()
        S_, E_ = pos[:, B["shoulder"]], pos[:, B["elbow"]]
        d_ = palm_p - S_; d_ = d_ / (d_.norm(dim=-1, keepdim=True) + 1e-9)
        e_ = E_ - S_; e_ = e_ - (e_ * d_).sum(-1, keepdim=True) * d_
        ref_ = U_SQP if ELBOW_MODE == "sqp" else torch.tensor([0.0, 0.0, -1.0], device=dev).expand_as(d_)
        ref_ = ref_ - (ref_ * d_).sum(-1, keepdim=True) * d_
        cos_sw = (e_ * ref_).sum(-1) / (e_.norm(dim=-1) * ref_.norm(dim=-1) + 1e-9)
        l_elb = W["elbow"] * (gt * (1.0 - cos_sw)).sum()
        loss = l_pos + l_rot + l_acc + l_vel + l_reg + l_lim + l_pen + l_elb + l_wr
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 100 == 0 or it == iters - 1:
            hist.append({"it": it, "loss": float(loss), "pos": float(l_pos), "rot": float(l_rot), "acc": float(l_acc), "vel": float(l_vel), "reg": float(l_reg), "lim": float(l_lim), "pen": float(l_pen), "elbow": float(l_elb), "wrist": float(l_wr)})
    with torch.no_grad():
        qa = (qbase[:, idx] + delta).clamp(LO, HI).cpu().numpy()
    q = q0.copy(); q[:, 7 + np.array(B["arm"])] = qa
    return {"q": q, "hist": hist}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seq", nargs="+")
    ap.add_argument("--src", default=os.path.join(HOID, "data/processed/v1/grail_ik_v7"))
    ap.add_argument("--out", default=os.path.join(HOID, "data/processed/v1/grail_ik_v8"))
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--init", choices=["v7", "sqp"], default="v7")
    ap.add_argument("--w-rot", type=float, default=None)
    ap.add_argument("--w-pen", type=float, default=None)
    ap.add_argument("--w-elbow", type=float, default=None)
    ap.add_argument("--w-twist", type=float, default=None)
    ap.add_argument("--w-wrist", type=float, default=None)
    ap.add_argument("--seed", choices=["sqp", "auto"], default="sqp", help="knuckle-line seed for the locked grasp frame")
    ap.add_argument("--inface", choices=["human", "center"], default="human", help="in-face palm position")
    args = ap.parse_args()
    for s in args.seq:
        solve(s, args.src, args.out, iters=args.iters, init=args.init, w_rot=args.w_rot, w_pen=args.w_pen, seed=args.seed, inface=args.inface, w_elbow=args.w_elbow, w_twist=args.w_twist, w_wrist=args.w_wrist)


if __name__ == "__main__":
    main()
