"""GRAIL recon pkl -> unified loader contract (+ the GRAIL-only facts select needs).

GRAIL (nvidia/PhysicalAI-Robotics-Locomanipulation-GRAIL) ships SMPL-X
*parameters*, not joints: `human_data.poses [T,165]` (global 3 | body 63 | jaw 3
| eyes 6 | hands 90), separate `left/right_hand_pose [T,45]`, `trans [T,3]`,
30 fps, z-up metres. The object is `obj_R [T,3,3]` + `obj_t [T,3]`;
`obj_scale` is already baked into the contact points and the USD, never
multiply by it. Contact points are object-local, per hand, per frame, and only
exist inside the annotated interaction window `meta.inter_start/end_idx`.

Two measured facts drive the calibration here (2026-08-31, three table clips):

  floor     the recon floor is NOT z=0: stance toe joints sit at -0.15..-0.23 m
            and the offset differs per clip. `preprocess_motion_data` lifts the
            HUMAN by its toe minimum but leaves the object's absolute z alone,
            so the loader must floor-align human and object together. Rule:
            stance-toe median -> TOE_ABOVE_SOLE (the SMPL-X toe joint is 1.8 cm
            above the sole in the zero pose), same target as bones.calibrate.
  stature   betas are all zero, so every clip is the neutral mean body
            (1.721 m). `predicted_body_height` (1.61..1.87) is GRAIL's estimate
            for the video and is NOT reflected in the skeleton; scale therefore
            uses the stature of the SMPL-X body actually posed, not pred_h.

Only the `recon/` + `meta/` splits are on disk (local and py_limx); the
official `object_usd/`, `bps/`, `robot/` (G1) and `objects/` splits are not
pulled. Scope (2026-08-31): pickup_table, one hand. pickup_ground is out
(kneeling pelvis, infeasible for HU_D04); the terrain classes carry no
hand-object contact at all.
"""
import os

import numpy as np
from scipy.spatial.transform import Rotation

_HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(_HOID, "data/raw/grail")
SMPLX_DIR = os.path.join(_HOID, "data/raw/smplx_models")

CONTACT_MIN_FRAC = 0.10   # a hand counts as holding when it touches >= 10 % of the window
N_BODY = 22               # SMPL-X body joints == SMPLX_DEMO_JOINTS order
TOE_ABOVE_SOLE = 0.018    # SMPL-X toe joint height in the zero pose (measured, neutral)
_MODELS = {}


def category_of(seq_id):
    return seq_id.split("__")[0]


def pkl_path(seq_id, data_dir=DATA):
    return os.path.join(data_dir, category_of(seq_id), "recon", seq_id + ".pkl")


def read_raw(seq_id, data_dir=DATA):
    import joblib
    return joblib.load(pkl_path(seq_id, data_dir))


def window(raw):
    """[start, end) interaction window in frames; falls back to the whole clip."""
    T = len(raw["human_data"]["trans"])
    m = raw.get("meta") or {}
    return int(m.get("inter_start_idx", 0)), int(m.get("inter_end_idx", T))


def contact_fracs(raw):
    """Per-hand fraction of INTERACTION-WINDOW frames with non-empty contact points.

    Only frames inside [start, end) count in both numerator and denominator
    (the 2026-08-27 scan counted out-of-window contact in the numerator).
    """
    a, b = window(raw)
    cp = raw["obj_data"]["obj_contact_points"]
    out = {}
    for hand in ("left_hand", "right_hand"):
        n = sum(1 for k, v in cp[hand].items() if a <= int(k) < b and len(v) > 0)
        out[hand[0].upper()] = n / max(b - a, 1)
    return out


def hand_mode(fracs, thr=CONTACT_MIN_FRAC):
    """'left' | 'right' | 'two' | 'none' from contact_fracs()."""
    L, R = fracs["L"] >= thr, fracs["R"] >= thr
    if L and R:
        return "two"
    if L or R:
        return "left" if L else "right"
    return "none"


def object_id(raw):
    """RoboCasa asset id, e.g. 'alcohol_0' (mesh identity; no mesh on disk)."""
    p = raw.get("object_path") or ""
    return os.path.basename(os.path.dirname(p)) if p else "?"


def _model(T, gender, n_betas, device):
    import smplx
    key = (T, gender, n_betas, device)
    if key not in _MODELS:
        _MODELS[key] = smplx.create(SMPLX_DIR, model_type="smplx", gender=gender,
                                    use_pca=False, batch_size=T, num_betas=n_betas).to(device)
    return _MODELS[key]


def _device(device):
    import torch
    return device or ("cuda" if torch.cuda.is_available() else "cpu")


HAND_POINTS = ("wrist", "palm")
# SMPL-X joint ids: wrists 20/21, middle-finger MCP (middle1) 28 left / 43 right.
_PALM_PAIRS = ((20, 28), (21, 43))


def smplx_joints(hd, device=None, hand_point="wrist"):
    """SMPL-X forward pass -> [T, 22, 3] body joints, world frame (raw floor).

    hand_point="palm" replaces the two wrist slots with the palm centre (midpoint
    of wrist and middle-finger MCP, ~5.4 cm along the hand) -- the A/B for
    mapping the robot's palm rather than its hand base onto the human.
    """
    if hand_point not in HAND_POINTS:
        raise ValueError(f"hand_point must be one of {HAND_POINTS}, got {hand_point!r}")
    import torch
    device = _device(device)
    T = len(hd["trans"])
    f = lambda k: torch.as_tensor(np.asarray(hd[k]), dtype=torch.float32, device=device)
    po = f("poses")
    model = _model(T, hd.get("gender", "neutral"), hd["betas"].shape[-1], device)
    with torch.no_grad():
        out = model(global_orient=po[:, :3], body_pose=po[:, 3:66], jaw_pose=po[:, 66:69],
                    leye_pose=po[:, 69:72], reye_pose=po[:, 72:75],
                    left_hand_pose=f("left_hand_pose"), right_hand_pose=f("right_hand_pose"),
                    transl=f("trans"), betas=f("betas").expand(T, -1))
    Jall = out.joints[:, :55].cpu().numpy().astype(np.float64)
    J = Jall[:, :N_BODY].copy()
    if hand_point == "palm":
        for w, mcp in _PALM_PAIRS:
            J[:, w] = 0.5 * (Jall[:, w] + Jall[:, mcp])
    return J


def stature(hd, device=None):
    """Height of the SMPL-X body actually posed: zero-pose vertex extent (y-up template)."""
    import torch
    device = _device(device)
    model = _model(1, hd.get("gender", "neutral"), hd["betas"].shape[-1], device)
    with torch.no_grad():
        v = model(betas=torch.as_tensor(np.asarray(hd["betas"])[:1], dtype=torch.float32,
                                        device=device)).vertices[0, :, 1]
    return float(v.max() - v.min())


def floor_z(J):
    """Raw-frame floor: stance-toe median minus the toe joint's height above the sole.

    Stance = the low 30 % of min(L_Foot, R_Foot) z plus 1 cm, as in bones.calibrate.
    """
    toe = np.minimum(J[:, 10, 2], J[:, 11, 2])
    st = toe < np.percentile(toe, 30) + 0.01
    return float(np.median(toe[st])) - TOE_ABOVE_SOLE


def obj_pose(od):
    """obj_R [T,3,3] + obj_t [T,3] -> [T, 7] as [qw, qx, qy, qz, x, y, z]."""
    q = Rotation.from_matrix(np.asarray(od["obj_R"], np.float64)).as_quat()   # xyzw
    return np.concatenate([q[:, [3, 0, 1, 2]], np.asarray(od["obj_t"], np.float64)], axis=1)


# ---------------------------------------------------------------------------
# Hand-on-object correction (2026-08-31). The GRAIL body and object are fitted
# from video independently: over 30 sampled pickup_table clips the palm sits a
# median 18 cm from the object during the hold, the object lying on the
# pelvis->palm line at 0.66 (inside the reach) and 7.5 cm below the palm, while
# the object itself rests on the scene table to within 2 cm. The object is the
# physical anchor; the hand is what is wrong. `attach_hand` re-solves the arm
# (shoulder fixed, two-link IK with the original bone lengths, elbow on the
# swivel circle nearest the original elbow) so the palm sits on the object's
# side face facing the shoulder during the hold, blended in over ATTACH_RAMP
# frames before it. Raw pkls are never edited.
PALM_SURF = 0.017      # HU_D04 palm surface is this far in front of the palm point (ray-cast)
ATTACH_GAP = 0.005     # air between palm surface and box face
ATTACH_RAMP = 12       # frames of target-space blend before each contact run
ELBOW_MODE = "keep_swivel"   # elbow placement on the new swivel circle:
#   "keep_swivel": same swivel angle about gravity as the ORIGINAL elbow had on its own circle -- the minimal change
#                  in the arm's own coordinates (review 2026-08-31: "closest elbow POSITION" flipped the elbow above
#                  the shoulder when the palm was pulled 20 cm down from a raised source pose: the axis rotates, the
#                  projected point lands on top);
#   "down_blend":  u = normalise(ELBOW_DOWN * down + original direction)  (the interim gravity prior)
ELBOW_DOWN = 2.0
_ARM = {"right": (17, 19, 21), "left": (16, 18, 20)}   # shoulder, elbow, wrist/palm slots in J22
FACE_RULE = "lateral"  # "lateral": the OUTER side face (normal along L_Shoulder->R_Shoulder for the right hand), so the
                       # palm faces the body midline and wraps the object from the side; "shoulder": face facing the shoulder
                       # (review 2026-08-31: that one reads as pushing the object's front face -- wrong).


def proxy_box(raw):
    """(name, dims, centre_local) from the object-local union of contact points."""
    cp = raw["obj_data"]["obj_contact_points"]
    pts = np.concatenate([v for h in cp for v in cp[h].values() if len(v)]).astype(float)
    lo, hi = pts.min(0), pts.max(0)
    dims = np.maximum(hi - lo, 0.03)
    name = "grailbox_" + "x".join(f"{int(round(d * 1000)):03d}" for d in dims)
    return name, dims, 0.5 * (lo + hi)


def contact_mask(raw, side):
    T = len(raw["human_data"]["trans"])
    a, b = window(raw)
    cp = raw["obj_data"]["obj_contact_points"][f"{side}_hand"]
    m = np.zeros(T, bool)
    for t in range(a, min(b, T)):
        v = cp.get(t)
        m[t] = v is not None and len(v) > 0
    return m


def gate_weights(mask, ramp=ATTACH_RAMP):
    """1 inside contact runs, linear ramp over `ramp` frames before/after each run."""
    w = mask.astype(float)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    for i in range(0, len(edges), 2):
        s, e = edges[i], edges[i + 1]            # run = [s, e)
        for k in range(1, ramp):
            if s - k >= 0 and not mask[s - k]:
                w[s - k] = max(w[s - k], 1.0 - k / ramp)
            if e - 1 + k < len(w) and not mask[e - 1 + k]:
                w[e - 1 + k] = max(w[e - 1 + k], 1.0 - k / ramp)
    return w


def attach_hand(J, op, raw, side, extra_out=0.0):
    """J [T,22,3] (floor-aligned), op [T,7] (floor-aligned) -> (J', info).

    Palm target: side face of the proxy box (long axis excluded) chosen by FACE_RULE
    at the first contact frame; in-face position = box centre; PALM_SURF +
    ATTACH_GAP (+extra_out) outside the face.
    """
    name, dims, c_local = proxy_box(raw)
    half = 0.5 * dims
    Rm = Rotation.from_quat(op[:, [1, 2, 3, 0]]).as_matrix()
    tb = op[:, 4:7] + np.einsum("tij,j->ti", Rm, c_local)
    mask = contact_mask(raw, side)
    if not mask.any():
        return J, {"frames": 0}
    w = gate_weights(mask)
    s_i, e_i, p_i = _ARM[side]
    fa = int(np.flatnonzero(mask)[0])
    long_ax = int(np.argmax(half))
    cands = [(i, s) for i in range(3) if i != long_ax for s in (1.0, -1.0)]
    if FACE_RULE == "lateral":
        lat = J[fa, 17] - J[fa, 16]                     # body right (R_Shoulder - L_Shoulder)
        ref = lat if side == "right" else -lat
    else:
        ref = J[fa, s_i] - tb[fa]
    ax, sg = max(cands, key=lambda c: float(np.dot(Rm[fa] @ (c[1] * np.eye(3)[c[0]]), ref)))
    p_rel = np.zeros(3)
    p_rel[ax] = sg * (half[ax] + PALM_SURF + ATTACH_GAP + extra_out)
    tgt = tb + np.einsum("tij,j->ti", Rm, p_rel)
    P0 = J[:, p_i].copy()
    Pt = (1.0 - w)[:, None] * P0 + w[:, None] * tgt
    out = J.copy()
    u_prev, clamped, reach = None, 0, []
    for t in np.flatnonzero(w > 0):
        S, E = J[t, s_i], J[t, e_i]
        L1, L2 = np.linalg.norm(E - S), np.linalg.norm(P0[t] - E)
        v = Pt[t] - S
        D = np.linalg.norm(v)
        Dmax = L1 + L2 - 1e-3
        if D > Dmax:
            v *= Dmax / D
            D = Dmax
            clamped += 1
        d = v / D
        a_ = (L1 ** 2 - L2 ** 2 + D ** 2) / (2 * D)
        h = np.sqrt(max(L1 ** 2 - a_ ** 2, 0.0))
        C = S + a_ * d
        down = np.array([0.0, 0.0, -1.0])
        dn = down - np.dot(down, d) * d
        if ELBOW_MODE == "keep_swivel" and np.linalg.norm(dn) > 1e-3:
            # original swivel angle about gravity, measured on the ORIGINAL circle (axis S->P0)
            d0 = P0[t] - S
            d0 = d0 / (np.linalg.norm(d0) + 1e-12)
            u0 = (E - S) - np.dot(E - S, d0) * d0
            dn0 = down - np.dot(down, d0) * d0
            if np.linalg.norm(u0) > 1e-4 and np.linalg.norm(dn0) > 1e-3:
                dn0 = dn0 / np.linalg.norm(dn0)
                sd0 = np.cross(d0, dn0)
                phi = np.arctan2(np.dot(u0, sd0), np.dot(u0, dn0))
                dn = dn / np.linalg.norm(dn)
                u = np.cos(phi) * dn + np.sin(phi) * np.cross(d, dn)
            else:
                u = u_prev if u_prev is not None else dn / np.linalg.norm(dn)
        else:
            e_perp = (E - C) - np.dot(E - C, d) * d
            if np.linalg.norm(e_perp) < 1e-4:
                e_perp = u_prev if u_prev is not None else np.cross(d, [0.0, 0.0, 1.0])
            u = ELBOW_DOWN * dn / (np.linalg.norm(dn) + 1e-9) + e_perp / (np.linalg.norm(e_perp) + 1e-12)
            u = u / (np.linalg.norm(u) + 1e-12)
        u_prev = u
        out[t, e_i] = C + h * u
        out[t, p_i] = S + v
        reach.append(D / (L1 + L2))
    info = {"proxy": name, "dims": dims, "face": (ax, sg), "p_rel": p_rel, "first_contact": fa,
            "frames": int((w > 0).sum()), "clamped": clamped, "reach_med": float(np.median(reach)),
            "target": np.where((w > 0)[:, None], tgt, np.nan), "mask": mask, "w": w,
            "palm_move_cm": float(np.median(np.linalg.norm(out[mask, p_i] - P0[mask], axis=1)) * 100)}
    return out, info


def load(seq_id, robot_height, data_dir=DATA, hand_point="wrist", attach_hand_to_object=False):
    """`seq_id` like "pickup_table__alcohol_0__000" -> dict (see loaders/__init__).

    Whole clip, untrimmed: the approach before `window` is part of the pickup.
    Human and object are floor-aligned together (see module doc).
    """
    raw = read_raw(seq_id, data_dir)
    hd = raw["human_data"]
    fr = contact_fracs(raw)
    J = smplx_joints(hd, hand_point=hand_point)
    fl = floor_z(J)
    J[:, :, 2] -= fl
    op = obj_pose(raw["obj_data"])
    op[:, 6] -= fl
    attach = None
    if attach_hand_to_object:
        side = hand_mode(fr)
        if side in ("left", "right"):
            J, attach = attach_hand(J, op, raw, side, extra_out=0.054 if hand_point == "wrist" else 0.0)
            print(f"  attach_hand[{side}]: face {attach['face']} frames {attach['frames']} clamped {attach['clamped']} "
                  f"reach_med {attach['reach_med']:.2f} palm moved {attach['palm_move_cm']:.1f} cm (median, contact frames)")
    h = stature(hd)
    print(f"  {seq_id}: {len(J)}f@{hd.get('mocap_frame_rate', 30)} floor {fl:+.3f} stature {h:.3f} "
          f"(pred {float(hd['predicted_body_height']):.2f}) pelvis-z {J[:, 0, 2].min():.2f}.."
          f"{J[:, 0, 2].max():.2f} obj-z rest {np.percentile(op[:, 6], 5):.2f} "
          f"window {window(raw)} hand {hand_mode(fr)}")
    return {
        "human_joints": J,
        "demo_joints": "smplx",
        "obj_pose": op,
        "object": object_id(raw),
        "scale": robot_height / h,
        "fps": float(hd.get("mocap_frame_rate", 30)),
        # GRAIL-only extras (ignored by pipeline.load_motion_data):
        "window": window(raw),
        "side": hand_mode(fr),
        "contact_fracs": fr,
        "floor_z": fl,
        "attach": attach,
        "stature": h,
        "pred_height": float(hd["predicted_body_height"]),
        "hand_point": hand_point,
    }
