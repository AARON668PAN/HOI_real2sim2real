"""Keep OMOMO clips that are a rigid carry. Do not rewrite object poses.

A keep clip: grab the object and walk. Reject if the box leans a lot in
the world, slides on the wrists, tumbles in the grip, or is being
fiddled with (in-hand yaw vs the wrist line).

Anchors while tuning: sub3_largebox_017 (tumble / 盘弄) should drop,
sub10_largebox_100 (short lift, almost no lean) should keep.

    cd HOID && python draft_scripts/filter_omomo_carry.py --object all
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HOID)

from retargeting.configs.data_type import SMPLH_DEMO_JOINTS  # noqa: E402
from retargeting.utils.mesh_utils import (  # noqa: E402
    load_intermimic_data,
    object_tilt_deg,
    object_yaw_deg,
)

FPS = 30.0
CONTACT_M = 0.15

# Drop if any of these fire. Tuned so 017 fails and 100 passes; see the
# printed anchors after a scan if you change the mesh or contact radius.
LIMITS = {
    "tilt_max": 15.0,          # deg. World pitch/roll of the rest-up axis.
    "inhand_tilt_span": 12.0,  # deg. Tilt range while a wrist is on the object.
    "slip_cm": 12.0,           # cm. p90 wrist drift in the object frame on a settled hold.
    "inhand_yaw_span": 40.0,   # deg. Object yaw vs the hip line while held.
    "held_frac": 0.25,         # Need a real carry, not a tap.
}


def _hip_heading(human, demo_joints):
    """Facing from the hip line, unwrap, rad about world +Z.

    Wrist-to-wrist heading swings when the arms fold; hips do not.
    """
    l_i, r_i = demo_joints.index("L_Hip"), demo_joints.index("R_Hip")
    right = human[:, r_i] - human[:, l_i]
    return np.unwrap(np.arctan2(right[:, 0], -right[:, 1]))


def _wrist_local(human, poses, demo_joints):
    """Both wrists in the object frame. poses is [qw,qx,qy,qz,x,y,z]."""
    Rm = R.from_quat(poses[:, :4], scalar_first=True)
    out = {}
    for key in ("L_Wrist", "R_Wrist"):
        w = human[:, demo_joints.index(key)]
        out[key] = Rm.inv().apply(w - poses[:, 4:7])
    return out


def score_clip(human, poses, obj_pts_local, demo_joints=SMPLH_DEMO_JOINTS, fps=FPS):
    """Kinematic carry scores. No retarget, no pose rewrite."""
    T = len(poses)
    tilt = object_tilt_deg(poses)
    yaw = np.unwrap(np.radians(object_yaw_deg(poses)))
    heading = _hip_heading(human, demo_joints)
    inhand_yaw = np.degrees(np.unwrap(yaw - heading))
    local = _wrist_local(human, poses, demo_joints)
    tree = cKDTree(np.asarray(obj_pts_local))
    on = {}
    for key, pts in local.items():
        d, _ = tree.query(pts)
        on[key] = d < CONTACT_M
    held = on["L_Wrist"] | on["R_Wrist"]
    both = on["L_Wrist"] & on["R_Wrist"]
    core = both if both.sum() >= 8 else held
    # Drop the first/last 10% of the hold so approach and release do not count as slip.
    if core.sum() >= 8:
        idx = np.where(core)[0]
        lo = idx[int(0.1 * len(idx))]
        hi = idx[int(0.9 * len(idx))]
        settled = np.zeros(T, dtype=bool)
        settled[lo : hi + 1] = core[lo : hi + 1]
    else:
        settled = core
    slip = []
    for key, pts in local.items():
        mask = settled & on[key]
        if mask.sum() >= 8:
            med = np.median(pts[mask], axis=0)
            drift = np.linalg.norm(pts[mask] - med, axis=1) * 100.0
            slip.append(float(np.percentile(drift, 90)))
    held_frac = float(held.mean()) if T else 0.0
    if held.sum() >= 8:
        tilt_span = float(np.ptp(tilt[held]))
        yaw_span = float(np.ptp(inhand_yaw[held]))
    else:
        tilt_span = float(np.ptp(tilt)) if T else 0.0
        yaw_span = float(np.ptp(inhand_yaw)) if T else 0.0
    return {
        "frames": int(T),
        "held_frac": round(held_frac, 3),
        "tilt_max": round(float(tilt.max()) if T else 0.0, 2),
        "inhand_tilt_span": round(tilt_span, 2),
        "slip_cm": round(max(slip) if slip else 0.0, 2),
        "inhand_yaw_span": round(yaw_span, 2),
    }


def decide(row, limits=LIMITS):
    """Return (keep, reasons). reasons is empty on a keep."""
    why = []
    if row["held_frac"] < limits["held_frac"]:
        why.append(f"held_frac {row['held_frac']:.2f}<{limits['held_frac']}")
    if row["tilt_max"] > limits["tilt_max"]:
        why.append(f"tilt_max {row['tilt_max']:.1f}>{limits['tilt_max']}")
    if row["inhand_tilt_span"] > limits["inhand_tilt_span"]:
        why.append(f"inhand_tilt_span {row['inhand_tilt_span']:.1f}>{limits['inhand_tilt_span']}")
    if row["slip_cm"] > limits["slip_cm"]:
        why.append(f"slip_cm {row['slip_cm']:.1f}>{limits['slip_cm']}")
    if row["inhand_yaw_span"] > limits["inhand_yaw_span"]:
        why.append(f"inhand_yaw_span {row['inhand_yaw_span']:.1f}>{limits['inhand_yaw_span']}")
    return (not why), why


_MESH_ROOTS = (
    Path(HOID) / "retargeting/models",
    Path(HOID).parent
    / "holosoma/src/holosoma_retargeting/holosoma_retargeting/models",
)


def _object_of(stem):
    """sub10_largebox_100 -> largebox."""
    parts = stem.split("_")
    return parts[1] if len(parts) >= 3 else stem


def _object_samples(obj_name, n=400):
    mesh_p = None
    for root in _MESH_ROOTS:
        cand = root / obj_name / f"{obj_name}.obj"
        if cand.exists():
            mesh_p = cand
            break
    if mesh_p is None:
        raise SystemExit(f"no mesh for {obj_name} under {_MESH_ROOTS}")
    mesh = trimesh.load(str(mesh_p), force="mesh")
    v = np.asarray(mesh.vertices, dtype=float)
    if len(v) > n:
        rng = np.random.default_rng(0)
        v = v[rng.choice(len(v), n, replace=False)]
    return v


def _scan(pts, samples_by_obj, label):
    rows = {}
    for i, p in enumerate(pts):
        obj = _object_of(p.stem)
        if obj not in samples_by_obj:
            samples_by_obj[obj] = _object_samples(obj)
        human, poses = load_intermimic_data(str(p))
        row = score_clip(human, poses, samples_by_obj[obj])
        row["object"] = obj
        ok, why = decide(row)
        row["keep"] = ok
        row["why"] = why
        rows[p.stem] = row
        if (i + 1) % 100 == 0 or i + 1 == len(pts):
            print(f"{label}: scored {i+1}/{len(pts)}", flush=True)
    return rows


def _write(out_dir, tag, rows):
    keep = sorted(n for n, r in rows.items() if r["keep"])
    drop = sorted(n for n, r in rows.items() if not r["keep"])
    payload = {"tag": tag, "limits": LIMITS, "n_keep": len(keep),
               "n_drop": len(drop), "n": len(rows), "rows": rows}
    json_p = out_dir / f"{tag}.json"
    keep_p = out_dir / f"{tag}_keep.txt"
    drop_p = out_dir / f"{tag}_drop.txt"
    json_p.write_text(json.dumps(payload, indent=2))
    keep_p.write_text("\n".join(keep) + ("\n" if keep else ""))
    drop_p.write_text("\n".join(drop) + ("\n" if drop else ""))
    return keep, drop, json_p, keep_p, drop_p


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--object", default="all",
                    help="OMOMO object family, or 'all'")
    ap.add_argument("--raw", default=os.path.join(HOID, "data/raw/omomo"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    raw = Path(args.raw)
    if args.object == "all":
        pts = list(sorted(raw.glob("*.pt")))
    else:
        pts = list(sorted(raw.glob(f"*_{args.object}_*.pt")))
    if not pts:
        raise SystemExit(f"no clips for {args.object} in {raw}")
    out_dir = Path(args.out or Path(HOID) / "experiments/drafts/omomo_retarget/carry_filter")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = _scan(pts, {}, args.object)
    keep, drop, json_p, keep_p, drop_p = _write(out_dir, args.object, rows)

    by_obj = {}
    for name, row in rows.items():
        by_obj.setdefault(row["object"], []).append(row)
    print(f"\nlimits {LIMITS}")
    print(f"{'object':14s}  keep   drop  total")
    for obj in sorted(by_obj, key=lambda o: -len(by_obj[o])):
        rs = by_obj[obj]
        k = sum(1 for r in rs if r["keep"])
        print(f"{obj:14s}  {k:4d}  {len(rs)-k:4d}  {len(rs):4d}")
    print(f"{'ALL':14s}  {len(keep):4d}  {len(drop):4d}  {len(rows):4d}")

    print("\nanchors")
    for name in ("sub3_largebox_017", "sub10_largebox_100",
                 "sub10_largebox_000", "sub3_largebox_003", "sub16_largebox_022"):
        if name not in rows:
            continue
        r = rows[name]
        flag = "KEEP" if r["keep"] else "DROP"
        print(f"  {flag}  {name}  tilt {r['tilt_max']:.1f}  "
              f"tiltΔ {r['inhand_tilt_span']:.1f}  slip {r['slip_cm']:.1f}  "
              f"yawΔ {r['inhand_yaw_span']:.1f}  held {r['held_frac']:.2f}  "
              f"{', '.join(r['why'])}")
    print(f"\nwrote {json_p}\n      {keep_p} ({len(keep)})\n      {drop_p} ({len(drop)})")


if __name__ == "__main__":
    main()
