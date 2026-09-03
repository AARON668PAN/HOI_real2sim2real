"""GRAIL selection policy: pickup_table recons -> data/manifests/grail_table_onehand.json.

Scope (2026-08-31): tabletop pickup only, strictly one hand. pickup_ground is
excluded outright (kneeling: pelvis/height median 0.20, every clip below the
HU_D04 floor); the terrain classes have no hand-object contact.

One-hand rule (loaders.grail.contact_fracs / hand_mode): inside the annotated
interaction window, exactly one hand touches the object on >= 10 % of the
frames and the other on < 10 %. Two-hand and no-contact clips are dropped.

No pelvis-height filter is applied here. `pelvis_frac` is recorded per entry
as (min pelvis-joint z - floor) / stature, i.e. AFTER the loader's floor
alignment and against the SMPL-X body actually posed (1.721 m mean body) --
the raw trans_z / predicted_body_height number of the 08-27 scan was pushed
down 0.15..0.23 m by the un-aligned floor. The threshold table is printed so
the cut can be made at solve time (`solve_grail --pelvis-min`) with the
numbers in view; 0.465 is the omomo-calibrated HU_D04 floor.

Workers only read the pkl; the SMPL-X forward pass runs once per clip in the
main process (GPU if present, one cached model per clip length).

    python -m retargeting.scripts.select_grail [--jobs 8] [--limit N]
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter
from multiprocessing import Pool

import numpy as np

_HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _HOID)

from retargeting.loaders import grail  # noqa: E402

CATEGORY = "pickup_table"
OUT = os.path.join(_HOID, "data/manifests/grail_table_onehand.json")
PELVIS_MARKS = (0.35, 0.40, 0.45, 0.465, 0.48, 0.50)
_SMPLX_KEYS = ("poses", "betas", "trans", "left_hand_pose", "right_hand_pose",
               "gender", "mocap_frame_rate", "predicted_body_height")


def _scan(path):
    """Everything that needs only the pkl; SMPL-X inputs are passed back for the GPU."""
    seq = os.path.basename(path)[:-4]
    try:
        raw = grail.read_raw(seq)
    except Exception as e:                      # noqa: BLE001 -- report, keep going
        return {"seq": seq, "err": f"{type(e).__name__}: {str(e)[:60]}"}
    hd, od = raw["human_data"], raw["obj_data"]
    a, b = grail.window(raw)
    fr = grail.contact_fracs(raw)
    ev = raw.get("eval_data") or {}
    obj = grail.object_id(raw)
    table = (raw.get("scene_data") or {}).get("table") or {}
    return {
        "seq": seq,
        "category": CATEGORY,
        "obj": obj,
        "obj_class": obj.rsplit("_", 1)[0],
        "side": grail.hand_mode(fr),
        "frames": len(hd["trans"]),
        "fps": int(hd.get("mocap_frame_rate", 30)),
        "window": [a, b],
        "contact_frac": {"L": round(fr["L"], 3), "R": round(fr["R"], 3)},
        "pred_height": round(float(hd["predicted_body_height"]), 3),
        "obj_scale": round(float(np.asarray(od["obj_scale"]).ravel()[0]), 3),
        "obj_t_rest": [round(float(x), 3) for x in np.asarray(od["obj_t"])[0]],
        "table_pos": [round(float(x), 3) for x in np.asarray(table.get("pos", []))],
        "table_size": [round(float(x), 3) for x in np.asarray(table.get("size", []))],
        "eval": {k: round(float(v), 4) for k, v in ev.items()},
        "_hd": {k: hd[k] for k in _SMPLX_KEYS if k in hd},
    }


def _pose_stats(row):
    """SMPL-X forward -> floor, stature, floor-aligned pelvis / object heights."""
    hd = row.pop("_hd")
    J = grail.smplx_joints(hd)
    fl = grail.floor_z(J)
    h = grail.stature(hd)
    row["floor_z"] = round(fl, 3)
    row["stature"] = round(h, 3)
    row["pelvis_min"] = round(float(J[:, 0, 2].min() - fl), 3)
    row["pelvis_frac"] = round(float(J[:, 0, 2].min() - fl) / h, 3)
    row["obj_z_rest"] = round(row["obj_t_rest"][2] - fl, 3)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(grail.DATA, CATEGORY, "recon", "*.pkl")))
    if not files:
        raise SystemExit(f"no recon pkl under {grail.DATA}/{CATEGORY} -- wrong path, fail here")
    if args.limit:
        files = files[: args.limit]
    with Pool(args.jobs) as pool:
        rows = pool.map(_scan, files, chunksize=8)

    errs = [r for r in rows if "err" in r]
    modes = Counter(r["side"] for r in rows if "err" not in r)
    entries = [_pose_stats(r) for r in rows if r.get("side") in ("left", "right")]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(entries, open(args.out, "w"), indent=1)

    print(f"[select_grail] {len(files)} {CATEGORY} recons: {dict(modes)}, "
          f"{len(errs)} load errors")
    for r in errs[:5]:
        print(f"    {r['seq']}: {r['err']}")
    print(f"  one-hand kept: {len(entries)} -> {args.out}")
    print(f"  side: {dict(Counter(e['side'] for e in entries))}")
    print(f"  objects: {len({e['obj'] for e in entries})} assets / "
          f"{len({e['obj_class'] for e in entries})} classes; "
          f"top: {dict(Counter(e['obj_class'] for e in entries).most_common(8))}")
    win = np.array([e["window"][1] - e["window"][0] for e in entries]) / 30.0
    print(f"  window length s: median {np.median(win):.2f}  p10 {np.percentile(win, 10):.2f}  "
          f"p90 {np.percentile(win, 90):.2f}")
    fl = np.array([e["floor_z"] for e in entries])
    oz = np.array([e["obj_z_rest"] for e in entries])
    print(f"  floor_z raw: median {np.median(fl):+.3f}  range {fl.min():+.3f}..{fl.max():+.3f}; "
          f"object rest height above floor: median {np.median(oz):.2f}  "
          f"p10 {np.percentile(oz, 10):.2f}  p90 {np.percentile(oz, 90):.2f}")
    pf = np.array([e["pelvis_frac"] for e in entries])
    print(f"  pelvis_frac (floor-aligned pelvis min / stature): median {np.median(pf):.3f}; kept at")
    for th in PELVIS_MARKS:
        print(f"    >= {th:.3f}: {(pf >= th).sum():5d}")


if __name__ == "__main__":
    main()
