"""Scan GRAIL pickup_table clips for object rotation during the hold (raw recon obj_R, right hand).

Per clip, relative to the FIRST CONTACT frame a: rot_max = max geodesic angle of R_a^T R_t over contact frames,
tilt_max = max angle between the world-up direction expressed in the object frame at t vs a (object tilting),
yaw_max = max rotation about the world vertical (rot with tilt removed), w_max_deg_s = max per-frame angular speed.
usage: python retargeting/scripts/grail_rot_scan.py [--manifest ...] [--out data/manifests/grail_rotation.csv] [--procs 48]
"""
import argparse, csv, json, os, sys
from multiprocessing import Pool
import numpy as np
from scipy.spatial.transform import Rotation
HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, HOID)
REACH = "--reach" in sys.argv


def one(seq):
    from retargeting.loaders import grail
    try:
        raw = grail.read_raw(seq)
        R = np.asarray(raw["obj_data"]["obj_R"], float)
        mask = grail.contact_mask(raw, "right")
        fr = np.flatnonzero(mask)
        if len(fr) < 10:
            return dict(seq=seq, n=int(len(fr)))
        a = int(fr[0]); Ra = R[a]
        rel = np.einsum("ji,tjk->tik", Ra, R[fr])                       # R_a^T R_t
        rot = np.degrees(np.linalg.norm(Rotation.from_matrix(rel).as_rotvec(), axis=1))
        up_a = Ra.T @ np.array([0, 0, 1.0]); up_t = np.einsum("tji,j->ti", R[fr], np.array([0, 0, 1.0]))
        tilt = np.degrees(np.arccos(np.clip(up_t @ up_a, -1, 1)))
        # yaw about world vertical: heading of the object's x axis projected on the ground
        hx = np.einsum("tij,j->ti", R[fr], np.array([1.0, 0, 0]))[:, :2]; hx0 = (Ra @ np.array([1.0, 0, 0]))[:2]
        yaw = np.degrees(np.abs(np.arctan2(hx[:, 1], hx[:, 0]) - np.arctan2(hx0[1], hx0[0]))); yaw = np.minimum(yaw, 360 - yaw)
        step = np.degrees(np.linalg.norm(Rotation.from_matrix(np.einsum("tji,tjk->tik", R[fr[:-1]], R[fr[1:]])).as_rotvec(), axis=1)) * 30
        out = dict(seq=seq, n=int(len(fr)), rot_max=round(float(rot.max()), 1), rot_p90=round(float(np.percentile(rot, 90)), 1), rot_end=round(float(rot[-1]), 1),
                   tilt_max=round(float(tilt.max()), 1), yaw_max=round(float(yaw.max()), 1), w_max_deg_s=round(float(step.max()), 1))
        if REACH:   # arm reach needed to put the palm on the object's side face (attach_hand target), fraction of arm length
            d = grail.load(seq, 1.613, hand_point="palm", attach_hand_to_object=True)
            info = d.get("attach") or {}
            out.update(reach_med=round(float(info.get("reach_med", float("nan"))), 3), clamped=int(info.get("clamped", -1)))
        return out
    except Exception as e:
        return dict(seq=seq, err=str(e)[:80])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=os.path.join(HOID, "data/manifests/grail_table_onehand.json"))
    ap.add_argument("--out", default=os.path.join(HOID, "data/manifests/grail_rotation.csv"))
    ap.add_argument("--procs", type=int, default=48)
    ap.add_argument("--reach", action="store_true", help="also compute attach-hand reach ratio (SMPL-X forward, ~3 s/clip)")
    args = ap.parse_args()
    man = json.load(open(args.manifest)); entries = man if isinstance(man, list) else man.get("entries", man)
    seqs = [e["seq"] if isinstance(e, dict) else e for e in entries]
    with Pool(args.procs) as pool:
        rows = pool.map(one, seqs, chunksize=8)
    keys = ["seq", "n", "rot_max", "rot_p90", "rot_end", "tilt_max", "yaw_max", "w_max_deg_s", "reach_med", "clamped", "err"]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows: w.writerow({k: r.get(k, "") for k in keys})
    ok = [r for r in rows if "rot_max" in r]
    print(f"{len(ok)}/{len(seqs)} scanned -> {args.out}")


if __name__ == "__main__":
    main()
