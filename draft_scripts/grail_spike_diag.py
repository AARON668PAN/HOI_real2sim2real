"""Where do joint-speed spikes come from? For each clip: frame of max |dq| (arm, in window) in the final and SQP
solutions, attach contact-mask segments/gaps, distance from the spike frame to the nearest mask transition.
Usage: python draft_scripts/grail_spike_diag.py <out_dir> <seq_list> <csv_out> [procs]"""
import sys, os, json, csv, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
out_dir, seqs, csv_out = sys.argv[1], [l.strip() for l in open(sys.argv[2]) if l.strip()], sys.argv[3]
procs = int(sys.argv[4]) if len(sys.argv) > 4 else 32
def one(s):
    try:
        from retargeting.loaders import grail
        m = json.load(open(f"{out_dir}/{s}_meta.json")); a, b = m["window"]
        from retargeting.configs import RobotConfig
        d = grail.load(s, RobotConfig(robot_type="hu_d04").ROBOT_HEIGHT, hand_point="palm", attach_hand_to_object=True)
        info = d["attach"]; mk = np.asarray(info["mask"]).astype(bool)
        tr = np.where(np.diff(mk.astype(int)) != 0)[0] + 1
        segs = int((np.diff(np.r_[0, mk.astype(int)]) == 1).sum())
        f = np.load(f"{out_dir}/{s}.npz")["qpos"]; g = np.load(f"{out_dir}_sqp/{s}.npz")["qpos"]
        def spike(q):
            dq = np.abs(np.diff(q[a:b, 31:38], axis=0)).max(1) * 30.0
            i = int(dq.argmax()); return i + a + 1, float(dq[i])
        tf, vf = spike(f); ts, vs = spike(g)
        dist = int(np.abs(tr - tf).min()) if len(tr) else -1
        dq_h = np.linalg.norm(np.diff(d["human_joints"][:, 21], axis=0), axis=1).max() * 30.0 if "human_joints" in d else -1
        return dict(seq=s, a=a, b=b, mask_frames=int(mk.sum()), segments=segs, transitions=" ".join(map(str, tr.tolist())), spike_t=tf, spike_v=round(vf, 2), sqp_spike_t=ts, sqp_spike_v=round(vs, 2), dist_to_transition=dist, human_wrist_vmax=round(float(dq_h), 2), err="")
    except Exception as e:
        return dict(seq=s, err=repr(e)[:150])
if __name__ == "__main__":
    with Pool(procs) as p: rows = p.map(one, seqs, chunksize=2)
    keys = ["seq","a","b","mask_frames","segments","transitions","spike_t","spike_v","sqp_spike_t","sqp_spike_v","dist_to_transition","human_wrist_vmax","err"]
    with open(csv_out, "w") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    ok = [r for r in rows if not r["err"]]; print(f"rows {len(rows)} ok {len(ok)}  errs: {[r['err'] for r in rows if r['err']][:3]}")
    if ok:
        seg = np.array([r["segments"] for r in ok]); dist = np.array([r["dist_to_transition"] for r in ok]); vs = np.array([r["sqp_spike_v"] for r in ok]); vf = np.array([r["spike_v"] for r in ok])
        same = np.array([abs(r["spike_t"] - r["sqp_spike_t"]) <= 3 for r in ok])
        print(f"mask segments: 1 -> {int((seg==1).sum())}, 2 -> {int((seg==2).sum())}, >=3 -> {int((seg>=3).sum())}")
        print(f"spike within 3 frames of a mask transition: {int((np.abs(dist)<=3).sum())}/{len(ok)};  within 12: {int((np.abs(dist)<=12).sum())}")
        print(f"final spike at same frame (+-3) as SQP spike: {int(same.sum())}/{len(ok)};  SQP spike v med {np.median(vs):.1f} final med {np.median(vf):.1f}")
        hv = np.array([r["human_wrist_vmax"] for r in ok]); print(f"human (attached) wrist speed max: med {np.median(hv):.2f} m/s p90 {np.percentile(hv,90):.2f}")
