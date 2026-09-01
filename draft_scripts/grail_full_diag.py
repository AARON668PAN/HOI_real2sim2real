"""Per-clip diagnostics for a full v9 batch: SQP vs final joint-limit frames per arm joint (in-window),
object centre in the robot root frame at the median contact frame, and human-side attach info.
Usage: python draft_scripts/grail_full_diag.py <out_dir> <seq_list> <csv_out>"""
import sys, json, csv, numpy as np
sys.path.insert(0, "draft_scripts")
from grail_ik_v8 import arm_limits
from scipy.spatial.transform import Rotation as Rot
out_dir, seqs, csv_out = sys.argv[1], [l.strip() for l in open(sys.argv[2]) if l.strip()], sys.argv[3]
lim_cache = {}
rows = []
for s in seqs:
    try:
        m = json.load(open(f"{out_dir}/{s}_meta.json")); a, b = m["window"]
        xml = f"retargeting/models/hu_d04/hu_d04_31dof_w_{m['proxy']}.xml"
        if xml not in lim_cache: lim_cache[xml] = arm_limits(xml, "right")
        lo, hi = lim_cache[xml]
        f = np.load(f"{out_dir}/{s}.npz"); g = np.load(f"{out_dir}_sqp/{s}.npz")
        qa_f = f["qpos"][a:b, 31:38]; qa_s = g["qpos"][a:b, 31:38]
        tol = 0.02
        lf = ((qa_f <= lo + tol) | (qa_f >= hi - tol)).sum(0); ls = ((qa_s <= lo + tol) | (qa_s >= hi - tol)).sum(0)
        w = f["gate_w"] if "gate_w" in f else np.ones(len(f["qpos"]))
        idx = np.where(w[a:b] > 0.5)[0] + a
        t = int(np.median(idx)) if len(idx) else (a + b) // 2
        q = f["qpos"][t]; Rr = Rot.from_quat(q[[4,5,6,3]]).as_matrix()
        # heading-only root frame (yaw), x fwd y left z up
        yaw = np.arctan2(Rr[1,0], Rr[0,0]); Ry = Rot.from_euler("z", yaw).as_matrix()
        o_rel = Ry.T @ (q[38:41] - q[0:3])
        hs = m.get("proxy", "").replace("grailbox_", "").split("x")
        rows.append(dict(seq=s, a=a, b=b, t=t, n=b - a, obj_x=round(o_rel[0], 3), obj_y=round(o_rel[1], 3), obj_z=round(o_rel[2], 3),
                         obj_zabs=round(q[40], 3), face=str(m.get("ik_face", f["ik_face"].tolist() if "ik_face" in f else "")),
                         **{f"lf_{i}": int(v) for i, v in enumerate(lf)}, **{f"ls_{i}": int(v) for i, v in enumerate(ls)}, err=""))
    except Exception as e:
        rows.append(dict(seq=s, err=repr(e)[:120]))
keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "seq", k))
with open(csv_out, "w") as fh:
    wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
ok = [r for r in rows if not r["err"]]
print(f"rows {len(rows)} ok {len(ok)}")
J = ["sh_pitch","sh_roll","sh_yaw","elbow","wr_yaw","wr_pitch","wr_roll"]
LF = np.array([[r[f"lf_{i}"] for i in range(7)] for r in ok]); LS = np.array([[r[f"ls_{i}"] for i in range(7)] for r in ok])
print("clips >10 limit frames  FINAL:", dict(zip(J, (LF > 10).sum(0))))
print("clips >10 limit frames  SQP  :", dict(zip(J, (LS > 10).sum(0))))
print("clips any joint >10: final", int((LF.max(1) > 10).sum()), " sqp", int((LS.max(1) > 10).sum()), " both", int(((LF.max(1) > 10) & (LS.max(1) > 10)).sum()))
ox = np.array([[r["obj_x"], r["obj_y"], r["obj_z"]] for r in ok]); bad = LF.max(1) > 10
for nm, v in zip(["obj_x fwd", "obj_y left", "obj_z above root"], ox.T):
    print(f"{nm:18s} pass med {np.median(v[~bad]):+.3f}  fail med {np.median(v[bad]):+.3f}")
