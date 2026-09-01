"""Sanity check of the GRAIL carve: schema, contact all-ones, palm->box distance at the first/mid/last carved frame."""
import sys, os, json, glob, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from HOI.utils.fk import ForwardKinematics
from HOI.utils.paths import URDF
from scipy.spatial.transform import Rotation as Rot
man = json.load(open("data/manifests/grail_carve.json")); fk = ForwardKinematics(URDF)
def sdf(pts, q, half):
    bR = Rot.from_quat(q[:, [42, 43, 44, 41]]).as_matrix(); loc = np.einsum("tji,tj->ti", bR, pts - q[:, 38:41]); out = np.abs(loc) - half
    return np.linalg.norm(np.maximum(out, 0), axis=1) + np.minimum(out.max(1), 0)
first, mid, last, stance, T, bad = [], [], [], [], [], []
for c in man["clips"]:
    z = np.load(c["path"]); q = np.asarray(z["qpos"], float); ct = np.asarray(z["contact"]); ft = np.asarray(z["feet"])
    ok = q.shape[1] == 45 and ct.shape == (len(q), 2) and ft.shape == (len(q), 4) and float(z["fps"]) == 30.0 and ct[:, 1].min() == 1.0 and ct[:, 0].max() == 0.0 and len(q) == c["frames"]
    if not ok: bad.append(c["name"])
    with torch.no_grad(): pos, rot = fk.from_qpos(torch.as_tensor(q, dtype=torch.float32))
    pos, rot = pos.numpy(), rot.numpy(); palm = pos[:, 31] + np.einsum("tij,j->ti", rot[:, 31], [0, 0, -0.115])
    d = sdf(palm, q, 0.5 * np.asarray(c["dims"])) * 100
    first.append(d[0]); mid.append(d[len(d) // 2]); last.append(d[-1]); stance.append(ft.mean()); T.append(len(q))
f = lambda v: f"med {np.median(v):.2f} p90 {np.percentile(v, 90):.2f} max {np.max(v):.2f}"
print(f"clips {len(man['clips'])} schema-bad {len(bad)} {bad[:3]}")
print(f"frames med {np.median(T):.0f} p10 {np.percentile(T,10):.0f} p90 {np.percentile(T,90):.0f}; stance frac med {np.median(stance):.2f} p10 {np.percentile(stance,10):.2f}")
print(f"palm POINT -> box surface (cm; palm surface is 1.7 cm in front): first frame {f(first)} | mid {f(mid)} | last {f(last)}")
for thr in [3, 5, 8]:
    print(f"  frames with palm point > {thr} cm off the box: first {sum(np.array(first) > thr)}  mid {sum(np.array(mid) > thr)}  last {sum(np.array(last) > thr)}")
