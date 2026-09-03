"""Left-hand proximity to the proxy box on solved v9 clips (two-hand leak check).
Per clip, in the lock window: robot left wrist / left palm point distance to the box surface (min, median,
fraction of frames within 8/12 cm) and the human (SMPL-X) left wrist distance. Usage:
python retargeting/scripts/grail_twohand_scan.py <out_dir> <seq_list> <csv_out>"""
import sys, os, json, csv, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from HOI.utils.fk import ForwardKinematics
from HOI.utils.paths import URDF
from scipy.spatial.transform import Rotation as Rot
out_dir, seqs, csv_out = sys.argv[1], [l.strip() for l in open(sys.argv[2]) if l.strip()], sys.argv[3]
fk = ForwardKinematics(URDF); LW, RW = 24, 31
def sdf(pts, q, half):
    bR = Rot.from_quat(q[:, [42, 43, 44, 41]]).as_matrix(); loc = np.einsum("tji,tj->ti", bR, pts - q[:, 38:41]); out = np.abs(loc) - half
    return np.linalg.norm(np.maximum(out, 0), axis=1) + np.minimum(out.max(1), 0)
rows = []
for s in seqs:
    try:
        m = json.load(open(f"{out_dir}/{s}_meta.json")); a, b = m["window"]; half = 0.5 * np.asarray(m["dims"])
        z = np.load(f"{out_dir}/{s}.npz"); q = np.asarray(z["qpos"], float); hj = np.asarray(z["human_joints"], float)
        with torch.no_grad(): pos, rot = fk.from_qpos(torch.as_tensor(q[:, :45], dtype=torch.float32))
        pos, rot = pos.numpy(), rot.numpy()
        lw = pos[:, LW]; lp = lw + np.einsum("tij,j->ti", rot[:, LW], [0, 0, -0.115]); rp = pos[:, RW] + np.einsum("tij,j->ti", rot[:, RW], [0, 0, -0.115])
        D_lw, D_lp = sdf(lw, q, half) * 100, sdf(lp, q, half) * 100
        d_lw, d_lp, d_rp = D_lw[a:b], D_lp[a:b], sdf(rp, q, half)[a:b] * 100
        d_hl = sdf(hj[:, 20], q, half)[a:b] * 100 if hj.shape[0] == len(q) else np.full(b - a, np.nan)
        d_hr = sdf(hj[:, 21], q, half)[a:b] * 100 if hj.shape[0] == len(q) else np.full(b - a, np.nan)
        rows.append(dict(seq=s, n=b - a, lw_min=round(d_lw.min(), 1), lw_med=round(np.median(d_lw), 1), lp_min=round(d_lp.min(), 1), lp_med=round(np.median(d_lp), 1),
                         lp_frac8=round((d_lp <= 8).mean(), 2), lp_frac12=round((d_lp <= 12).mean(), 2), lw_frac15=round((d_lw <= 15).mean(), 2),
                         rp_med=round(np.median(d_rp), 1), all_lp_min=round(D_lp.min(), 1), all_lp_argmin=int(D_lp.argmin()), all_lp_n10=int((D_lp <= 10).sum()), all_lw_min=round(D_lw.min(), 1), all_lw_n10=int((D_lw <= 10).sum()), all_hl_min=round(np.nanmin(sdf(hj[:, 20], q, half) * 100), 1) if hj.shape[0] == len(q) else np.nan, hl_min=round(np.nanmin(d_hl), 1), hl_med=round(np.nanmedian(d_hl), 1), hr_med=round(np.nanmedian(d_hr), 1), err=""))
    except Exception as e:
        rows.append(dict(seq=s, err=repr(e)[:150]))
keys = ["seq","n","lw_min","lw_med","lp_min","lp_med","lp_frac8","lp_frac12","lw_frac15","rp_med","all_lp_min","all_lp_argmin","all_lp_n10","all_lw_min","all_lw_n10","all_hl_min","hl_min","hl_med","hr_med","err"]
with open(csv_out, "w") as fh:
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
ok = [r for r in rows if not r["err"]]; print(f"rows {len(rows)} ok {len(ok)} errs {[r['err'] for r in rows if r['err']][:2]}")
for k in ["lw_min","lw_med","lp_min","lp_med","hl_min","hl_med"]:
    v = np.array([r[k] for r in ok], float); v = v[~np.isnan(v)]; print(f"{k:8s} p10 {np.percentile(v,10):.1f} p25 {np.percentile(v,25):.1f} med {np.median(v):.1f} p75 {np.percentile(v,75):.1f}")
print("WHOLE CLIP:")
for thr in [5, 8, 10, 12, 15]:
    print(f"  left palm min <= {thr} cm anywhere: {sum(r['all_lp_min'] <= thr for r in ok)}   left wrist: {sum(r['all_lw_min'] <= thr for r in ok)}   human left wrist: {sum(r['all_hl_min'] <= thr for r in ok)}   palm<=10cm for >=5 frames: {sum(r['all_lp_n10'] >= 5 for r in ok)}")
print("IN WINDOW:")
for thr in [5, 8, 10, 12, 15]:
    print(f"robot left palm min <= {thr} cm: {sum(r['lp_min'] <= thr for r in ok)}   frac(<=8cm) >= 0.1: {sum(r['lp_frac8'] >= 0.1 for r in ok)}   human left wrist min <= {thr}: {sum(r['hl_min'] <= thr for r in ok)}")
