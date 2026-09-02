"""Does the model's OWN object respond to the given object anchors?
Same clips, same noise seed, two runs: GT anchors vs anchors shifted by SM_SHIFT (metres, canonical
frame; ramped 0->1 over the first 30 frames so the frame-0 grasp stays consistent). Reports, per corpus,
the projection of the own-object displacement onto the imposed displacement (1 = follows, 0 = ignores),
the residual, the palm response, and own-object miss at anchor vs mid frames on the unshifted run.
    python draft_scripts/anchor_response.py <ckpt.pt> <pack_dir> [n_per_corpus]   env SM_SHIFT="0.2,0,0" SM_SPLIT=test"""
import ctypes, os, sys, json
os.environ["MUJOCO_GL"] = "egl"; os.environ["PYOPENGL_PLATFORM"] = "egl"
from OpenGL import EGL
if not hasattr(EGL, "EGLDeviceEXT"): EGL.EGLDeviceEXT = ctypes.c_void_p
import numpy as np, torch
from torch.utils.data import DataLoader
HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HOID); sys.path.insert(0, os.path.join(HOID, "draft_scripts"))
from dataset.loader import HOIDataset
from dataset import representation as R
from HOI.model.cond import build_cond_mask
from HOI.model.process import create_gaussian_diffusion
from HOI.utils.fk import ForwardKinematics
from HOI.utils.paths import URDF
from sample_fixab import build
ckpt, pack = sys.argv[1], sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 12
shift = torch.tensor([float(v) for v in os.environ.get("SM_SHIFT", "0.2,0,0").split(",")])
grail = {c["name"] for c in json.load(open(os.path.join(HOID, "data/manifests/grail_carve.json")))["clips"]}
def corpus(n): return "omomo" if n.startswith("sub") else ("grail" if n in grail else "bones")
dev = "cuda"; state = torch.load(ckpt, map_location=dev); net = build(state.get("mode", "native"), dev, (state.get("recipe_dict") or {}).get("model")); net.load_state_dict(state["model"]); net.eval()
ds = HOIDataset(pack, os.environ.get("SM_SPLIT", "test"), window=120, train=False); names = sorted({n for n, t0 in ds.index if t0 == 0})
sel = []
for c in ["omomo", "bones", "grail"]:
    cn = [n for n in names if corpus(n) == c]; rng = np.random.default_rng(0); sel += [cn[i] for i in sorted(rng.choice(len(cn), min(N, len(cn)), replace=False))]
ds.index = [(n, 0) for n in sel]; b = next(iter(DataLoader(ds, batch_size=len(sel), shuffle=False, num_workers=0)))
x_gt = b["motion"].to(dev); m = b["mask"].float().to(dev); T = x_gt.shape[1]
# invert the per-dim affine normalisation without touching loader internals
mu = ds.denormalize(torch.zeros(1, x_gt.shape[-1], device=dev))[0]; sc = ds.denormalize(torch.ones(1, x_gt.shape[-1], device=dev))[0] - mu
normalize = lambda raw: (raw - mu) / sc
raw_gt = ds.denormalize(x_gt); ramp = torch.clamp(torch.arange(T, device=dev) / 30.0, 0, 1)[None, :, None]
raw_sh = raw_gt.clone(); raw_sh[..., R.OBJ_TRANS] = raw_sh[..., R.OBJ_TRANS] + ramp * shift.to(dev)
x_sh = normalize(raw_sh)
cm = build_cond_mask(x_gt, m, waypoint_every=30, start_pose=True, start_pose_drop=0.0, waypoint_rot=os.environ.get("SM_WP_ROT", "1") != "0")   # SM_WP_ROT=0: position-only waypoints (waypoint_pos recipe)
if os.environ.get("SM_DENSE") == "1": cm[:, :, R.OBJ_TRANS.start:(R.OBJ_ROT6D.stop if os.environ.get("SM_WP_ROT", "1") != "0" else R.OBJ_TRANS.stop)] = 0.0   # GT object given on every frame (position only under SM_WP_ROT=0)
diffusion = create_gaussian_diffusion(respacing="ddim100"); outs = []
for xk in (x_gt, x_sh):
    torch.manual_seed(123)
    with torch.no_grad():
        outs.append(diffusion.sample(net, x_gt.shape, dev, wp_guidance=float(os.environ.get("SM_WPG", "1")), x_known=xk, cond_mask=cm, text_emb=b["text_emb"].to(dev), guidance=1.0, replace_known=os.environ.get("SM_REPLACE") == "1", bps=b["bps"].to(dev), obj_ref_rot6d=b["obj_ref_rot6d"].to(dev)))
ref = b["obj_ref_rot"].to(dev); fk = ForwardKinematics(URDF); rows = []
dec = lambda x, i, valid: R.decode(ds.denormalize(x[i])[:valid], ref[i])["qpos"].cpu().numpy().astype(np.float64)
for i, name in enumerate(b["name"]):
    valid = int(m[i].sum().item()); anchors = sorted(set([0] + list(range(29, valid, 30)) + [valid - 1])); mid = [t for t in range(valid) if t not in anchors]
    q_k = dec(x_gt, i, valid); q_ks = dec(x_sh, i, valid); q0 = dec(outs[0], i, valid); q1 = dec(outs[1], i, valid)
    hand = int(b["wrist_contact"][i][:valid].max(0).values.argmax()); wb = 31 if hand == 1 else 24
    def palm(q):
        with torch.no_grad(): p, r = fk.from_qpos(torch.as_tensor(q[:, :45], dtype=torch.float32))
        return (p[:, wb] + torch.einsum("tij,j->ti", r[:, wb], torch.tensor([0, 0, -0.115]))).numpy()
    a = np.array(anchors[1:]); d_giv = q_ks[a, 38:41] - q_k[a, 38:41]; d_own = q1[a, 38:41] - q0[a, 38:41]; p0, p1, pk = palm(q0), palm(q1), palm(q_k); d_palm = p1[a] - p0[a]
    palm_anchor = np.linalg.norm(p0[anchors] - pk[anchors], axis=1) * 100; palm_anchor_s = np.linalg.norm(p1[a] - (pk[a] + d_giv), axis=1) * 100
    g2 = (d_giv ** 2).sum(1); resp = (d_own * d_giv).sum(1) / g2; presp = (d_palm * d_giv).sum(1) / g2
    resid = np.linalg.norm(d_own - d_giv, axis=1) * 100
    miss = np.linalg.norm(q0[:, 38:41] - q_k[:, 38:41], axis=1) * 100; miss_s = np.linalg.norm(q1[:, 38:41] - q_ks[:, 38:41], axis=1) * 100
    rows.append(dict(c=corpus(name), name=name, resp=float(resp.mean()), resp_first=float(resp[0]), resp_last=float(resp[-1]), palm_resp=float(presp.mean()),
                     resid_cm=float(resid.mean()), miss_anchor_cm=float(miss[anchors].mean()), miss_mid_cm=float(miss[mid].mean()), miss_anchor_shifted_cm=float(miss_s[anchors].mean()), palm_anchor_cm=float(palm_anchor.mean()), palm_anchor_shifted_cm=float(palm_anchor_s.mean())))
    r = rows[-1]; print(f"  {r['c']:6s} {name[:28]:28s} resp {r['resp']:.2f} (first {r['resp_first']:.2f} last {r['resp_last']:.2f}) palm_resp {r['palm_resp']:.2f} resid {r['resid_cm']:.1f}cm miss anchor/mid {r['miss_anchor_cm']:.1f}/{r['miss_mid_cm']:.1f} shifted-anchor miss {r['miss_anchor_shifted_cm']:.1f} palm@anchor {r['palm_anchor_cm']:.1f}/{r['palm_anchor_shifted_cm']:.1f}")
for c in ["omomo", "bones", "grail"]:
    rr = [r for r in rows if r["c"] == c]
    if rr: print(f"MED {c:6s} n={len(rr):2d} shift={shift.tolist()} " + " ".join(f"{k}={np.median([r[k] for r in rr]):.2f}" for k in ["resp", "resp_first", "resp_last", "palm_resp", "resid_cm", "miss_anchor_cm", "miss_mid_cm", "miss_anchor_shifted_cm", "palm_anchor_cm", "palm_anchor_shifted_cm"]))
