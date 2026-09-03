"""Held-out rollouts of a waypoint_pos checkpoint on the merged pack, N clips per corpus.
GT position waypoints (start pose + object position every 30 frames + last), everything else
generated, plain sampling (no in-loop optimisation): this measures the model. Writes GT|sample
mp4s, a first/mid/last montage and grip/object metrics (medians per corpus as MED lines).
    MUJOCO_GL=egl python HOI/sample/sample_merged.py <ckpt.pt> <pack_dir> <out_dir> [n_per_corpus]   env SM_NOVIDEO=1 SM_SPLIT=test"""
import ctypes, os, sys, json
os.environ["MUJOCO_GL"] = "egl"; os.environ["PYOPENGL_PLATFORM"] = "egl"
from OpenGL import EGL
if not hasattr(EGL, "EGLDeviceEXT"): EGL.EGLDeviceEXT = ctypes.c_void_p
import numpy as np, torch, imageio.v2 as imageio
from torch.utils.data import DataLoader
from PIL import Image, ImageDraw
HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, HOID); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset.loader import HOIDataset
from dataset import representation as R
from HOI.model.cond import build_cond_mask
from HOI.model.process import create_gaussian_diffusion
from HOI.utils.fk import ForwardKinematics
from HOI.utils.paths import URDF
from hoid_common import XML_DIR, build, render_pair
ckpt, pack, out = sys.argv[1], sys.argv[2], sys.argv[3]; N = int(sys.argv[4]) if len(sys.argv) > 4 else 3
grail = {c["name"] for c in json.load(open(os.path.join(HOID, "data/manifests/grail_carve.json")))["clips"]}
def corpus(n): return "omomo" if n.startswith("sub") else ("grail" if n in grail else "bones")
dev = "cuda"; state = torch.load(ckpt, map_location=dev); net = build(state.get("mode", "native"), dev, (state.get("recipe_dict") or {}).get("model")); net.load_state_dict(state["model"]); net.eval()
ds = HOIDataset(pack, os.environ.get("SM_SPLIT", "test"), window=120, train=False); names = sorted({n for n, t0 in ds.index if t0 == 0})
sel = []
for c in ["omomo", "bones", "grail"]:
    cn = [n for n in names if corpus(n) == c]; rng = np.random.default_rng(0); sel += [cn[i] for i in sorted(rng.choice(len(cn), min(N, len(cn)), replace=False))]
ds.index = [(n, 0) for n in sel]; b = next(iter(DataLoader(ds, batch_size=len(sel), shuffle=False, num_workers=0)))
x_gt = b["motion"].to(dev); m = b["mask"].float().to(dev)
cm = build_cond_mask(x_gt, m, waypoint_every=30, start_pose=True, start_pose_drop=0.0, waypoint_rot=False)
diffusion = create_gaussian_diffusion(respacing="ddim20"); torch.manual_seed(123)
with torch.no_grad():
    xs = diffusion.sample(net, x_gt.shape, dev, x_known=x_gt, cond_mask=cm, text_emb=b["text_emb"].to(dev), bps=b["bps"].to(dev), obj_ref_rot6d=b["obj_ref_rot6d"].to(dev))
meta = json.load(open(os.path.join(pack, "meta.json")))["seqs"]; os.makedirs(out, exist_ok=True); ref = b["obj_ref_rot"].to(dev)
fk = ForwardKinematics(URDF); rows = []; tiles = []
for i, name in enumerate(b["name"]):
    obj = meta[name]["object"]; xml = os.path.join(XML_DIR, f"hu_d04_31dof_w_{obj}.xml"); valid = int(m[i].sum().item())
    anchors = sorted(set([0] + list(range(29, valid, 30)) + [valid - 1]))
    q_gt = R.decode(ds.denormalize(x_gt[i])[:valid], ref[i])["qpos"].cpu().numpy().astype(np.float64)
    q_s = R.decode(ds.denormalize(xs[i])[:valid], ref[i])["qpos"].cpu().numpy().astype(np.float64)
    hand = int(b["wrist_contact"][i][:valid].max(0).values.argmax()); wb = 31 if hand == 1 else 24
    with torch.no_grad():
        pg, rg = fk.from_qpos(torch.as_tensor(q_gt[:, :45], dtype=torch.float32)); ps, rs = fk.from_qpos(torch.as_tensor(q_s[:, :45], dtype=torch.float32))
    palm = lambda p, r: (p[:, wb] + torch.einsum("tij,j->ti", r[:, wb], torch.tensor([0, 0, -0.115]))).numpy()
    d_gt = np.linalg.norm(palm(pg, rg) - q_gt[:, 38:41], axis=1) * 100; d_s = np.linalg.norm(palm(ps, rs) - q_s[:, 38:41], axis=1) * 100
    anchor_miss = np.linalg.norm(q_s[anchors, 38:41] - q_gt[anchors, 38:41], axis=1) * 100
    obj_err = np.linalg.norm(q_s[:, 38:41] - q_gt[:, 38:41], axis=1) * 100; root_err = np.linalg.norm(q_s[:, :3] - q_gt[:, :3], axis=1) * 100
    joint_err = np.degrees(np.abs(q_s[:, 7:38] - q_gt[:, 7:38]).mean(1)); vel = np.abs(np.diff(q_s[:, 7:38], axis=0)).max(1) * 30
    c = corpus(name); path = os.path.join(out, f"{c}_{i}_{obj[:20]}.mp4"); NOVID = os.environ.get("SM_NOVIDEO") == "1"
    if not NOVID: render_pair(xml, q_gt, q_s, path, f"{c} {obj[:16]} {name[:22]}", ("GT", "model"))
    palm_anchor = np.linalg.norm(palm(ps, rs)[anchors] - palm(pg, rg)[anchors], axis=1) * 100
    rows.append(dict(corpus=c, name=name, object=obj, frames=valid, hand="right" if hand == 1 else "left", palm_obj_gt_cm=round(float(d_gt.mean()), 2), palm_ownobj_model_cm=round(float(d_s.mean()), 2),
                     own_grip_drift_cm=round(float(np.abs(d_s - d_gt).mean()), 2), anchor_miss_cm=round(float(anchor_miss.mean()), 2), anchor_miss_max_cm=round(float(anchor_miss.max()), 2), palm_anchor_miss_cm=round(float(palm_anchor.mean()), 2),
                     obj_err_cm=round(float(obj_err.mean()), 2), root_err_cm=round(float(root_err.mean()), 2), joint_err_deg=round(float(joint_err.mean()), 2), vel_max_rad_s=round(float(vel.max()), 2), video=os.path.relpath(path, HOID)))
    if not NOVID: rd = imageio.get_reader(path); n = rd.count_frames(); fr = [rd.get_data(t) for t in (0, n // 2, n - 1)]; rd.close(); tiles.append((f"{c} {name[:26]}", fr))
    print(f"  {c:6s} {name[:30]:30s} palm->obj GT {d_gt.mean():.1f} model {d_s.mean():.1f} (drift {np.abs(d_s-d_gt).mean():.1f}) | anchor miss {anchor_miss.mean():.1f}/{anchor_miss.max():.1f} cm | obj err {obj_err.mean():.1f} cm  root {root_err.mean():.1f} cm  joints {joint_err.mean():.1f} deg  vmax {vel.max():.1f}", flush=True)
json.dump(rows, open(os.path.join(out, "metrics.json"), "w"), indent=1)
for c in ["omomo", "bones", "grail"]:
    rr = [r for r in rows if r["corpus"] == c]
    if rr: print(f"MED {c:6s} n={len(rr):2d} " + " ".join(f"{k}={np.median([r[k] for r in rr]):.1f}" for k in ["palm_obj_gt_cm", "palm_ownobj_model_cm", "own_grip_drift_cm", "anchor_miss_cm", "anchor_miss_max_cm", "palm_anchor_miss_cm", "obj_err_cm", "root_err_cm", "joint_err_deg", "vel_max_rad_s"]), flush=True)
if not tiles: sys.exit(0)
tw, th = tiles[0][1][0].shape[1] // 2, tiles[0][1][0].shape[0] // 2; cols = 3
img = Image.new("RGB", (cols * (tw + 4) + 4, len(tiles) * (th + 20) + 4), (30, 30, 30)); dr = ImageDraw.Draw(img)
for r_, (lab, fr) in enumerate(tiles):
    dr.text((4, 4 + r_ * (th + 20)), lab + "   (GT | model)  first / mid / last", fill=(255, 220, 150))
    for j, f in enumerate(fr): img.paste(Image.fromarray(f).resize((tw, th)), (4 + j * (tw + 4), 20 + r_ * (th + 20)))
img.save(os.path.join(out, "montage.png")); print("montage", img.size)
