"""Are the wrist POSITION HEADS ([84:177], world metres, supervision channels the model predicts) consistent with the
angles it also predicts? At the given waypoint frames, compare: head wrist vs GT wrist, FK(angles) wrist vs GT wrist,
head wrist vs FK wrist. Replace sampling.   python draft_scripts/head_consistency.py <ckpt> <pack> [n]"""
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
from HOI.utils.fk import ForwardKinematics, HAND_BODIES
from HOI.utils.paths import URDF
from sample_fixab import build
ckpt, pack = sys.argv[1], sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 12
dev = "cuda"; state = torch.load(ckpt, map_location=dev); net = build(state.get("mode", "native"), dev, (state.get("recipe_dict") or {}).get("model")); net.load_state_dict(state["model"]); net.eval()
ds = HOIDataset(pack, "test", window=120, train=False); names = sorted({n for n, t0 in ds.index if t0 == 0})
rng = np.random.default_rng(0); sel = [names[i] for i in sorted(rng.choice(len(names), min(N, len(names)), replace=False))]
ds.index = [(n, 0) for n in sel]; b = next(iter(DataLoader(ds, batch_size=len(sel), shuffle=False, num_workers=0)))
x_gt = b["motion"].to(dev); m = b["mask"].float().to(dev)
cm = build_cond_mask(x_gt, m, waypoint_every=30, start_pose=True, start_pose_drop=0.0)
diffusion = create_gaussian_diffusion(respacing="ddim100"); torch.manual_seed(123)
with torch.no_grad():
    xs = diffusion.sample(net, x_gt.shape, dev, x_known=x_gt, cond_mask=cm, text_emb=b["text_emb"].to(dev), guidance=1.0, replace_known=True, bps=b["bps"].to(dev), obj_ref_rot6d=b["obj_ref_rot6d"].to(dev))
ref = b["obj_ref_rot"].to(dev); fk = ForwardKinematics(URDF); rows = []
for i, name in enumerate(b["name"]):
    valid = int(m[i].sum().item()); anchors = sorted(set([0] + list(range(29, valid, 30)) + [valid - 1]))
    hand = int(b["wrist_contact"][i][:valid].max(0).values.argmax()); wb = HAND_BODIES[hand]
    raw = ds.denormalize(xs[i])[:valid]; gt = ds.denormalize(x_gt[i])[:valid]
    head = raw[:, R.GLOBAL_P].reshape(valid, R.N_GLOBAL, 3)[:, wb - 1]; head_gt = gt[:, R.GLOBAL_P].reshape(valid, R.N_GLOBAL, 3)[:, wb - 1]
    q = R.decode(raw, ref[i])["qpos"]; qg = R.decode(gt, ref[i])["qpos"]
    with torch.no_grad():
        p, _ = fk.from_qpos(q[:, :45].float().cpu()); pg, _ = fk.from_qpos(qg[:, :45].float().cpu())
    fkw = p[:, wb].to(dev); fkw_gt = pg[:, wb].to(dev)
    obj = raw[:, R.OBJ_TRANS]; a = anchors
    d = lambda u, v: (np.linalg.norm((u - v).cpu().numpy(), axis=1) * 100)
    rows.append(dict(name=name, head_vs_gt=d(head[a], head_gt[a]).mean(), fk_vs_gt=d(fkw[a], fkw_gt[a]).mean(), head_vs_fk=d(head[a], fkw[a]).mean(),
                     head_vs_fk_all=d(head, fkw).mean(), fkgt_check=d(fkw_gt, head_gt).mean(),
                     head_obj_off=d(head[a], obj[a]).mean(), gt_obj_off=d(head_gt[a], obj[a]).mean()))
    r = rows[-1]; print(f"  {name[:34]:34s} @anchors: head-vs-GT {r['head_vs_gt']:5.1f}  FK(angles)-vs-GT {r['fk_vs_gt']:5.1f}  head-vs-FK {r['head_vs_fk']:5.1f} (all frames {r['head_vs_fk_all']:4.1f})  wrist->obj: head {r['head_obj_off']:4.1f} GT {r['gt_obj_off']:4.1f}  [GT head==FK check {r['fkgt_check']:.1f}]")
print("MED " + " ".join(f"{k}={np.median([r[k] for r in rows]):.1f}" for k in ["head_vs_gt", "fk_vs_gt", "head_vs_fk", "head_vs_fk_all", "head_obj_off", "gt_obj_off", "fkgt_check"]))
