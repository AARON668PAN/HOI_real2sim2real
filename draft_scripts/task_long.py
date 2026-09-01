"""Long designed task by chaining 120-frame windows: hold -> lift DZ over LIFT_S -> lateral DY over LAT_S.
Each window is conditioned on its frame-0 body pose (window 0: a held-out clip; later: the previous window's
last grip-IK'ed frame) and on the designed object anchors (every 30 frames + last); the object keeps the
frame-0 welded attitude (TASK_LEVEL=0 semantics). Output: one continuous clip, grip-IK (palm) applied.

    MUJOCO_GL=egl python draft_scripts/task_long.py <ckpt> <pack> <out_prefix> [DY DZ LIFT_S LAT_S]
env: TASK_OBJS, TASK_HAND, TASK_OBJ_Z, TASK_TAKE, TASK_BATCH (start-clip selection, as task_pass)"""
import ctypes, os, sys, json
os.environ["MUJOCO_GL"] = "egl"; os.environ["PYOPENGL_PLATFORM"] = "egl"
from OpenGL import EGL
if not hasattr(EGL, "EGLDeviceEXT"): EGL.EGLDeviceEXT = ctypes.c_void_p
import numpy as np, torch, mujoco, imageio.v2 as imageio
HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HOID); sys.path.insert(0, os.path.join(HOID, "draft_scripts"))
from dataset.loader import make_loader, canonicalize_window
from dataset import representation as R
from HOI.model.cond import build_cond_mask
from HOI.model.process import create_gaussian_diffusion
from HOI.utils.fk import HAND_BODIES
from retargeting.utils.fakebox import PALM_OFF, VARIANTS
from sample_fixab import XML_DIR, build, stamp
from sample_blend import blend_object
from grip_ik_render import grip_ik_palm
from task_pass_frame0 import frame0_clear
CKPT, PACK, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
DY, DZ, LIFT_S, LAT_S = [float(v) for v in (sys.argv[4:8] or [-0.5, 0.25, 1.0, 7.0])]
W = 120; T_lift = int(LIFT_S * 30); T_lat = int(LAT_S * 30); T_tot = T_lift + T_lat
dev = "cuda"; state = torch.load(CKPT, map_location=dev); net = build(state.get("mode", "native"), dev); net.load_state_dict(state["model"]); net.eval()
ev = make_loader(PACK, "test", batch_size=int(os.environ.get("TASK_BATCH", "256")), window=W, train=False, num_workers=0); ds = ev.dataset; b = next(iter(ev))
WANT = tuple(os.environ.get("TASK_OBJS", "fakebox_cube").split(","))
idx = [i for i, n in enumerate(b["name"]) if ds.objects.get(n) in WANT or str(ds.objects.get(n, "")).startswith(WANT)]
hand = os.environ.get("TASK_HAND")
if hand: idx = [i for i in idx if ("left" if b["wrist_contact"][i][0, 0] > 0.5 else "right") == hand]
lo, hi = (float(v) for v in os.environ.get("TASK_OBJ_Z", "0.9,1.2").split(",")); pref = os.environ.get("TASK_TAKE")
if pref: idx.sort(key=lambda i: pref not in b["name"][i])
picked = None
for i in idx:
    raw0 = ds.denormalize(b["motion"][i].to(dev)); z0 = float(raw0[0, R.OBJ_TRANS][2])
    if not (lo <= z0 <= hi): continue
    q0 = R.decode(raw0[:1], b["obj_ref_rot"][i].to(dev))["qpos"][0].cpu().numpy().astype(float); ob = ds.objects[b["name"][i]]
    if frame0_clear(os.path.join(XML_DIR, f"hu_d04_31dof_w_{ob}.xml"), q0, "left" if b["wrist_contact"][i][0, 0] > 0.5 else "right"): picked = i; break
if picked is None: raise SystemExit("no clean start clip")
i = picked; name = b["name"][i]; obj = ds.objects[name]; hold_side = 0 if b["wrist_contact"][i][0, 0] > 0.5 else 1
dims = VARIANTS.get(obj, tuple(float(v) / 1000 for v in obj[9:].split("x")) if obj.startswith("grailbox_") else (0.08, 0.08, 0.08))
print(f"[long] start pose from {name} (object {obj}, {'left' if hold_side == 0 else 'right'} hand)  task: lift {DZ*100:.0f} cm in {LIFT_S}s, lateral {DY*100:+.0f} cm (y, +left) in {LAT_S}s -> {T_tot} frames, {int(np.ceil((T_tot - 1) / (W - 1)))} windows")
raw = ds.denormalize(b["motion"][i].to(dev)).clone()
q_full0 = R.decode(raw[:1], b["obj_ref_rot"][i].to(dev))["qpos"][0]          # global frame = clip canonical frame
A = q_full0[38:41].clone()
def sstep(n): s = torch.linspace(0, 1, n, device=dev); return s * s * (3 - 2 * s)
zpath = torch.cat([A[2] + DZ * sstep(T_lift), torch.full((T_lat,), A[2] + DZ, device=dev)])
ypath = torch.cat([torch.full((T_lift,), A[1], device=dev), A[1] + DY * sstep(T_lat)])
path = torch.stack([A[0].expand(T_tot), ypath, zpath], 1)                                 # [T_tot, 3] global
bps, ref_rot6d_clip, text = b["bps"][i:i + 1].to(dev), None, b["text_emb"][i:i + 1].to(dev)
diffusion = create_gaussian_diffusion(respacing="ddim100"); fk = net.fk.to(dev)
def yaw_off(q0):
    m = R._quat_wxyz_to_mat(q0[None, 3:7])[0]; yaw = torch.atan2(m[1, 0], m[0, 0]); off = q0[0:3].clone(); off[2] = 0; return yaw, off
def rz(yaw):
    c, s = torch.cos(yaw), torch.sin(yaw); return torch.stack([torch.stack([c, -s, torch.zeros_like(c)]), torch.stack([s, c, torch.zeros_like(c)]), torch.tensor([0., 0., 1.], device=dev)])
def to_global(qc, yaw, off):
    Rz = rz(yaw); out = qc.clone(); out[:, 0:3] = qc[:, 0:3] @ Rz.T + off; out[:, 38:41] = qc[:, 38:41] @ Rz.T + off
    out[:, 3:7] = R._mat_to_quat_wxyz(Rz @ R._quat_wxyz_to_mat(qc[:, 3:7])); out[:, 41:45] = R._mat_to_quat_wxyz(Rz @ R._quat_wxyz_to_mat(qc[:, 41:45])); return out
K = int(os.environ.get("TASK_OVERLAP", "30"))          # frames of the previous output imposed (inpainting) at the head of each later window
pose_sl = slice(R.ROOT_POS.start, R.JOINT_COS.stop)
q_glob_flat = None; q_raw_flat = None; diag = []; t0 = 0; w = 0
while q_glob_flat is None or len(q_glob_flat) < T_tot:
    if w > 0:
        t0 = min(len(q_glob_flat) - K, T_tot - W)
        known = q_glob_flat[t0:t0 + K]; qwin = torch.cat([known, known[-1:].expand(W - K, -1)])
        yaw, off = yaw_off(known[0]); qc = canonicalize_window(qwin.cpu()).to(dev)
        raw_w = R.encode(qc, feet=torch.ones(W, 4, device=dev), fk=fk).to(dev).float(); ref = R.object_ref_rot(qc).to(dev)
    else:
        raw_w = raw.clone(); yaw, off = torch.zeros((), device=dev), torch.zeros(3, device=dev); ref = b["obj_ref_rot"][i].to(dev)
    seg = path[t0:t0 + W]; Tw = len(seg); seg_c = (seg - off) @ rz(yaw)
    task = raw_w[:Tw].clone(); task[:, R.OBJ_TRANS] = seg_c; task[:, R.OBJ_ROT6D] = raw_w[0, R.OBJ_ROT6D][None].expand(Tw, -1)
    x_known = ((task - ds.mean.to(dev)) / ds.std.to(dev))[None]; m = torch.ones(1, Tw, device=dev)
    cm = build_cond_mask(x_known, m, waypoint_every=30, start_pose=True, start_pose_drop=0.0)
    rm = torch.ones_like(x_known); rm[:, 0, pose_sl] = 0.0
    if w > 0: rm[:, :K, pose_sl] = 0.0                    # keep the already-generated head fixed while denoising
    torch.manual_seed(7 + w)
    with torch.no_grad():
        out = diffusion.sample(net, x_known.shape, dev, x_known=x_known, cond_mask=cm, text_emb=text, guidance=1.0, replace_known=True, replace_mask=rm, bps=bps, obj_ref_rot6d=R._mat_to_6d(ref[None]))
    anchors = sorted(set([0] + list(range(29, Tw, 30)) + [Tw - 1])); gen = ds.denormalize(out[0])
    miss = ((gen[anchors][:, R.OBJ_TRANS] - task[anchors][:, R.OBJ_TRANS]).norm(dim=-1) * 100)
    fp, fr = net._fk_from_repr(gen[None]); pp = fp[0, :, HAND_BODIES[hold_side]] + torch.einsum("tij,j->ti", fr[0, :, HAND_BODIES[hold_side]], PALM_OFF.to(dev))
    own = ((gen[:, R.OBJ_TRANS] - pp).norm(dim=-1) * 100)
    raw_out = blend_object(gen, task, anchors); dec = R.decode(raw_out, ref); q_t = dec["qpos"].to(dev)
    holds = torch.zeros(Tw, 2, dtype=torch.bool, device=dev); holds[:, hold_side] = True
    q_fix, targets = grip_ik_palm(fk, q_t, dec["obj_trans"].to(dev), dec["obj_rot"].to(dev), holds, dims)
    pos, rot = fk(q_fix[:, :3], q_fix[:, 3:7], q_fix[:, 7:38]); pt = pos[:, HAND_BODIES[hold_side]] + torch.einsum("tij,j->ti", rot[:, HAND_BODIES[hold_side]], PALM_OFF.to(dev)); dd = (pt - targets[:, hold_side]).norm(dim=-1) * 100
    nk = K if w > 0 else 0
    print(f"[long] window {w} frames {t0}..{t0 + Tw - 1} (new from {t0 + nk}): model-obj vs anchors p50 {miss.median():.1f} max {miss.max():.1f} cm | palm vs own obj p50 {own[nk:].median():.1f} max {own[nk:].max():.1f} | grip-IK palm->face p50 {dd[nk:].median():.1f} max {dd[nk:].max():.1f} cm")
    diag.append(dict(window=w, t0=t0, frames=Tw, anchor_miss_p50=float(miss.median()), anchor_miss_max=float(miss.max()), own_palm_p50=float(own[nk:].median()), own_palm_max=float(own[nk:].max()), gripik_p50=float(dd[nk:].median()), gripik_max=float(dd[nk:].max())))
    qg = to_global(q_fix, yaw, off); qrg = to_global(q_t, yaw, off)
    if w == 0: q_glob_flat, q_raw_flat = qg, qrg
    else: q_glob_flat = torch.cat([q_glob_flat[:t0 + K], qg[K:]]); q_raw_flat = torch.cat([q_raw_flat[:t0 + K], qrg[K:]])
    w += 1
q_glob = [q_glob_flat]; q_raw_glob = [q_raw_flat]
q = torch.cat(q_glob).cpu().numpy().astype(np.float64); qr = torch.cat(q_raw_glob).cpu().numpy().astype(np.float64); T = len(q)
dq = np.abs(np.diff(q[:, 7:38], axis=0)).max(1) * 30; v_obj = np.linalg.norm(np.diff(q[:, 38:41], axis=0), axis=1) * 30 * 100
print(f"[long] total {T} frames ({T/30:.1f} s); object speed max {v_obj.max():.1f} cm/s mean(lateral) {v_obj[T_lift:].mean():.1f} cm/s; joint speed max {dq.max():.2f} rad/s (at window seams {[float(dq[k-1].round(2)) for k in range(W-1, T, W-1)]})")
np.savez(OUT + ".npz", q=q, q_raw=qr, task_obj=path.cpu().numpy(), name=name, obj=obj, hold="left" if hold_side == 0 else "right", gt_q0=q_full0.cpu().numpy(), diag=json.dumps(diag))
xml = os.path.join(XML_DIR, f"hu_d04_31dof_w_{obj}.xml"); mdl = mujoco.MjModel.from_xml_path(xml); mdl.vis.global_.offwidth = max(int(mdl.vis.global_.offwidth), 640); mdl.vis.global_.offheight = max(int(mdl.vis.global_.offheight), 480)
dat = mujoco.MjData(mdl); r = mujoco.Renderer(mdl, 480, 640, max_geom=4000); cam = mujoco.MjvCamera(); cam.distance, cam.azimuth, cam.elevation = 3.0, 140.0, -12.0
look = q[0, 0:3].copy(); look[2] = 0.8; wr = imageio.get_writer(OUT + ".mp4", fps=30, codec="libx264", output_params=["-crf", "24"], macro_block_size=1)
for t in range(T):
    dat.qpos[:] = q[t]; mujoco.mj_forward(mdl, dat); look[:2] += 0.08 * (q[t, 0:2] - look[:2]); cam.lookat[:] = look; r.update_scene(dat, camera=cam)
    wr.append_data(stamp(r.render(), [f"{obj} {'left' if hold_side == 0 else 'right'} hand  lift {DZ*100:.0f} cm / lateral {abs(DY)*100:.0f} cm over {LAT_S:.0f} s", f"t {t}/{T-1}  window {min(t // (W - 1), w - 1)}"]))
wr.close(); print(f"[long] wrote {OUT}.mp4")
