"""Synthesize a NOVEL task: standing pass of a one-hand object from A to B.

No GT trajectory: the start pose (frame 0) comes from a real held-out clip so
the grasp is physical; the object waypoints are DESIGNED -- smoothstep from A
(the clip's frame-0 object position) to B = A + offset, with a small lift arc,
orientation held constant. The model invents the body and the in-between
object motion; output goes through the ramp blend.

    python draft_scripts/task_pass.py <ckpt> <pack> [dx dy dz seconds]
"""
import ctypes
import json
import os
import sys

os.environ["MUJOCO_GL"] = "egl"
os.environ["PYOPENGL_PLATFORM"] = "egl"
from OpenGL import EGL  # noqa: E402
if not hasattr(EGL, "EGLDeviceEXT"):
    EGL.EGLDeviceEXT = ctypes.c_void_p

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HOID)
sys.path.insert(0, os.path.join(HOID, "draft_scripts"))

from dataset.loader import make_loader                    # noqa: E402
from dataset import representation as R                   # noqa: E402
from HOI.model.cond import build_cond_mask                # noqa: E402
from HOI.model.process import create_gaussian_diffusion   # noqa: E402
from HOI.utils.fk import HAND_BODIES                      # noqa: E402
from sample_fixab import XML_DIR, build, stamp            # noqa: E402
from sample_blend import blend_object                     # noqa: E402

def frame0_clear(xml_path, q0, hold_side):
    """Geometric start-pose gate: the welded box must sit in FRONT of the
    body and clear of its axis at t=0. Contact-based checking is useless
    here -- the scene XMLs keep most robot geoms visual-only -- so this is
    a body-frame test: forward component > 0.10 m and horizontal distance
    from the root axis > 0.16 m ("behind the back" starts are exactly the
    box-through-thigh renders review caught)."""
    import numpy as np
    from scipy.spatial.transform import Rotation as _R
    root_xy = q0[0:2]
    yaw, pitch, roll = _R.from_quat([q0[4], q0[5], q0[6], q0[3]]).as_euler("zyx")
    rel = q0[38:40] - root_xy
    fwd = np.cos(yaw) * rel[0] + np.sin(yaw) * rel[1]
    # stance gate: shelf windows start mid-action (twisted low reaches);
    # demand an upright neutral stand -- root at standing height, torso
    # near-level -- so the task opens from a natural pose.
    upright = q0[2] > 0.82 and abs(pitch) < 0.18 and abs(roll) < 0.18
    return upright and fwd > 0.10 and np.linalg.norm(rel) > 0.16

WANT = tuple(os.environ.get("TASK_OBJS", "waterbottle,mug,wineglass,apple,camera,hammer").split(","))
CKPT, PACK = sys.argv[1], sys.argv[2]
DX, DY, DZ = [float(v) for v in (sys.argv[3:6] or [0.5, 0.0, 0.0])]
SECS = float(sys.argv[6]) if len(sys.argv) > 6 else 3.0
T = int(SECS * 30)

dev = "cuda"
state = torch.load(CKPT, map_location=dev)
net = build(state.get("mode", "native"), dev, (state.get("recipe_dict") or {}).get("model"))
net.load_state_dict(state["model"])
net.eval()
ev = make_loader(PACK, "test", batch_size=int(os.environ.get("TASK_BATCH", "64")), window=120, train=False, num_workers=0)
ds = ev.dataset
_it = iter(ev)
b = next(_it)
_pref = os.environ.get("TASK_TAKE")
if _pref:   # the pack is window-tiled (thousands of windows): walk the batches until the wanted take shows up
    while not any(_pref in n for n in b["name"]):
        try:
            b = next(_it)
        except StopIteration:
            raise SystemExit(f"TASK_TAKE={_pref}: no such take in the {os.environ.get('TASK_SPLIT', 'test')} split")
idx = [i for i, n in enumerate(b["name"]) if ds.objects.get(n) in WANT or str(ds.objects.get(n, "")).startswith(WANT)]   # exact or prefix (grailbox_*)
_hand = os.environ.get("TASK_HAND")            # "right" / "left": require the frame-0 hold on that hand
if _hand:
    idx = [i for i in idx if ("left" if b["wrist_contact"][i][0, 0] > 0.5 else "right") == _hand]
    if not idx:
        raise SystemExit(f"no {_hand}-hand {WANT} clip in the first test batch")
if not idx:
    raise SystemExit(f"no {WANT} clip in the first test batch")
zr = os.environ.get("TASK_OBJ_Z")
if zr:
    lo, hi = (float(v) for v in zr.split(","))
    keep = []
    for i in idx:
        z0 = float(ds.denormalize(b["motion"][i].to(dev))[0, R.OBJ_TRANS][2])
        if lo <= z0 <= hi:
            keep.append((i, z0))
    if not keep:
        raise SystemExit(f"no clip with frame-0 object z in [{lo},{hi}]")
    picked = None
    pref = os.environ.get("TASK_TAKE")     # substring preference on take name
    if pref:
        keep.sort(key=lambda t: pref not in b["name"][t[0]])
    for i, z0 in keep:
        raw0 = ds.denormalize(b["motion"][i].to(dev))
        nm = b["name"][i]
        ob = ds.objects[nm]
        q0 = R.decode(raw0[:1], b["obj_ref_rot"][i].to(dev))["qpos"][0]
        xmlp = os.path.join(XML_DIR, f"hu_d04_31dof_w_{ob}.xml")
        hold = "left" if b["wrist_contact"][i][0, 0] > 0.5 else "right"
        _mt = os.environ.get("TASK_MAX_TILT")          # degrees: require the frame-0 box to be near-level (min box axis vs gravity)
        if _mt:
            from scipy.spatial.transform import Rotation as _Rt
            _Rb = _Rt.from_quat(q0[[42, 43, 44, 41]].cpu().numpy()).as_matrix(); _tilt = float(np.degrees(np.arccos(np.abs(_Rb[2, :]).max())))
            if _tilt > float(_mt):
                print(f"[task] skip {nm[:48]}: frame-0 box tilt {_tilt:.0f} deg > {_mt}"); continue
            print(f"[task] frame-0 box tilt {_tilt:.0f} deg")
        if frame0_clear(xmlp, q0.cpu().numpy().astype(float), hold):
            picked = (i, z0)
            break
        print(f"[task] skip {nm[:48]}: box-body contact at frame 0")
    if picked is None:
        raise SystemExit("no clean-start clip in range")
    i, z0 = picked
    print(f"[task] frame-0 object z = {z0:.2f} m (clean start)")
else:
    i = idx[0]
name = b["name"][i]
obj = ds.objects[name]
print(f"[task] start pose from {name} (object: {obj})")

x0 = b["motion"][i].to(dev)
raw = ds.denormalize(x0).clone()
REF = b["obj_ref_rot"][i].to(dev)
REF6 = b["obj_ref_rot6d"][i:i + 1].to(dev)
_sq = os.environ.get("TASK_START_QPOS")     # 2026-09-03: a hand-picked / levelled start pose (level_start_pose.py npz) replaces the clip's frame 0
if _sq:
    from dataset.loader import canonicalize_window
    _qs = np.load(_sq, allow_pickle=True)["qpos"].astype(np.float32)
    _qc = canonicalize_window(torch.as_tensor(np.tile(_qs[None], (len(raw), 1))))
    raw = R.encode(_qc, feet=torch.ones(len(raw), 4), fk=ds.fk).to(dev)
    REF = R.object_ref_rot(_qc).to(dev)
    REF6 = R._mat_to_6d(REF[None])
    print(f"[task] start pose (frame 0) overridden from {_sq}")
if os.environ.get("TASK_HEAD_ZERO") == "1":
    # real-robot clips carry a tilted head (LIMX teleop: pitch 19 deg); the training
    # corpora keep the head at 0 and the model outputs exactly 0 -> a one-frame jump
    # after the imposed frame 0. Zero the head in the imposed start pose.
    from HOI.utils.fk import JOINT_NAMES as _JN
    for _hj in ("head_yaw_joint", "head_pitch_joint"):
        _k = _JN.index(_hj)
        raw[:, R.JOINT_SIN.start + _k] = 0.0
        raw[:, R.JOINT_COS.start + _k] = 1.0
    print("[task] head zeroed in the imposed start pose")
A = raw[0, R.OBJ_TRANS].clone()
rot0 = raw[0, R.OBJ_ROT6D].clone()
def smoothstep(a, b, T_):
    s_ = torch.linspace(0, 1, T_, device=dev)
    s_ = s_ * s_ * (3 - 2 * s_)
    return a + (b - a) * s_

profile = os.environ.get("TASK_PROFILE", "slide")
if profile == "liftmove":
    # Two explicit segments (review-shaped): phase 1 lifts DZ and pushes DX
    # FORWARD (canonical +x = body facing at t0 -- moves the box away from
    # the thigh) over TASK_LIFT_S seconds, so the frame-29 anchor sits at
    # the apex; phase 2 translates DY laterally at the lifted height. The
    # long phase-2 duration is what slows the carry down.
    t1 = min(T - 30, int(float(os.environ.get("TASK_LIFT_S", "1.0")) * 30))
    z = torch.cat([smoothstep(A[2], A[2] + DZ, t1),
                   torch.full((T - t1,), A[2] + DZ, device=dev)])
    x = torch.cat([smoothstep(A[0], A[0] + DX, t1),
                   torch.full((T - t1,), A[0] + DX, device=dev)])
    y = torch.cat([torch.full((t1,), A[1], device=dev),
                   smoothstep(A[1], A[1] + DY, T - t1)])
    traj = torch.stack([x, y, z], dim=1)
else:
    s = torch.linspace(0, 1, T, device=dev)
    s = s * s * (3 - 2 * s)                               # smoothstep
    off = torch.tensor([DX, DY, DZ], device=dev)
    traj = A[None] + s[:, None] * off[None]
    traj[:, 2] += 0.10 * torch.sin(np.pi * s)             # small lift arc
task = raw[:T].clone()
if len(task) < T:            # designed task can outlast the loader window
    task = torch.cat([task, task[-1:].expand(T - len(task), -1)], dim=0)
GT_MODE = os.environ.get("TASK_GT") == "1"
if not GT_MODE:
    task[:, R.OBJ_TRANS] = traj
# LEVEL the box: keep only the yaw of the frame-0 WORLD orientation so the
# cube travels parallel to the ground (welded frame-0 poses can be tilted).
if not GT_MODE:
    ref_m = REF
    Rw0 = R._6d_to_mat(rot0[None])[0] @ ref_m
    yaw0 = torch.atan2(Rw0[1, 0], Rw0[0, 0])
    cz, sz = torch.cos(yaw0), torch.sin(yaw0)
    Rlvl = torch.stack([torch.stack([cz, -sz, torch.zeros_like(cz)]),
                        torch.stack([sz, cz, torch.zeros_like(cz)]),
                        torch.tensor([0.0, 0.0, 1.0], device=dev)]) @ ref_m.T
    rot_lvl = R._mat_to_6d(Rlvl[None])[0]
    if os.environ.get("TASK_LEVEL", "1") != "0":
        task[:, R.OBJ_ROT6D] = rot_lvl[None].expand(T, -1)
    else:                       # keep the welded frame-0 attitude (in-dist)
        task[:, R.OBJ_ROT6D] = rot0[None].expand(T, -1)
x_known = ((task - ds.mean.to(dev)) / ds.std.to(dev))[None]

m = torch.ones(1, T, device=dev)
_wprot = os.environ.get("TASK_WP_ROT", "1") != "0"      # 0: position-only waypoints (waypoint_pos recipe), rotation generated
cm = build_cond_mask(x_known, m, waypoint_every=30, start_pose=True,
                     start_pose_drop=0.0, waypoint_rot=_wprot)
if os.environ.get("TASK_COND_DENSE") == "1":      # condition on the object on EVERY frame (dense-trained models); position only when TASK_WP_ROT=0
    cm[:, :, R.OBJ_TRANS.start:(R.OBJ_ROT6D.stop if _wprot else R.OBJ_TRANS.stop)] = 0.0
diffusion = create_gaussian_diffusion(respacing=os.environ.get("TASK_DDIM", "ddim100"))   # e.g. ddim20
# Impose ONLY the frame-0 body pose during denoising (the hand-object
# registration lives there); the object stays model-generated -- conditioned
# by the anchors in the input channels -- and is ramp-blended afterwards.
rm = torch.ones_like(x_known)
pose = slice(R.ROOT_POS.start, R.JOINT_COS.stop)
rm[:, 0, pose] = 0.0
_imp = os.environ.get("TASK_IMPOSE_ANCHORS", "0")
if _imp == "1":      # CHOIS-style: also pin the object anchors (trans+rot6d) during denoising
    _anch = sorted(set([0] + list(range(29, T, 30)) + [T - 1]))
    rm[:, _anch, slice(R.OBJ_TRANS.start, R.OBJ_ROT6D.stop if _wprot else R.OBJ_TRANS.stop)] = 0.0
elif _imp == "2":    # dense: the designed object path is known on EVERY frame -> impose it all (position only when TASK_WP_ROT=0)
    rm[:, :, slice(R.OBJ_TRANS.start, R.OBJ_ROT6D.stop if _wprot else R.OBJ_TRANS.stop)] = 0.0
torch.manual_seed(7)
_gs = float(os.environ.get("TASK_GUIDE", "0"))          # sampling-time guidance scale (0 = off)
_gkw = dict(guide_ds=ds, guide_scale=_gs, guide_steps=int(os.environ.get("TASK_GUIDE_STEPS", "10")),
            guide_mode=os.environ.get("TASK_GUIDE_MODE", "grad"),           # grad (eps correction) | opt (Adam on x0)
            guide_iters=int(os.environ.get("TASK_GUIDE_ITERS", "10")), guide_lr=float(os.environ.get("TASK_GUIDE_LR", "0.02")),
            guide_weights=dict(w_floor=1.0, w_way=float(os.environ.get("TASK_W_WAY", "0.3")), w_hand=float(os.environ.get("TASK_W_HAND", "1.0")),
                               w_lock=float(os.environ.get("TASK_W_LOCK", "0")),   # in-hand rigid lock vs frame 0
                               w_feet=float(os.environ.get("TASK_W_FEET", "0")),   # ankles pinned to frame 0
                               w_posture=float(os.environ.get("TASK_W_POSTURE", "0")),   # small pull of the waist toward default
                               posture_joints=tuple(os.environ.get("TASK_POSTURE_JOINTS", "waist").split(",")),
                               w_hold=float(os.environ.get("TASK_W_HOLD", "0")),         # legs keep their frame-0 angles
                               w_smooth=float(os.environ.get("TASK_W_SMOOTH", "0")),     # joint-velocity L1
                               w_root=float(os.environ.get("TASK_W_ROOT", "0")),         # root xy stays at frame 0
                               hand_side=0 if b["wrist_contact"][i][0, 0] > 0.5 else 1)) if _gs > 0 else {}
with torch.no_grad():
    out = diffusion.sample(net, x_known.shape, dev, wp_guidance=float(os.environ.get("SM_WPG", "1")), x_known=x_known, cond_mask=cm,
                           text_emb=b["text_emb"][i:i + 1].to(dev), guidance=1.0,
                           replace_known=True, replace_mask=rm,
                           bps=b["bps"][i:i + 1].to(dev),
                           obj_ref_rot6d=REF6, **_gkw)
anchors = sorted(set([0] + list(range(29, T, 30)) + [T - 1]))
gen = ds.denormalize(out[0])
if os.environ.get("TASK_DIAG", "1") != "0":
    from HOI.utils.fk import HAND_BODIES as _HB
    from retargeting.utils.fakebox import PALM_OFF as _PO
    go = gen[:, R.OBJ_TRANS]
    dv = (go[anchors] - task[anchors][:, R.OBJ_TRANS]) * 100
    pm = dv.norm(dim=-1)
    fp, fr = net._fk_from_repr(gen[None])
    hs = 0 if b["wrist_contact"][i][0, 0] > 0.5 else 1
    pp = fp[0, :, _HB[hs]] + torch.einsum("tij,j->ti", fr[0, :, _HB[hs]],
                                          _PO.to(dev))
    down = (go - pp).norm(dim=-1) * 100
    print(f"[diag] model-obj vs task anchors (pre-blend): "
          f"p50 {pm.median():.1f}  max {pm.max():.1f} cm")
    print("[diag]   per-anchor: " + "  ".join(f"{v:.0f}" for v in pm))
    print(f"[diag]   axis max |dx dy dz|: {dv[:, 0].abs().max():.0f} "
          f"{dv[:, 1].abs().max():.0f} {dv[:, 2].abs().max():.0f} cm")
    print(f"[diag] palm vs MODEL-OWN obj: p50 {down.median():.1f}  "
          f"max {down.max():.1f} cm")
raw_out = blend_object(gen, task, anchors)
# Position-only waypoints (TASK_WP_ROT=0): the designed attitude is NOT a target, the
# rotation is the model's own (tied to the hand by the in-loop lock). Rotating it back
# to the designed level attitude here spun the box inside the hand (user, 2026-09-03:
# "the contact face changes in the video"): the box stayed at its frame-0 attitude
# while the palm turned up to 96 deg. TASK_BLEND_ROT=1 forces the old behaviour.
if os.environ.get("TASK_BLEND_ROT", "1" if _wprot else "0") != "1":
    raw_out[:, R.OBJ_ROT6D] = gen[:, R.OBJ_ROT6D]
if os.environ.get("TASK_BLEND", "1") == "0":      # no post-processing at all: the sampled x0 is the output (user 2026-09-03)
    raw_out = gen.clone()
if not GT_MODE and os.environ.get("TASK_HARD_LEVEL", "0") == "1":     # hold the designed attitude on EVERY frame (no wobble between anchors)
    raw_out[:, R.OBJ_ROT6D] = task[:, R.OBJ_ROT6D]

fk_pos, _ = net._fk_from_repr(raw_out[None])
wp = fk_pos[0, :, HAND_BODIES, :]
d = (raw_out[:, R.OBJ_TRANS][:, None, :] - wp).norm(dim=-1) * 100
print(f"[task] wrist-to-object-center distance (cm): "
      f"L p50 {d[:, 0].median():.1f}  R p50 {d[:, 1].median():.1f}  "
      f"R max {d[:, 1].max():.1f}")
miss = (raw_out[anchors][:, R.OBJ_TRANS] - task[anchors][:, R.OBJ_TRANS]).norm(dim=-1)
print(f"[task] waypoint miss after blend: max {miss.max().item()*100:.2f} cm")

ref = REF
dec = R.decode(raw_out, ref)
q_t = dec["qpos"].to(dev)
GRIP_MODE = os.environ.get("GRIP_IK", "0")
if GRIP_MODE != "0":
    holds = torch.zeros(len(q_t), 2, dtype=torch.bool, device=dev)
    hold_side = 0 if b["wrist_contact"][i][0, 0] > 0.5 else 1
    holds[:, hold_side] = True
    if GRIP_MODE == "palm":
        # v3: drive the PALM onto the box face (+orientation); the target is
        # the face centre, so the metric below is palm-to-face, flush == ~0.
        from grip_ik_render import grip_ik_palm
        from retargeting.utils.fakebox import VARIANTS as _FBV
        _dims = _FBV.get(obj, (0.08, 0.08, 0.08))
        q_fix, targets = grip_ik_palm(net.fk.to(dev), q_t,
                                      dec["obj_trans"].to(dev),
                                      dec["obj_rot"].to(dev), holds, _dims)
    else:
        from grip_ik_render import grip_ik
        q_fix, targets = grip_ik(net.fk.to(dev), q_t,
                                 dec["obj_trans"].to(dev),
                                 dec["obj_rot"].to(dev), holds)
    from HOI.utils.fk import HAND_BODIES
    from retargeting.utils.fakebox import PALM_OFF as _POFF
    for tag, qq in (("raw", q_t), ("grip-IK", q_fix)):
        pos, rot = net.fk(qq[:, :3], qq[:, 3:7], qq[:, 7:38])
        pt = pos[:, HAND_BODIES[hold_side]]
        if GRIP_MODE == "palm":
            pt = pt + torch.einsum("tij,j->ti",
                                   rot[:, HAND_BODIES[hold_side]],
                                   _POFF.to(dev))
        dd = (pt - targets[:, hold_side]).norm(dim=-1) * 100
        print(f"[task] {tag}: {'palm' if GRIP_MODE == 'palm' else 'hand'}"
              f"-to-grasp-point p50 {dd.median():.1f} cm  max {dd.max():.1f} cm")
    q_raw_np = q_t.cpu().numpy().astype(np.float64)
    q_t = q_fix
q = q_t.cpu().numpy().astype(np.float64)
compare = os.environ.get("GRIP_IK", "0") != "0"
grasp_np = palm_by_panel = None
if compare:
    from cond_vis_render import add_sphere
    from retargeting.utils.fakebox import PALM_OFF
    grasp_np = targets[:, hold_side].cpu().numpy().astype(np.float64)
    palm_by_panel = []
    for qq in (torch.as_tensor(q_raw_np, dtype=torch.float32, device=dev),
               q_t.float()):
        pos, rot = net.fk(qq[:, :3], qq[:, 3:7], qq[:, 7:38])
        hp = pos[:, [24, 31][hold_side]] + torch.einsum(
            "tij,j->ti", rot[:, [24, 31][hold_side]], PALM_OFF.to(dev))
        palm_by_panel.append(hp.detach().cpu().numpy().astype(np.float64))
xml = os.path.join(XML_DIR, f"hu_d04_31dof_w_{obj}.xml")
mdl = mujoco.MjModel.from_xml_path(xml)
mdl.vis.global_.offwidth = max(int(mdl.vis.global_.offwidth), 480)
mdl.vis.global_.offheight = max(int(mdl.vis.global_.offheight), 360)
dat = mujoco.MjData(mdl)
r = mujoco.Renderer(mdl, 360, 480, max_geom=4000)
cam = mujoco.MjvCamera()
cam.distance, cam.azimuth, cam.elevation = 3.0, 140.0, -12.0
look = q[0, 0:3].copy(); look[2] = 0.8
outdir = os.environ.get("TASK_OUT", os.path.join(HOID, "draft_scripts/blend_samples")); os.makedirs(outdir, exist_ok=True)
os.makedirs(outdir, exist_ok=True)
path = os.path.join(outdir, f"task_pass_{obj}.mp4")
_gt0 = R.decode(raw[:1], REF)["qpos"][0].cpu().numpy().astype(np.float64)
_extra = {}
if GRIP_MODE != "0":
    _pp = []
    for qq in (q_t, q_fix):
        _pos, _rot = net.fk(qq[:, :3], qq[:, 3:7], qq[:, 7:38]); _pp.append((_pos[:, HAND_BODIES[hold_side]] + torch.einsum("tij,j->ti", _rot[:, HAND_BODIES[hold_side]], _POFF.to(dev))).detach().cpu().numpy())
    _extra = dict(targets=targets[:, hold_side].detach().cpu().numpy(), palm_raw=_pp[0], palm_fix=_pp[1], gen_obj=R.decode(gen, ref)["obj_trans"].detach().cpu().numpy(), hold_side=hold_side)
_gtq = R.decode(raw[:T], REF)["qpos"].cpu().numpy().astype(np.float64)   # the clip's own window (GT body + object); the start pose tiled when overridden
np.savez(os.path.join(outdir, f"task_pass_{obj}.npz"), **_extra, gt_q0=_gt0, gt_q=_gtq, gen_raw=gen.detach().cpu().numpy(), q_raw=q_raw_np if compare else q, q=q, task_obj=task[:, R.OBJ_TRANS].cpu().numpy(), name=name, obj=obj, hold=("left" if b["wrist_contact"][i][0, 0] > 0.5 else "right"), anchors=np.array(anchors))
w = imageio.get_writer(path, fps=30, codec="libx264",
                       output_params=["-crf", "26", "-pix_fmt", "yuv420p"],
                       macro_block_size=1)
if "compare" not in dir():
    compare = False
for t in range(T):
    frames = []
    panels = ((q_raw_np, "no grip-IK"), (q, "grip-IK")) if compare else ((q, ""),)
    look[:2] += 0.08 * (q[t, 0:2] - look[:2])
    cam.lookat[:] = look
    for pi, (qq, tag) in enumerate(panels):
        dat.qpos[:] = qq[t]
        mujoco.mj_forward(mdl, dat)
        r.update_scene(dat, camera=cam)
        lines = [f"{tag}  pass {obj}"[:52], f"dz={DZ} dy={DY}  t {t}/{T-1}"]
        if grasp_np is not None:
            add_sphere(r.scene, grasp_np[t], 0.022, [1.0, 0.12, 0.3, 0.95])
            add_sphere(r.scene, palm_by_panel[pi][t], 0.018,
                       [0.25, 0.5, 1.0, 0.95])
            lines.append("red=grasp target  blue=palm")
        frames.append(stamp(r.render(), lines))
    w.append_data(np.hstack(frames))
w.close(); r.close()
print(f"[task] wrote {path}")
