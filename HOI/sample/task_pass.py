"""Synthesize a NOVEL one-hand carry task with the adopted sparse position-waypoint
scheme (HOI/configs.waypoint_pos) and the in-loop optimisation (HOI/model/process).

The start pose (frame 0) comes from a real held-out clip (or TASK_START_QPOS), so the
grasp is physical. The object PATH is designed -- lift DZ while pushing DX forward
over TASK_LIFT_S seconds, then translate DY sideways -- and given as position
waypoints at frames 0, 29, 59, ..., last; the rotation is given at frame 0 only.
The model generates the body, the in-between object path and the object rotation;
the in-loop terms keep the object rigid in the palm, the feet pinned, the waist
upright and the motion smooth. The output is the sampled x0 -- no post-processing.

    python HOI/sample/task_pass.py <ckpt> <pack> [dx dy dz seconds]

Environment (defaults = the adopted recipe):
  clip choice   TASK_OBJS (fakebox_cube) TASK_HAND (left) TASK_TAKE (name substring)
                TASK_OBJ_Z=lo,hi (frame-0 object height filter) TASK_BATCH (256)
  start pose    TASK_START_QPOS=<npz from level_start_pose.py>  TASK_HEAD_ZERO=1
  path          TASK_LIFT_S (0.7)  TASK_LEVEL (1: hold the box level)  TASK_GT=1 (the
                clip's own object path instead of a designed one)
  waypoints     TASK_ANCHORS="1,15,19,32,60-80" frames/ranges where the object POSITION is
                given (default: 0, every 30th, last -- the waypoint_pos regime; the
                waypoint_rand model takes any set)   TASK_END_ROT=1: the last frame's
                ROTATION is given too   TASK_END_RPY="roll,pitch,yaw" (deg, world axes)
                turns the end attitude away from level
  sampling      TASK_DDIM (ddim20)  TASK_GUIDE (1; 0 = plain sampling)
                TASK_GUIDE_STEPS (20) TASK_GUIDE_ITERS (100) TASK_GUIDE_LR (0.05)
                TASK_W_LOCK (5) TASK_W_FEET (1) TASK_W_SMOOTH (20) TASK_W_POSTURE (1)
                TASK_W_SMOOTH_OBJ (0; object-path smoothness through the waypoints)
                TASK_POSTURE_JOINTS (waist_roll,waist_pitch)
  output        TASK_OUT (directory): task_pass_<obj>.npz + .mp4
"""
import ctypes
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

HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HOID)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset.loader import make_loader                    # noqa: E402
from dataset import representation as R                   # noqa: E402
from HOI.model.cond import anchor_cond_mask               # noqa: E402
from HOI.model.process import create_gaussian_diffusion   # noqa: E402
from HOI.utils.fk import HAND_BODIES                      # noqa: E402
from hoid_common import XML_DIR, build, stamp            # noqa: E402


def env(name, default):
    return os.environ.get(name, default)


def frame0_clear(q0):
    """Geometric start-pose gate: the welded box must sit in FRONT of the body and
    clear of its axis at t=0 (forward > 0.10 m, horizontal distance from the root
    axis > 0.16 m), from an upright stand (root height, torso near level)."""
    from scipy.spatial.transform import Rotation as _R
    yaw, pitch, roll = _R.from_quat([q0[4], q0[5], q0[6], q0[3]]).as_euler("zyx")
    rel = q0[38:40] - q0[0:2]
    fwd = np.cos(yaw) * rel[0] + np.sin(yaw) * rel[1]
    upright = q0[2] > 0.82 and abs(pitch) < 0.18 and abs(roll) < 0.18
    return upright and fwd > 0.10 and np.linalg.norm(rel) > 0.16


WANT = tuple(env("TASK_OBJS", "fakebox_cube").split(","))
CKPT, PACK = sys.argv[1], sys.argv[2]
DX, DY, DZ = [float(v) for v in (sys.argv[3:6] or [0.0, -0.25, 0.25])]
SECS = float(sys.argv[6]) if len(sys.argv) > 6 else 4.0
T = int(SECS * 30)

dev = "cuda"
state = torch.load(CKPT, map_location=dev)
net = build(state.get("mode", "native"), dev, (state.get("recipe_dict") or {}).get("model"))
net.load_state_dict(state["model"])
net.eval()
ev = make_loader(PACK, "test", batch_size=int(env("TASK_BATCH", "256")), window=120, train=False, num_workers=0)
ds = ev.dataset

# ---- the start clip: object class, hand, optional take name, frame-0 object height
_it = iter(ev)
b = next(_it)
_pref = env("TASK_TAKE", "")
if _pref:   # the pack is window-tiled (thousands of windows): walk the batches until the wanted take shows up
    while not any(_pref in n for n in b["name"]):
        try:
            b = next(_it)
        except StopIteration:
            raise SystemExit(f"TASK_TAKE={_pref}: no such take in the test split")
idx = [i for i, n in enumerate(b["name"]) if ds.objects.get(n) in WANT]
_hand = env("TASK_HAND", "left")
idx = [i for i in idx if ("left" if b["wrist_contact"][i][0, 0] > 0.5 else "right") == _hand]
if not idx:
    raise SystemExit(f"no {_hand}-hand {WANT} clip in the batch")
zr = env("TASK_OBJ_Z", "")
if zr:
    lo, hi = (float(v) for v in zr.split(","))
    keep = [i for i in idx if lo <= float(ds.denormalize(b["motion"][i].to(dev))[0, R.OBJ_TRANS][2]) <= hi]
    if not keep:
        raise SystemExit(f"no clip with frame-0 object z in [{lo},{hi}]")
    if _pref:
        keep.sort(key=lambda i: _pref not in b["name"][i])
    picked = None
    for i in keep:
        raw0 = ds.denormalize(b["motion"][i].to(dev))
        q0 = R.decode(raw0[:1], b["obj_ref_rot"][i].to(dev))["qpos"][0]
        if frame0_clear(q0.cpu().numpy().astype(float)):
            picked = i
            break
        print(f"[task] skip {b['name'][i][:48]}: box-body contact at frame 0")
    if picked is None:
        raise SystemExit("no clean-start clip in range")
    i = picked
    print(f"[task] frame-0 object z = {float(ds.denormalize(b['motion'][i].to(dev))[0, R.OBJ_TRANS][2]):.2f} m (clean start)")
else:
    i = idx[0]
name, obj = b["name"][i], ds.objects[b["name"][i]]
hold_side = 0 if b["wrist_contact"][i][0, 0] > 0.5 else 1
print(f"[task] start pose from {name} (object: {obj})")

raw = ds.denormalize(b["motion"][i].to(dev)).clone()
REF = b["obj_ref_rot"][i].to(dev)
REF6 = b["obj_ref_rot6d"][i:i + 1].to(dev)
_sq = env("TASK_START_QPOS", "")     # a hand-picked / levelled start pose replaces the clip's frame 0
if _sq:
    from dataset.loader import canonicalize_window
    _qs = np.load(_sq, allow_pickle=True)["qpos"].astype(np.float32)
    _qc = canonicalize_window(torch.as_tensor(np.tile(_qs[None], (len(raw), 1))))
    raw = R.encode(_qc, feet=torch.ones(len(raw), 4), fk=ds.fk).to(dev)
    REF = R.object_ref_rot(_qc).to(dev)
    REF6 = R._mat_to_6d(REF[None])
    print(f"[task] start pose (frame 0) overridden from {_sq}")
if env("TASK_HEAD_ZERO", "0") == "1":
    # real-robot clips carry a tilted head (LIMX teleop: pitch 19 deg); the training
    # corpora keep the head at 0 -> a one-frame jump after the imposed frame 0.
    from HOI.utils.fk import JOINT_NAMES as _JN
    for _hj in ("head_yaw_joint", "head_pitch_joint"):
        _k = _JN.index(_hj)
        raw[:, R.JOINT_SIN.start + _k] = 0.0
        raw[:, R.JOINT_COS.start + _k] = 1.0
    print("[task] head zeroed in the imposed start pose")

# ---- the designed object path: lift DZ + push DX forward over TASK_LIFT_S s, then DY sideways
A = raw[0, R.OBJ_TRANS].clone()
rot0 = raw[0, R.OBJ_ROT6D].clone()


def smoothstep(a, b_, T_):
    s_ = torch.linspace(0, 1, T_, device=dev)
    s_ = s_ * s_ * (3 - 2 * s_)
    return a + (b_ - a) * s_


t1 = min(T - 30, int(float(env("TASK_LIFT_S", "0.7")) * 30))
traj = torch.stack([
    torch.cat([smoothstep(A[0], A[0] + DX, t1), torch.full((T - t1,), A[0] + DX, device=dev)]),
    torch.cat([torch.full((t1,), A[1], device=dev), smoothstep(A[1], A[1] + DY, T - t1)]),
    torch.cat([smoothstep(A[2], A[2] + DZ, t1), torch.full((T - t1,), A[2] + DZ, device=dev)])], dim=1)
task = raw[:T].clone()
if len(task) < T:            # designed task can outlast the loader window
    task = torch.cat([task, task[-1:].expand(T - len(task), -1)], dim=0)
GT_MODE = env("TASK_GT", "0") == "1"
if not GT_MODE:
    task[:, R.OBJ_TRANS] = traj
    if env("TASK_LEVEL", "1") != "0":
        # LEVEL the box: keep only the yaw of the frame-0 WORLD orientation (welded
        # frame-0 poses can be tilted). Only frame 0 is given, so this sets the
        # reference attitude the generated rotation starts from.
        Rw0 = R._6d_to_mat(rot0[None])[0] @ REF
        yaw0 = torch.atan2(Rw0[1, 0], Rw0[0, 0])
        cz, sz = torch.cos(yaw0), torch.sin(yaw0)
        Rlvl = torch.stack([torch.stack([cz, -sz, torch.zeros_like(cz)]),
                            torch.stack([sz, cz, torch.zeros_like(cz)]),
                            torch.tensor([0.0, 0.0, 1.0], device=dev)]) @ REF.T
        task[:, R.OBJ_ROT6D] = R._mat_to_6d(Rlvl[None])[0][None].expand(T, -1)
    else:
        task[:, R.OBJ_ROT6D] = rot0[None].expand(T, -1)
    _rpy = env("TASK_END_RPY", "")
    if _rpy:
        # a demanded END attitude: roll/pitch/yaw (deg, world axes) on top of the level
        # attitude, at the last frame only (the model turns the box on its own way there)
        from scipy.spatial.transform import Rotation as _Rt
        Rw_end = torch.as_tensor(_Rt.from_euler("xyz", [float(v) for v in _rpy.split(",")], degrees=True).as_matrix(),
                                 dtype=torch.float32, device=dev) @ R._6d_to_mat(task[-1:, R.OBJ_ROT6D])[0] @ REF
        task[-1, R.OBJ_ROT6D] = R._mat_to_6d((Rw_end @ REF.T)[None])[0]
x_known = ((task - ds.mean.to(dev)) / ds.std.to(dev))[None]

# ---- conditioning (as trained: position waypoints, rotation at frame 0, start pose)
# and imposition (the same entries, re-imposed on every DDIM step)
_anc = env("TASK_ANCHORS", "")
if _anc:
    anchors = set()
    for tok in _anc.split(","):
        a_, _, b_ = tok.partition("-")
        anchors.update(range(int(a_), int(b_ or a_) + 1))
    anchors = sorted(a for a in anchors | {0} if a < T)
else:
    anchors = sorted(set([0] + list(range(29, T, 30)) + [T - 1]))
end_rot = env("TASK_END_ROT", "0") == "1"
print(f"[task] position waypoints at {anchors}" + (";  end rotation given" if end_rot else ""))
cm = anchor_cond_mask(x_known, anchors, start_pose=True, end_rot=end_rot)
# Impose exactly what is given -- including the frame-0 object ROTATION. Under inpainting
# training the model's prediction on given entries is untrained; leaving the frame-0
# rotation to it (as until 2026-09-04) produced a ~18 deg tilted box at frame 0 and the
# lock term then kept the whole carry rigid to that wrong grasp.
rm = cm
diffusion = create_gaussian_diffusion(respacing=env("TASK_DDIM", "ddim20"))
torch.manual_seed(7)
guide = None
if float(env("TASK_GUIDE", "1")) > 0:
    guide = dict(ds=ds, hand_side=hold_side,
                 w_lock=float(env("TASK_W_LOCK", "5")), w_feet=float(env("TASK_W_FEET", "1")),
                 w_smooth=float(env("TASK_W_SMOOTH", "20")), w_posture=float(env("TASK_W_POSTURE", "1")),
                 w_smooth_obj=float(env("TASK_W_SMOOTH_OBJ", "0")),
                 posture_joints=tuple(env("TASK_POSTURE_JOINTS", "waist_roll,waist_pitch").split(",")))
with torch.no_grad():
    out = diffusion.sample(net, x_known.shape, dev, x_known=x_known, cond_mask=cm, replace_mask=rm,
                           text_emb=b["text_emb"][i:i + 1].to(dev), bps=b["bps"][i:i + 1].to(dev),
                           obj_ref_rot6d=REF6, guide=guide,
                           guide_steps=int(env("TASK_GUIDE_STEPS", "20")),
                           guide_iters=int(env("TASK_GUIDE_ITERS", "100")),
                           guide_lr=float(env("TASK_GUIDE_LR", "0.05")))
gen = ds.denormalize(out[0])

# ---- diagnostics on the sampled x0
from retargeting.utils.fakebox import PALM_OFF as _PO   # noqa: E402
go = gen[:, R.OBJ_TRANS]
pm = (go[anchors] - task[anchors][:, R.OBJ_TRANS]).norm(dim=-1) * 100
fp, fr = net._fk_from_repr(gen[None])
pp = fp[0, :, HAND_BODIES[hold_side]] + torch.einsum("tij,j->ti", fr[0, :, HAND_BODIES[hold_side]], _PO.to(dev))
down = (go - pp).norm(dim=-1) * 100
print(f"[diag] model-obj vs task anchors: p50 {pm.median():.1f}  max {pm.max():.1f} cm")
print(f"[diag] palm vs MODEL-OWN obj: p50 {down.median():.1f}  max {down.max():.1f} cm")

# ---- decode, save, render (single panel, the raw sample)
q = R.decode(gen, REF)["qpos"].cpu().numpy().astype(np.float64)
gt_q = R.decode(raw[:T], REF)["qpos"].cpu().numpy().astype(np.float64)   # the clip's own window (start pose tiled when overridden)
outdir = env("TASK_OUT", os.path.join(HOID, "data/anchor_eval/task_pass"))
os.makedirs(outdir, exist_ok=True)
np.savez(os.path.join(outdir, f"task_pass_{obj}.npz"), q=q, q_raw=q, gen_raw=gen.detach().cpu().numpy(),
         gt_q0=gt_q[0], gt_q=gt_q, task_obj=task[:, R.OBJ_TRANS].cpu().numpy(),
         task_rot_world=(R._6d_to_mat(task[:, R.OBJ_ROT6D]) @ REF).cpu().numpy(), end_rot=end_rot, name=name, obj=obj,
         hold="left" if hold_side == 0 else "right", anchors=np.array(anchors))
xml = os.path.join(XML_DIR, f"hu_d04_31dof_w_{obj}.xml")
mdl = mujoco.MjModel.from_xml_path(xml)
mdl.vis.global_.offwidth = max(int(mdl.vis.global_.offwidth), 480)
mdl.vis.global_.offheight = max(int(mdl.vis.global_.offheight), 360)
dat = mujoco.MjData(mdl)
r = mujoco.Renderer(mdl, 360, 480, max_geom=4000)
cam = mujoco.MjvCamera()
cam.distance, cam.azimuth, cam.elevation = 3.0, 140.0, -12.0
look = q[0, 0:3].copy(); look[2] = 0.8
path = os.path.join(outdir, f"task_pass_{obj}.mp4")
w = imageio.get_writer(path, fps=30, codec="libx264", output_params=["-crf", "26", "-pix_fmt", "yuv420p"], macro_block_size=1)
for t in range(T):
    look[:2] += 0.08 * (q[t, 0:2] - look[:2])
    cam.lookat[:] = look
    dat.qpos[:] = q[t]
    mujoco.mj_forward(mdl, dat)
    r.update_scene(dat, camera=cam)
    w.append_data(stamp(r.render(), [f"pass {obj}"[:52], f"dx={DX} dy={DY} dz={DZ}  t {t}/{T-1}"]))
w.close(); r.close()
print(f"[task] wrote {path}")
