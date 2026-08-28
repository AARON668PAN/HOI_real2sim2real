"""Grip-lock post-IK + visualization: snap the holding wrist onto the grasp
point after sampling, and render raw | corrected with the grasp target drawn.

Grasp point: at the imposed frame 0 the hand IS at the grasp, so the wrist
offset in the OBJECT frame there defines it; carried rigidly with the object
it gives a per-frame wrist target. A gradient IK over the holding arm's 7
joints (differentiable FK, Adam, deviation + smoothness regularizers) pulls
the wrist onto that target on GT-labelled hold frames.

    python draft_scripts/grip_ik_render.py <ckpt> <pack> <objs> [n]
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

HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HOID)
sys.path.insert(0, os.path.join(HOID, "draft_scripts"))

from dataset.loader import make_loader                    # noqa: E402
from dataset import representation as R                   # noqa: E402
from HOI.model.cond import build_cond_mask                # noqa: E402
from HOI.model.process import create_gaussian_diffusion   # noqa: E402
from HOI.utils.fk import HAND_BODIES                      # noqa: E402
from sample_fixab import XML_DIR, build, stamp            # noqa: E402
from cond_vis_render import add_sphere                    # noqa: E402

ARM_IDX = {0: list(range(17, 24)), 1: list(range(24, 31))}   # L/R arm joints
CKPT = PACK = None
WANT = ()
N = 2
OUT = os.path.join(HOID, "draft_scripts/grip_ik")
W, H, FPS = 480, 360, 30


def grip_ik(fk, qpos, obj_pos, obj_rot, holds, iters=200):
    """qpos [T,45] torch cuda; holds [T,2] bool. Returns corrected qpos and
    per-hand grasp targets [T,2,3] (nan where that hand never holds)."""
    dev = qpos.device
    T = len(qpos)
    root_p, root_q, q0 = qpos[:, :3], qpos[:, 3:7], qpos[:, 7:38]
    targets = torch.full((T, 2, 3), float("nan"), device=dev)
    q = q0.clone()
    for h in (0, 1):
        gate = holds[:, h]
        if not bool(gate[0]):        # grasp defined by the imposed first frame
            continue
        with torch.no_grad():
            pos0, _ = fk(root_p[:1], root_q[:1], q0[:1])
        g_local = obj_rot[0].T @ (pos0[0, HAND_BODIES[h]] - obj_pos[0])
        tgt = obj_pos + torch.einsum("tij,j->ti", obj_rot, g_local)
        targets[:, h] = tgt
        idx = torch.tensor(ARM_IDX[h], device=dev)
        delta = torch.zeros(T, len(idx), device=dev, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=0.05)
        base = q.detach()
        for _ in range(iters):
            qq = base.index_add(1, idx, torch.zeros_like(base[:, idx])) \
                     .index_copy(1, idx, base[:, idx] + delta)
            pos, _ = fk(root_p, root_q, qq)
            wp = pos[:, HAND_BODIES[h]]
            l_pos = ((wp - tgt) ** 2).sum(-1)[gate].mean()
            l_reg = 0.02 * (delta ** 2).mean()
            l_sm = 2.0 * ((delta[1:] - delta[:-1]) ** 2).mean()
            loss = l_pos + l_reg + l_sm
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            q = q.index_copy(1, idx, base[:, idx] + delta.detach())
    out = qpos.clone()
    out[:, 7:38] = q
    return out, targets


def grip_ik_palm(fk, qpos, obj_pos, obj_rot, holds, dims, iters=250):
    """v3 grasp IK, palm edition: the PALM point is driven onto the box face
    centre (+5 mm) and the palm NORMAL is pressed against that face -- the
    wrist pose falls out of the solve instead of being the target. The face
    is chosen at t=0 as the box axis nearest the palm.
    """
    from retargeting.utils.fakebox import PALM_OFF
    dev = qpos.device
    T = len(qpos)
    root_p, root_q, q0 = qpos[:, :3], qpos[:, 3:7], qpos[:, 7:38]
    q = q0.clone()
    targets = torch.full((T, 2, 3), float("nan"), device=dev)
    PALM = PALM_OFF.to(dev)
    for h in (0, 1):
        gate = holds[:, h]
        if not bool(gate.any()):
            continue
        psign = 1.0 if h == 1 else -1.0
        hb = HAND_BODIES[h]
        with torch.no_grad():
            pos0, rot0 = fk(root_p[:1], root_q[:1], q0[:1])
        p0 = pos0[0, hb] + rot0[0, hb] @ PALM
        loc = obj_rot[0].T @ (p0 - obj_pos[0])
        ax = int(torch.argmax(loc.abs()))
        sgn = float(torch.sign(loc[ax]).item() or 1.0)
        half = float(dims[ax]) / 2 + 0.005
        face_dir = torch.zeros(3, device=dev)
        face_dir[ax] = sgn
        tgt = obj_pos + torch.einsum("tij,j->ti", obj_rot, face_dir * half)
        n_tgt = -torch.einsum("tij,j->ti", obj_rot, face_dir)
        targets[:, h] = tgt
        idx = torch.tensor(ARM_IDX[h], device=dev)
        delta = torch.zeros(T, len(idx), device=dev, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=0.05)
        base = q.detach()
        nvec = torch.zeros(3, device=dev)
        nvec[1] = psign
        for _ in range(iters):
            qq = base.index_copy(1, idx, base[:, idx] + delta)
            pos, rot = fk(root_p, root_q, qq)
            palm_p = pos[:, hb] + torch.einsum("tij,j->ti", rot[:, hb], PALM)
            palm_n = torch.einsum("tij,j->ti", rot[:, hb], nvec)
            l_pos = ((palm_p - tgt) ** 2).sum(-1)[gate].mean()
            l_ori = (1.0 - (palm_n * n_tgt).sum(-1))[gate].mean()
            l_reg = 0.02 * (delta ** 2).mean()
            l_sm = 2.0 * ((delta[1:] - delta[:-1]) ** 2).mean()
            loss = l_pos + 0.05 * l_ori + l_reg + l_sm
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            q = q.index_copy(1, idx, base[:, idx] + delta.detach())
    out = qpos.clone()
    out[:, 7:38] = q
    return out, targets


def render_grip(xml, obj, q_raw, q_fix, targets, holds, path, title):
    m = mujoco.MjModel.from_xml_path(xml)
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), W)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), H)
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, H, W, max_geom=4000)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 3.2, 140.0, -12.0
    look = q_raw[0, 0:3].astype(np.float64).copy()
    look[2] = 0.8
    w = imageio.get_writer(path, fps=FPS, codec="libx264",
                           output_params=["-crf", "26", "-pix_fmt", "yuv420p"],
                           macro_block_size=1)
    T = len(q_raw)
    for t in range(T):
        frames = []
        for q, tag in ((q_raw, "raw sample"), (q_fix, "grip-IK")):
            d.qpos[:] = q[t]
            mujoco.mj_forward(m, d)
            look[:2] += 0.08 * (q_raw[t, 0:2] - look[:2])
            cam.lookat[:] = look
            r.update_scene(d, camera=cam)
            for h in (0, 1):
                if holds[t, h] and not np.isnan(targets[t, h, 0]):
                    add_sphere(r.scene, targets[t, h], 0.03,
                               [1.0, 0.1, 0.35, 0.95])       # grasp point
            frames.append(stamp(r.render(), [f"{tag}  {title}",
                                             f"t {t}/{T - 1}",
                                             "red = grasp point"]))
        w.append_data(np.hstack(frames))
    w.close()
    r.close()


def main():
    dev = "cuda"
    state = torch.load(CKPT, map_location=dev)
    net = build(state.get("mode", "native"), dev)
    net.load_state_dict(state["model"])
    net.eval()
    ev = make_loader(PACK, "test", batch_size=64, window=120, train=False,
                     num_workers=0)
    ds = ev.dataset
    seen, keep = set(), []
    for k, (nm, _) in enumerate(ds.index):
        if ds.objects.get(nm) in WANT and nm not in seen:
            seen.add(nm)
            keep.append(k)
    keep = keep[:N]
    if not keep:
        raise SystemExit(f"no {WANT} in {PACK} test split")
    from torch.utils.data import DataLoader, Subset
    b = next(iter(DataLoader(Subset(ds, keep), batch_size=len(keep))))
    x_gt = b["motion"].to(dev)
    mk = b["mask"].float().to(dev)
    cm = build_cond_mask(x_gt, mk, waypoint_every=30, start_pose=True,
                         start_pose_drop=0.0)
    diffusion = create_gaussian_diffusion(respacing="ddim100")
    torch.manual_seed(7)
    with torch.no_grad():
        out = diffusion.sample(net, x_gt.shape, dev, x_known=x_gt, cond_mask=cm,
                               text_emb=b["text_emb"].to(dev), guidance=1.0,
                               replace_known=True, bps=b["bps"].to(dev),
                               obj_ref_rot6d=b["obj_ref_rot6d"].to(dev))
    os.makedirs(OUT, exist_ok=True)
    ref = b["obj_ref_rot"].to(dev)
    fk = net.fk.to(dev)
    for j in range(len(keep)):
        name = b["name"][j]
        obj = ds.objects[name]
        valid = int(mk[j].sum().item())
        raw = ds.denormalize(out[j])[:valid]
        dec = R.decode(raw, ref[j])
        qpos = dec["qpos"].to(dev)
        obj_pos, obj_rot = dec["obj_trans"].to(dev), dec["obj_rot"].to(dev)
        holds = (b["wrist_contact"][j, :valid] > 0.5).to(dev)
        q_fix, targets = grip_ik(fk, qpos, obj_pos, obj_rot, holds)
        for tag, qp in (("raw", qpos), ("fix", q_fix)):
            pos, _ = fk(qp[:, :3], qp[:, 3:7], qp[:, 7:38])
            wp = pos[:, HAND_BODIES]                          # [T,2,3]
            d = (wp - targets).norm(dim=-1) * 100
            dd = d[holds & ~torch.isnan(targets[..., 0])]
            print(f"  {name} [{tag}] wrist-to-grasp-point on hold frames: "
                  f"p50 {dd.median():.1f} cm  max {dd.max():.1f} cm")
        xml = os.path.join(XML_DIR, f"hu_d04_31dof_w_{obj}.xml")
        path = os.path.join(OUT, f"gripik_{j}_{obj}.mp4")
        render_grip(xml, obj, qpos.cpu().numpy().astype(float),
                    q_fix.cpu().numpy().astype(float),
                    targets.cpu().numpy(), holds.cpu().numpy(), path,
                    f"{obj} {name[:20]}")
        print(f"  wrote {path}", flush=True)


if __name__ == "__main__":
    CKPT, PACK = sys.argv[1], sys.argv[2]
    WANT = tuple(sys.argv[3].split(","))
    N = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    main()
