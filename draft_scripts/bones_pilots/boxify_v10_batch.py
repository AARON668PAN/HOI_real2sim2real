"""GRAB/ParaHome 单手段全量 box 化(三变体 + 碰撞剜帧)。输出 t8_v10box1h/。
v10 段已是纯持握(transition 已剪),span=全段,剜帧后取最长净子段。"""
import os
import pickle
import re
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, "hoifhli_release")

OUT = "data/hu_d04_tasks/t8_v10box1h"
MJ = "holosoma/src/holosoma_retargeting/holosoma_retargeting/models/hu_d04"

def variants(stem, obj_dims):
    out = []
    for k, tag in enumerate(("gen", "cube", "bar")):
        rng = np.random.default_rng(zlib.crc32(f"{stem}#{k}".encode()))
        if tag == "gen":
            d = obj_dims
        elif tag == "cube":
            a = float(rng.uniform(0.06, 0.10)); d = (a, a, a)
        else:
            d = (float(rng.uniform(0.20, 0.32)), float(rng.uniform(0.05, 0.08)),
                 float(rng.uniform(0.04, 0.06)))
        out.append((tag, d))
    return out

def worker(items):
    import torch
    import mujoco
    from scipy.ndimage import binary_dilation
    from scipy.spatial.transform import Rotation
    from manip.coarsenet.fk import ForwardKinematics
    from manip.coarsenet.paths import URDF
    geo = pickle.load(open("hoifhli_release/data/hu_d04_v10_grip/object_geo.p", "rb"))
    fk = ForwardKinematics(URDF)
    OFF = torch.tensor([0.0, 0.0, -0.058])
    src = open(f"{MJ}/hu_d04_31dof_w_largebox.xml").read()
    src = src.replace('<mesh name="largebox_mesh" file="../../largebox/largebox.obj" scale="1 1 1" />', "")
    src = src.replace(
        '<geom name="largebox" type="mesh" mesh="largebox_mesh" contype="1" conaffinity="1" '
        'pos="0 0 0" quat="1 0 0 0" rgba="0.7 0.8 0.9 0.7" friction="0.9 0.5 0.5" '
        'solref="0.02 1" solimp="0.9 0.95 0.001" />',
        '<geom name="fitbox" type="box" size="0.08 0.05 0.03" contype="1" conaffinity="1" '
        'rgba="0.85 0.65 0.3 0.9" />')
    xml = f"{MJ}/hu_d04_31dof_w_bxbatch_{os.getpid()}.xml"
    open(xml, "w").write(src)
    m = mujoco.MjModel.from_xml_path(xml)
    d = mujoco.MjData(m)
    box_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "fitbox")
    skips = {}
    for sd in ("right", "left"):
        skips[sd] = set()
        for n in range(m.nbody):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, n) or ""
            if f"{sd}_wrist" in nm or f"{sd}_hand" in nm or f"{sd}_elbow" in nm:
                skips[sd].add(n)
    res = []
    for e, split in items:
        name = e["seq_name"]
        q0 = np.asarray(e["qpos"], np.float64)
        T = len(q0)
        c = np.asarray(e["contact"]) > 0.5
        side_i = 0 if c[:, 0].sum() >= c[:, 1].sum() else 1
        side = "left" if side_i == 0 else "right"
        palm = -1.0 if side_i == 0 else 1.0
        hb = 24 if side_i == 0 else 31
        with torch.no_grad():
            pos, rot = fk.from_qpos(torch.as_tensor(q0[:, :45].astype(np.float32)))
        ph = (pos[:, hb] + torch.einsum("tij,j->ti", rot[:, hb], OFF)).numpy()
        Rh = rot[:, hb].numpy()
        kp = np.asarray(geo[e["object"]]["kpts"], np.float64)
        ext = np.sort(kp.max(0) - kp.min(0))[::-1]
        obj_dims = (float(np.clip(ext[0], 0.08, 0.30)),
                    float(np.clip(ext[1], 0.06, 0.14)),
                    float(np.clip(ext[2], 0.04, 0.08)))
        n_ok = 0
        for vtag, (SX, SY, SZ) in variants(name, obj_dims):
            m.geom_size[box_geom] = [SX / 2, SY / 2, SZ / 2]
            x_b = np.array([1.0, 0.0, 0.0]); z_b = np.array([0.0, -palm, 0.0])
            y_b = np.cross(z_b, x_b)
            R_rel = np.stack([x_b, y_b, z_b], 1)
            p_rel = np.array([0.0, palm * (SZ / 2 + 0.010), -0.06])
            p_box = ph + np.einsum("tij,j->ti", Rh, p_rel)
            q_box = Rotation.from_matrix(Rh @ R_rel).as_quat()[:, [3, 0, 1, 2]]
            qv = q0.copy()
            qv[:, 38:41] = p_box
            qv[:, 41:45] = q_box
            dirty = np.zeros(T, bool)
            for t in range(T):
                d.qpos[:45] = qv[t, :45]
                mujoco.mj_forward(m, d)
                for cc in range(d.ncon):
                    g1, g2 = d.contact[cc].geom1, d.contact[cc].geom2
                    if box_geom in (g1, g2):
                        ob = m.geom_bodyid[g2 if g1 == box_geom else g1]
                        if ob != 0 and ob not in skips[side] \
                                and -float(d.contact[cc].dist) > 0.005:
                            dirty[t] = True
                            break
            dirty = binary_dilation(dirty, structure=np.ones(5, bool))
            best, bs_, be_ = 0, None, None
            t2 = 0
            while t2 < T:
                if dirty[t2]:
                    t2 += 1
                    continue
                u2 = t2
                while u2 < T and not dirty[u2]:
                    u2 += 1
                if u2 - t2 > best:
                    best, bs_, be_ = u2 - t2, t2, u2
                t2 = u2
            if best < 30:
                continue
            tag2 = re.sub(r"[^A-Za-z0-9]", "", name)[:40]
            np.savez(f"{OUT}/{tag2}__{vtag}.npz", qpos=qv.astype(np.float32),
                     fps=np.float32(30), object="fitbox",
                     spans=np.array([[bs_, be_]], np.int32),
                     box_dims=np.array([SX, SY, SZ], np.float32),
                     side=side, split=split, orig=name)
            n_ok += 1
        res.append((name, n_ok))
    return res

def main():
    os.makedirs(OUT, exist_ok=True)
    items = []
    for split in ("train", "test"):
        dd = pickle.load(open(f"hoifhli_release/data/hu_d04_v10_grip/{split}_g1_omomo_seq.p", "rb"))
        for e in dd.values():
            n = e["seq_name"]
            if not (re.match(r"^s\d+__", n) or re.match(r"^s\d+_\d", n)):
                continue
            c = np.asarray(e["contact"]) > 0.5
            n_on = c.sum(1)
            held = n_on > 0
            if held.sum() < 10 or float((n_on[held] == 1).mean()) < 0.7:
                continue
            items.append((e, split))
    print(f"单手段 {len(items)}")
    chunks = [items[i::10] for i in range(10)]
    tot = ok3 = 0
    with ProcessPoolExecutor(10) as ex:
        for res in ex.map(worker, chunks):
            for name, n_ok in res:
                tot += 1
                ok3 += n_ok
    print(f"完成 {tot} 段 -> {ok3} 个变体样本")

if __name__ == "__main__":
    main()
