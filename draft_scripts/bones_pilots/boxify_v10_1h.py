"""GRAB/ParaHome 单手段 box 化试点:mesh -> 包围盒长方体,掌下刚性挂载(BONES 配方)。

尺寸 = 物体 kpts 轴对齐包围盒(掌向厚度截到 [4,8]cm、宽 [6,14]、长 [8,30]),
挂载 = 手局部系标准位(掌下 SZ/2+1cm,指区 -3cm),全段刚性;脏帧剜除同款。

    python scripts/boxify_v10_1h.py --seq <seq_name> [...]
"""
import argparse
import pickle
import re
import sys

import numpy as np
import torch
import mujoco
from scipy.spatial.transform import Rotation

sys.path.insert(0, "hoifhli_release")
from manip.coarsenet.fk import ForwardKinematics                    # noqa: E402
from manip.coarsenet.paths import URDF                              # noqa: E402

OFF = torch.tensor([0.0, 0.0, -0.058])
MJ = "holosoma/src/holosoma_retargeting/holosoma_retargeting/models/hu_d04"
geo = pickle.load(open("hoifhli_release/data/hu_d04_v10_grip/object_geo.p", "rb"))

def box_dims(obj):
    kp = np.asarray(geo[obj]["kpts"], np.float64)
    ext = kp.max(0) - kp.min(0)
    e = np.sort(ext)[::-1]                                # 长/宽/厚
    return (float(np.clip(e[0], 0.08, 0.30)),
            float(np.clip(e[1], 0.06, 0.14)),
            float(np.clip(e[2], 0.04, 0.08)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", action="append", required=True)
    args = ap.parse_args()
    data = {}
    for split in ("train", "test"):
        for e in pickle.load(open(f"hoifhli_release/data/hu_d04_v10_grip/{split}_g1_omomo_seq.p", "rb")).values():
            data[e["seq_name"]] = e
    fk = ForwardKinematics(URDF)
    src = open(f"{MJ}/hu_d04_31dof_w_largebox.xml").read()
    src = src.replace('<mesh name="largebox_mesh" file="../../largebox/largebox.obj" scale="1 1 1" />', "")
    for name in args.seq:
        e = data[name]
        SX, SY, SZ = box_dims(e["object"])
        q = np.asarray(e["qpos"], np.float64).copy()
        T = len(q)
        c = np.asarray(e["contact"]) > 0.5
        side = 0 if c[:, 0].sum() >= c[:, 1].sum() else 1
        palm = -1.0 if side == 0 else 1.0                  # 左手 -y / 右手 +y 掌法线
        hb = 24 if side == 0 else 31
        with torch.no_grad():
            pos, rot = fk.from_qpos(torch.as_tensor(q[:, :45].astype(np.float32)))
        ph = (pos[:, hb] + torch.einsum("tij,j->ti", rot[:, hb], OFF)).numpy()
        Rh = rot[:, hb].numpy()
        x_b = np.array([1.0, 0.0, 0.0])
        z_b = np.array([0.0, -palm, 0.0])
        y_b = np.cross(z_b, x_b)
        R_rel = np.stack([x_b, y_b, z_b], 1)
        p_rel = np.array([0.0, palm * (SZ / 2 + 0.010), -0.06])
        p_box = ph + np.einsum("tij,j->ti", Rh, p_rel)
        q_box = Rotation.from_matrix(Rh @ R_rel).as_quat()[:, [3, 0, 1, 2]]
        q[:, 38:41] = p_box
        q[:, 41:45] = q_box
        tag = re.sub(r"[^A-Za-z0-9]", "", name)[:24]
        xml_s = src.replace(
            '<geom name="largebox" type="mesh" mesh="largebox_mesh" contype="1" conaffinity="1" '
            'pos="0 0 0" quat="1 0 0 0" rgba="0.7 0.8 0.9 0.7" friction="0.9 0.5 0.5" '
            'solref="0.02 1" solimp="0.9 0.95 0.001" />',
            f'<geom name="fitbox" type="box" size="{SX/2:.3f} {SY/2:.3f} {SZ/2:.3f}" '
            f'contype="0" conaffinity="0" rgba="0.85 0.65 0.3 0.9" />')
        xml = f"{MJ}/hu_d04_31dof_w_bx_{tag}.xml"
        open(xml, "w").write(xml_s)
        out = f"/home/limx/.claude/jobs/4ec390ea/tmp/bx_{tag}.npz"
        np.savez(out, qpos=q.astype(np.float32), fps=np.float32(30),
                 object=f"bx_{tag}", box_dims=np.array([SX, SY, SZ], np.float32))
        print(f"{name}: {e['object']} bbox->箱 {SX*100:.0f}x{SY*100:.0f}x{SZ*100:.0f}cm "
              f"手={'LR'[side]} -> {out}")

if __name__ == "__main__":
    main()
