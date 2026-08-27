"""单手 30 条试点:谷对分割 -> 命名高度对账 -> 小长方体挂掌 -> 碰撞否决 -> 报表。

    python scripts/onehand_pilot.py --list onehand30.txt
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import torch
import mujoco
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation

sys.path.insert(0, "hoifhli_release")
from manip.coarsenet.fk import ForwardKinematics                    # noqa: E402
from manip.coarsenet.paths import URDF                              # noqa: E402

OFF = torch.tensor([0.0, 0.0, -0.058])
MJ = "holosoma/src/holosoma_retargeting/holosoma_retargeting/models/hu_d04"
# 尺寸按重量档随机(文件名哈希做种,可复现):长/宽/薄 各档带宽
import zlib
SIZE_BANDS = {"small": ((0.12, 0.18), (0.07, 0.11), (0.04, 0.07)),
              "medium": ((0.16, 0.24), (0.09, 0.13), (0.05, 0.09)),
              "big": ((0.20, 0.30), (0.11, 0.15), (0.06, 0.10))}
def dims_variants(stem):
    """形状增广:每段 3 变体——常规档 / 方块 / 细长条,独立种子可复现。"""
    cls = "medium"
    if stem.startswith("small_"):
        cls = "small"
    elif stem.startswith("big_"):
        cls = "big"
    out = []
    for k, tag in enumerate(("gen", "cube", "bar")):
        rng = np.random.default_rng(zlib.crc32(f"{stem}#{k}".encode()))
        if tag == "gen":
            d = tuple(float(rng.uniform(lo, hi)) for lo, hi in SIZE_BANDS[cls])
        elif tag == "cube":
            a = float(rng.uniform(0.06, 0.10))
            d = (a, a, a)
        else:
            d = (float(rng.uniform(0.20, 0.32)), float(rng.uniform(0.05, 0.08)),
                 float(rng.uniform(0.04, 0.06)))
        out.append((tag, d))
    return out
# 带宽由 30 条试点第一轮实测重标定:low 是地板级(0.11-0.18 实测)
BANDS = {"low": (0.05, 0.55), "medium": (0.55, 1.20), "high": (1.15, 1.90)}
LABELS = {}


def load_labels():
    for line in open("data/bones_seed/metadata/seed_metadata_v002_temporal_labels.jsonl"):
        d = json.loads(line)
        LABELS[d["filename"]] = d["events"]


def event_window(stem, T):
    # 取【全部】含关键词事件的并集——第一版只取第一个,抓和放分在两个事件时
    # 窗口只罩住一半,谷配不成对(30 条里 8 条 no_pair 是这么来的)。
    evs = LABELS.get(stem) or []
    ss, ee = [], []
    for e in evs:
        t_ = e["description"].lower()
        if any(k in t_ for k in ("grab", "pick", "place", "put")):
            ss.append(e["start_time"]); ee.append(e["end_time"])
    if not ss:
        return 0, T - 1
    return int(min(ss) * 30), min(int(max(ee) * 30) + 8, T - 1)


def build_xml():
    src = open(f"{MJ}/hu_d04_31dof_w_largebox.xml").read()
    src = src.replace('<mesh name="largebox_mesh" file="../../largebox/largebox.obj" scale="1 1 1" />', "")
    src = src.replace(
        '<geom name="largebox" type="mesh" mesh="largebox_mesh" contype="1" conaffinity="1" '
        'pos="0 0 0" quat="1 0 0 0" rgba="0.7 0.8 0.9 0.7" friction="0.9 0.5 0.5" '
        'solref="0.02 1" solimp="0.9 0.95 0.001" />',
        '<geom name="fitbox" type="box" size="0.080 0.050 0.030" '
        f'contype="1" conaffinity="1" rgba="0.85 0.65 0.3 0.9" />')
    xml = f"{MJ}/hu_d04_31dof_w_fakebox1h.xml"
    open(xml, "w").write(src)
    return xml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--npz-dir", default="data/hu_d04_tasks/t6_bones_pilot")
    args = ap.parse_args()
    load_labels()
    xml = build_xml()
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
    fk = ForwardKinematics(URDF)
    rows = []
    for path in open(args.list).read().split():
        stem = os.path.basename(path).replace(".bvh", "")
        npz = f"{args.npz_dir}/{stem}.npz"
        if not os.path.exists(npz):
            rows.append((stem, "no_retarget", None, None))
            continue
        z = np.load(npz, allow_pickle=True)
        qpos = np.asarray(z["qpos"], np.float64).copy()
        T = len(qpos)
        with torch.no_grad():
            pos, rot = fk.from_qpos(torch.as_tensor(qpos[:, :45].astype(np.float32)))
        a, b = event_window(stem, T)
        cand = {}
        for side, hb in (("right", 31), ("left", 24)):
            ph_ = (pos[:, hb] + torch.einsum("tij,j->ti", rot[:, hb], OFF)).numpy()
            v_ = np.zeros(T); v_[1:] = np.linalg.norm(np.diff(ph_, axis=0), axis=1) * 30
            cand[side] = (ph_, rot[:, hb].numpy(), uniform_filter1d(v_, 5))
        mm = re.match(r".*one_hand_(?:front|behind|left_side|right_side)_(low|medium|high)"
                      r"_to_(?:front|behind|left_side|right_side)_(low|medium|high)", stem)
        b1 = BANDS[mm.group(1)] if mm else (0.0, 2.0)
        b2 = BANDS[mm.group(2)] if mm else (0.0, 2.0)
        # 左右手都算,取谷对得分高的一侧(部分 take 用左手)
        best, bs, side_pick = None, -1.0, None
        for side, (ph_, Rh_, v_) in cand.items():
            mins, props = find_peaks(-v_[a:b], prominence=0.03)
            mins = mins + a
            for ii in range(len(mins)):
                for jj in range(ii + 1, len(mins)):
                    zi, zj = ph_[mins[ii], 2], ph_[mins[jj], 2]
                    if (b1[0] <= zi <= b1[1] and b2[0] <= zj <= b2[1]
                            and mins[jj] - mins[ii] >= 10):
                        sc = props["prominences"][ii] + props["prominences"][jj]
                        if sc > bs:
                            bs, best, side_pick = sc, (mins[ii], mins[jj]), side
        if best is None:
            rows.append((stem, "no_pair", None, None))
            continue
        ph, Rh, v = cand[side_pick]
        palm_sign = 1.0 if side_pick == "right" else -1.0
        top = best
        c0, c1 = top[0] + 2, top[1] - 1
        c0_base, c1_base = c0, c1
        ok_variants = []
        for vtag, (SX, SY, SZ) in dims_variants(stem):
            c0, c1 = c0_base, c1_base
            m.geom_size[box_geom] = [SX / 2, SY / 2, SZ / 2]
            x_b = np.array([1.0, 0.0, 0.0])
            z_b = np.array([0.0, -palm_sign, 0.0])
            y_b = np.cross(z_b, x_b)
            R_rel = np.stack([x_b, y_b, z_b], 1)
            p_rel = np.array([0.0, palm_sign * (SZ / 2 + 0.010), -0.06])
            p_box = ph + np.einsum("tij,j->ti", Rh, p_rel)
            q_box = Rotation.from_matrix(Rh @ R_rel).as_quat()[:, [3, 0, 1, 2]]
            qv = qpos.copy()
            pose = np.concatenate([p_box, q_box], 1)
            pose[:c0] = pose[c0]
            pose[c1:] = pose[c1 - 1]
            qv[:, 38:45] = pose
            dirty = np.zeros(c1 - c0, bool)
            for t in range(c0, c1):
                d.qpos[:45] = qv[t, :45]
                mujoco.mj_forward(m, d)
                for c in range(d.ncon):
                    g1, g2 = d.contact[c].geom1, d.contact[c].geom2
                    if box_geom in (g1, g2):
                        ob = m.geom_bodyid[g2 if g1 == box_geom else g1]
                        if ob != 0 and ob not in skips[side_pick] \
                                and -float(d.contact[c].dist) > 0.005:
                            dirty[t - c0] = True
                            break
            from scipy.ndimage import binary_dilation
            dirty = binary_dilation(dirty, structure=np.ones(5, bool))
            best_len, bs_, be_ = 0, None, None
            t2 = 0
            while t2 < len(dirty):
                if dirty[t2]:
                    t2 += 1
                    continue
                u2 = t2
                while u2 < len(dirty) and not dirty[u2]:
                    u2 += 1
                if u2 - t2 > best_len:
                    best_len, bs_, be_ = u2 - t2, t2, u2
                t2 = u2
            if best_len < 10:
                continue
            v0, v1 = c0 + bs_, c0 + be_
            np.savez(npz.replace(".npz", f"_fake1h_{vtag}.npz"),
                     qpos=qv.astype(np.float32), fps=np.float32(30),
                     object="fakebox1h", spans=np.array([[v0, v1]], np.int32),
                     box_dims=np.array([SX, SY, SZ], np.float32),
                     side=side_pick, variant=vtag)
            ok_variants.append(vtag)
        if not ok_variants:
            rows.append((stem, "collide_all", None, None))
            continue
        rows.append((stem, f"PASS_{side_pick[0].upper()}x{len(ok_variants)}",
                     (c0_base, c1_base), ",".join(ok_variants)))
    npass = sum(1 for r in rows if r[1].startswith("PASS"))
    print(f"\n=== 30 条试点: PASS {npass}/{len(rows)} ===")
    from collections import Counter
    print("淘汰原因:", dict(Counter(r[1].split()[0] for r in rows if not r[1].startswith("PASS"))))
    for r in rows:
        sp = f"{r[2][0]/30:.2f}-{r[2][1]/30:.2f}s" if r[2] else ""
        print(f"  {r[0][:58]:60s} {r[1]:12s} {sp}")


if __name__ == "__main__":
    main()
