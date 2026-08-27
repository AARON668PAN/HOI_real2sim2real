"""Whole-run drop rate as a function of the tilt threshold, per corpus."""
import json
import os
import sys
from collections import defaultdict

import numpy as np

_HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _HOID)

import mujoco                                                  # noqa: E402
import trimesh                                                 # noqa: E402
from scipy.spatial.transform import Rotation                   # noqa: E402

from HOI.utils import paths                                    # noqa: E402
from retargeting.scripts.solve_corpus import CORPUS_MANIFEST   # noqa: E402
from retargeting.utils.assets import (MODELS, asset_name, clip_id,  # noqa: E402
                                      ensure_object)
from retargeting.utils.carve import FOOT_FRAMES, robot_pass, runs_of  # noqa: E402

PROBE_REACH, MERGE_GAP, MIN_RUN = 0.15, 3, 30

corpus = sys.argv[1]
max_clips = int(sys.argv[2]) if len(sys.argv) > 2 else 40
src = os.path.join(_HOID, "data/processed/v1", corpus)

entries = json.load(open(CORPUS_MANIFEST[corpus]))
by_obj = defaultdict(list)
for e in entries:
    p = os.path.join(src, clip_id(corpus, e) + ".npz")
    if os.path.isfile(p):
        by_obj[e["obj"]].append(p)

model = mujoco.MjModel.from_xml_path(paths.MJCF)
data = mujoco.MjData(model)
fids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{s}_foot_contact_{p}")
        for s, p in FOOT_FRAMES]
wids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{s}_wrist_roll_link")
        for s in ("left", "right")]

maxes, frames = [], []
for obj in sorted(by_obj):
    name = asset_name(corpus, obj)
    try:
        ensure_object(corpus, obj)
    except Exception:
        continue
    mesh_path = os.path.join(MODELS, name, f"{name}.obj")
    if not os.path.isfile(mesh_path):
        continue
    mesh = trimesh.load(mesh_path, force="mesh")
    lo, hi = mesh.bounds[0], mesh.bounds[1]
    for f in by_obj[obj][:max_clips]:
        z = np.load(f, allow_pickle=True)
        if "qpos" not in z.files:
            continue
        q = np.asarray(z["qpos"], np.float64)
        _, _, wp, _ = robot_pass(q, model, data, fids, wids)
        Rm = Rotation.from_quat(q[:, [42, 43, 44, 41]]).as_matrix()
        local = np.einsum("tij,thj->thi", Rm.transpose(0, 2, 1),
                          wp - q[:, None, 38:41])
        d = np.maximum(np.maximum(lo - local, local - hi), 0.0)
        on = (np.linalg.norm(d, axis=-1) < PROBE_REACH).max(axis=1)
        for a, b in runs_of(on > 0.5, MERGE_GAP):
            if b - a < MIN_RUN:
                continue
            anc = Rm[a + (b - a) // 2]
            up_local = anc.T @ np.array([0.0, 0.0, 1.0])
            zt = np.einsum("tij,j->ti", Rm[a:b], up_local)[:, 2].clip(-1, 1)
            maxes.append(np.degrees(np.arccos(zt)).max())
            frames.append(b - a)

m, fr = np.array(maxes), np.array(frames)
line = f"[sweep] {corpus} {len(m)} runs:"
for th in (25, 30, 35, 40, 45):
    rd = 100 * np.mean(m > th)
    fd = 100 * fr[m > th].sum() / fr.sum()
    line += f"  >{th}deg drop {rd:.0f}%运行/{fd:.0f}%帧"
print(line)
