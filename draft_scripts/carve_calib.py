"""Measure the carve calibration quantities for a corpus BEFORE choosing its
policy, mirroring how omomo's reach/band were picked on largebox:

  hold-dist   wrist-to-object-AABB distance during the middle half of each
              proximity run (how close a genuine hold sits; informs `reach`
              and grab's surface-contact gate)
  dev-mid     grip deviation from the run-middle anchor, interior half
  dev-edge    same deviation on the first/last quarter of the run (approach/
              release); `band` must sit between dev-mid and dev-edge

    python draft_scripts/carve_calib.py grab [max_clips_per_obj]
"""
import os
import sys

import numpy as np

_HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _HOID)

import glob                                                    # noqa: E402
import json                                                    # noqa: E402
from collections import defaultdict                            # noqa: E402

import mujoco                                                  # noqa: E402
import trimesh                                                 # noqa: E402
from scipy.spatial.transform import Rotation                   # noqa: E402

from HOI.utils import paths                                    # noqa: E402
from retargeting.scripts.solve_corpus import CORPUS_MANIFEST   # noqa: E402
from retargeting.utils.assets import (MODELS, asset_name, clip_id,  # noqa: E402
                                      ensure_object)
from retargeting.utils.carve import (FOOT_FRAMES, robot_pass,  # noqa: E402
                                     runs_of)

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

print(f"[calib] {corpus}: {len(by_obj)} objects, probing reach={PROBE_REACH}")
agg = {"hold": [], "mid": [], "edge": []}
rows = []
for obj in sorted(by_obj):
    files = by_obj[obj][:max_clips]
    name = asset_name(corpus, obj)
    try:
        ensure_object(corpus, obj)
    except Exception as ex:
        rows.append((obj, len(files), None, f"asset: {ex}"))
        continue
    mesh_path = os.path.join(MODELS, name, f"{name}.obj")
    if not os.path.isfile(mesh_path):
        rows.append((obj, len(files), None, "no mesh"))
        continue
    mesh = trimesh.load(mesh_path, force="mesh")
    lo, hi = mesh.bounds[0], mesh.bounds[1]
    hold, mid_dev, edge_dev, n_runs = [], [], [], 0
    for f in files:
        z = np.load(f, allow_pickle=True)
        if "qpos" not in z.files:
            continue
        q = np.asarray(z["qpos"], np.float64)
        _, _, wp, wR = robot_pass(q, model, data, fids, wids)
        Rm = Rotation.from_quat(q[:, [42, 43, 44, 41]]).as_matrix()
        local = np.einsum("tij,thj->thi", Rm.transpose(0, 2, 1),
                          wp - q[:, None, 38:41])
        d = np.maximum(np.maximum(lo - local, local - hi), 0.0)
        dist = np.linalg.norm(d, axis=-1)
        on = dist < PROBE_REACH
        x = np.einsum("thji,thj->thi", wR, q[:, None, 38:41] - wp)
        for a, b in runs_of(on.max(axis=1) > 0.5, MERGE_GAP):
            if b - a < MIN_RUN:
                continue
            n_runs += 1
            mid = slice(a + (b - a) // 4, b - (b - a) // 4)
            for h in (0, 1):
                if on[mid, h].mean() <= 0.5:
                    continue
                hold.extend(dist[mid, h])
                anchor = np.median(x[mid, h], axis=0)
                dev = np.linalg.norm(x[a:b, h] - anchor, axis=-1)
                q4 = (b - a) // 4
                mid_dev.extend(dev[q4:-q4] if q4 else dev)
                edge_dev.extend(np.concatenate([dev[:q4], dev[-q4:]]) if q4 else [])
    if not hold:
        rows.append((obj, len(files), n_runs, "no holds at probe reach"))
        continue
    h50, h90 = np.percentile(hold, [50, 90])
    m50 = np.percentile(mid_dev, 50)
    e50 = np.percentile(edge_dev, 50) if len(edge_dev) else float("nan")
    agg["hold"].extend(hold); agg["mid"].extend(mid_dev); agg["edge"].extend(edge_dev)
    rows.append((obj, len(files), n_runs,
                 f"hold-dist p50 {h50*100:5.1f} p90 {h90*100:5.1f} cm | "
                 f"dev mid p50 {m50*100:5.1f} edge p50 {e50*100:5.1f} cm"))

for obj, nf, nr, msg in rows:
    print(f"  {obj:16s} {nf:3d} clips {str(nr):>4s} runs  {msg}")
if agg["hold"]:
    h50, h90 = np.percentile(agg["hold"], [50, 90])
    m50, m90 = np.percentile(agg["mid"], [50, 90])
    e50 = np.percentile(agg["edge"], 50)
    print(f"[calib] {corpus} TOTAL: hold-dist p50 {h50*100:.1f} p90 {h90*100:.1f} cm | "
          f"dev mid p50 {m50*100:.1f} p90 {m90*100:.1f} | edge p50 {e50*100:.1f} cm")
