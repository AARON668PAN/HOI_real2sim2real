"""Carve full-length retargeted solves into carry-only training clips.

This is the cut-and-annotate pass of the retargeting stage: the expensive solve
keeps its full-length output under data/hu_d04_retargeted/ as an internal
intermediate, and THIS pass publishes what training is allowed to see. build.py
downstream is a pure packer -- it computes no labels and cuts nothing.

Everything here is measured on the ROBOT side of the solve (FK wrists vs the
solved object). The source human hands were tried first and rejected: the
retarget warps the object (rest-height lift, Laplacian smoothing) while
human_joints stay in the scaled-demo world, so human-hand-to-solved-object
distances are contaminated by exactly the pickup/place phases a carve must
resolve. Robot wrist and solved object live in one consistent world.

    per clip:
      1. one robot-only mujoco pass -> feet-contact frames, wrist positions and
         rotations.
      2. per-hand proximity: wrist to object-local AABB < reach (0.12 m); runs
         of either-hand proximity, gaps <= merge_gap sealed. A true re-grasp
         yields several candidate runs, each carved separately.
      3. per run, the grip is the wrist-frame object position x = R_w^T(obj - w).
         Anchor = median x over the run's middle half, per hand that is actually
         holding there. The published clip is the longest contiguous span where
         every holding hand stays within `band` of its anchor. Measured on
         largebox: interior deviation p50 3.3 cm, run edges p50 11.6 cm -- an
         8 cm band admits settled carry and rejects the approach/release, and it
         bounds the in-clip grip drift by construction (the same quantity
         grip-drift metric in HOI/sample/traj_metrics.py scores).
      4. tilt gate (when `tilt` is set): the object axis that points up at
         the run's middle must stay within `tilt` degrees of vertical for the
         whole run -- pure yaw is free, pitch/roll flips kill the ENTIRE run.
         Carry training must not learn tumbling objects; measured 2026-08-26,
         35 deg drops 35%/24%/36% of omomo/parahome/grab runs.
      5. feet labels: planted = low (<1 cm) AND slow (<0.10 m/s) on the
         *_foot_contact_* frames -- this file is the labeller's only home now.
      6. spans shorter than min_frames are dropped, with reasons in the report.

    output: <out>/<object>/<name>__c<k>.npz  {qpos [T,45], contact [T,2], feet [T,4]}
            <out>/<object>/carve_report.json

Mechanism only -- parameter policy and the CLI live in
retargeting/scripts/carve_corpus.py.
"""
import glob
import json
import os
import sys

import numpy as np

_HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _HOID)

from HOI.utils import paths                                   # noqa: E402

LEGACY = os.path.dirname(_HOID)
DEFAULT_SRC = os.path.join(LEGACY, "data/hu_d04_retargeted")
DEFAULT_OUT = os.path.join(LEGACY, "data/hu_d04_carry")
# Metric meshes the solves were actually run against (eden_omomo scale). Not
# copied into HOID: 40 MB of assets that already live in the sibling package.
DEFAULT_MODELS = os.path.join(
    LEGACY, "holosoma/src/holosoma_retargeting/holosoma_retargeting/models")

FOOT_FRAMES = [("left", "heel"), ("left", "tip"), ("right", "heel"), ("right", "tip")]


def robot_pass(qpos, model, data, fids, wids):
    """One mj_forward sweep -> foot frame z/xy, wrist positions and rotations."""
    import mujoco
    T = len(qpos)
    fz = np.zeros((T, 4)); fxy = np.zeros((T, 4, 2))
    wp = np.zeros((T, 2, 3)); wR = np.zeros((T, 2, 3, 3))
    for t in range(T):
        data.qpos[:] = qpos[t, :model.nq]
        mujoco.mj_forward(model, data)
        fz[t] = data.xpos[fids][:, 2]
        fxy[t] = data.xpos[fids][:, :2]
        wp[t] = data.xpos[wids]
        wR[t] = data.xmat[wids].reshape(2, 3, 3)
    return fz, fxy, wp, wR


def runs_of(mask, merge_gap):
    runs, a = [], None
    for t, v in enumerate(mask):
        if v and a is None:
            a = t
        if (not v or t == len(mask) - 1) and a is not None:
            runs.append([a, t + 1 if v else t]); a = None
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= merge_gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return merged


def longest_true_span(ok):
    best, cur_a = None, None
    for t, v in enumerate(ok):
        if v and cur_a is None:
            cur_a = t
        if (not v or t == len(ok) - 1) and cur_a is not None:
            b = t + 1 if v else t
            if best is None or b - cur_a > best[1] - best[0]:
                best = (cur_a, b)
            cur_a = None
    return best


def carve_object(obj, src, out, models, reach, band, merge_gap, min_run,
                 min_frames, tilt=None, files=None, mesh=None):
    import mujoco
    import trimesh
    from scipy.spatial.transform import Rotation

    mesh_path = mesh or os.path.join(models, obj, f"{obj}.obj")
    mesh = trimesh.load(mesh_path, force="mesh")
    box_lo, box_hi = mesh.bounds[0], mesh.bounds[1]
    model = mujoco.MjModel.from_xml_path(paths.MJCF)
    data = mujoco.MjData(model)
    fids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{s}_foot_contact_{p}")
            for s, p in FOOT_FRAMES]
    wids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{s}_wrist_roll_link")
            for s in ("left", "right")]
    if any(i < 0 for i in fids + wids):
        raise SystemExit(f"{paths.MJCF}: missing foot_contact or wrist_roll bodies")

    if files is None:
        files = sorted(glob.glob(os.path.join(src, obj, "*_original.npz")))
        if not files:
            files = sorted(glob.glob(os.path.join(src, obj, "*.npz")))
    os.makedirs(os.path.join(out, obj), exist_ok=True)
    report = {"params": dict(reach=reach, band=band, merge_gap=merge_gap,
                             min_run=min_run, min_frames=min_frames, tilt=tilt),
              "clips": {}, "kept": 0, "inputs_empty": 0}
    for f in files:
        name = os.path.basename(f)[:-4]
        z = np.load(f, allow_pickle=True)
        if "qpos" not in z.files:
            report["clips"][name] = {"drop": "no qpos"}; report["inputs_empty"] += 1
            continue
        q = np.asarray(z["qpos"], np.float64)
        fps = float(z["fps"]) if "fps" in z.files else 30.0

        fz, fxy, wp, wR = robot_pass(q, model, data, fids, wids)
        v = np.linalg.norm(np.diff(fxy, axis=0), axis=-1) * fps
        v = np.concatenate([v, v[-1:]])
        feet = ((fz < 0.01) & (v < 0.10)).astype(np.float32)

        Rm = Rotation.from_quat(q[:, [42, 43, 44, 41]]).as_matrix()   # wxyz -> xyzw
        local = np.einsum("tij,thj->thi", Rm.transpose(0, 2, 1),
                          wp - q[:, None, 38:41])
        d = np.maximum(np.maximum(box_lo - local, local - box_hi), 0.0)
        dist = np.linalg.norm(d, axis=-1)                             # [T,2]
        on = dist < reach
        x = np.einsum("thji,thj->thi", wR, q[:, None, 38:41] - wp)    # [T,2,3]

        entry = {"runs": [], "kept": []}
        k = 0
        for run in runs_of(on.max(axis=1) > 0.5, merge_gap):
            a, b = run
            entry["runs"].append([int(a), int(b)])
            if b - a < min_run:
                continue
            if tilt is not None:
                # Whole-run tilt gate: the object-frame axis that points UP at
                # the run's middle must stay within `tilt` degrees of vertical
                # for the entire run. Pure yaw scores zero; a carry that ends
                # in a flip is dropped WHOLE -- no salvaging the stable middle,
                # by policy (2026-08-26): the trainset must not teach that
                # carried objects tumble.
                anc = Rm[a + (b - a) // 2]
                up_local = anc.T @ np.array([0.0, 0.0, 1.0])
                zt = np.einsum("tij,j->ti", Rm[a:b], up_local)[:, 2].clip(-1, 1)
                max_tilt = float(np.degrees(np.arccos(zt)).max())
                if max_tilt > tilt:
                    entry.setdefault("drop", []).append(
                        f"run {run}: max tilt {max_tilt:.0f} deg > {tilt}")
                    continue
            mid = slice(a + (b - a) // 4, b - (b - a) // 4)
            holding = [h for h in (0, 1) if on[mid, h].mean() > 0.5]
            if not holding:
                entry.setdefault("drop", []).append(
                    f"run {run}: no hand holds through the middle"); continue
            ok = np.ones(b - a, bool)
            for h in holding:
                anchor = np.median(x[mid, h], axis=0)
                dev = np.linalg.norm(x[a:b, h] - anchor, axis=-1)
                ok &= dev < band
            span = longest_true_span(ok)
            if span is None or span[1] - span[0] < min_frames:
                got = 0 if span is None else span[1] - span[0]
                entry.setdefault("drop", []).append(
                    f"run {run}: in-band span {got}f < {min_frames}"); continue
            s, e = a + span[0], a + span[1]
            contact = on[s:e].astype(np.float32)
            contact[:, holding] = 1.0        # band-certified holders hold throughout
            np.savez(os.path.join(out, obj, f"{name}__c{k}.npz"),
                     qpos=q[s:e].astype(np.float32),
                     contact=contact, feet=feet[s:e], fps=fps)
            entry["kept"].append([int(s), int(e)])
            k += 1
        report["kept"] += k
        if not k:
            report["inputs_empty"] += 1
        report["clips"][name] = entry
    with open(os.path.join(out, obj, "carve_report.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print(f"[carve] {obj}: {len(files)} solves -> {report['kept']} clips "
          f"({report['inputs_empty']} inputs yielded nothing)")
    return report
