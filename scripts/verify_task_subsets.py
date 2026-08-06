"""Independently re-measure sampled segments from the four task manifests.

`build_task_subsets.py` assigns each segment a task using pelvis travel and object size.
Re-measuring those two would prove nothing -- they are what the assignment was made from.
This measures the things the assignment did NOT see, so a wrong label can actually show up:

  hands_observed   How many wrists are actually on the object during the window. The
                   manifests infer this from object size (`hands_inferred_from: size`),
                   which is the weakest link in the whole classification: nothing in GRAB
                   exceeds 24 cm and nothing in OMOMO falls below 36 cm, so the proxy is
                   untested at both ends and only ParaHome sits where it could be wrong.

  foot_travel_cm   The plan's wording for in-place is "双脚保持" -- feet planted -- but the
                   assignment used the ROOT's travel. Those come apart exactly when the
                   subject pivots or shuffles, so the feet are the independent check.

  obj_move_cm      Whether the window contains the manipulation at all. A ParaHome caption
                   whose frame range is off by a few seconds, or an OMOMO clip whose object
                   never really left the floor, shows up here as a near-zero displacement.

Measured on whatever representation each manifest points at -- source human joints for
GRAB and ParaHome, the retargeted robot for OMOMO -- because that is what a consumer of
each manifest would load. Reported per corpus so the difference stays visible.

    python scripts/verify_task_subsets.py --per-task 6 --json
"""

import argparse
import glob
import json
import os
import pickle

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data/raw")
SUBSETS = os.path.join(ROOT, "data/subsets")
PKG = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting")
GRABD = os.path.join(RAW, "grab", "GRAB")
OBJ_Q = 7 + 31

# A wrist counts as on the object when it is within the object's own half-extent plus this.
# Half-extent scales the test with the object -- a 4 cm cube and a 172 cm floor lamp cannot
# share an absolute distance -- and 15 cm is roughly forearm-to-knuckle, i.e. the slack
# between a wrist joint and where the hand actually touches.
REACH_MARGIN = 0.15


def _travel(xy):
    return float(np.linalg.norm(xy - xy[0], axis=1).max()) * 100 if len(xy) else 0.0


def _hand_stats(lw, rw, obj_c, extent):
    """(both-hands %, one-hand %) over the window."""
    thr = extent / 2 + REACH_MARGIN
    dl = np.linalg.norm(lw - obj_c, axis=1) < thr
    dr = np.linalg.norm(rw - obj_c, axis=1) < thr
    both = float((dl & dr).mean()) * 100
    any_ = float((dl | dr).mean()) * 100
    return both, any_


def verify_grab(rec):
    import torch
    import smplx
    import trimesh

    sbj, seq = rec["id"].split("/")
    d = np.load(f"{GRABD}/grab/{sbj}/{seq}.npz", allow_pickle=True)
    a, b = rec["window"]
    step = max(1, (b - a) // 60)
    T = list(range(a, b + 1, step))
    p = d["body"].item()["params"]
    vt = trimesh.load(os.path.join(GRABD, d["body"].item()["vtemp"]), process=False).vertices
    m = smplx.create(os.path.join(RAW, "smplx_models"), model_type="smplx",
                     gender=str(d["gender"]), use_pca=True, num_pca_comps=int(d["n_comps"]),
                     flat_hand_mean=True, v_template=torch.tensor(vt, dtype=torch.float32),
                     batch_size=len(T))
    kw = {k: torch.tensor(np.asarray(p[k])[T], dtype=torch.float32)
          for k in ("transl", "global_orient", "body_pose", "left_hand_pose", "right_hand_pose")}
    with torch.no_grad():
        J = m(**kw).joints.numpy()
    obj_c = np.asarray(d["object"].item()["params"]["transl"])[T]
    # SMPL-X: 20 left wrist, 21 right wrist, 7/8 ankles.
    both, any_ = _hand_stats(J[:, 20], J[:, 21], obj_c, rec["obj_cm"] / 100)
    return {"both_hands_pct": both, "any_hand_pct": any_,
            "foot_travel_cm": max(_travel(J[:, 7, :2]), _travel(J[:, 8, :2])),
            "obj_move_cm": _travel(obj_c[:, :2] if obj_c.ndim == 2 else obj_c)}


def verify_parahome(rec):
    sd = os.path.join(RAW, "parahome", "seq", rec["id"])
    jp = pickle.load(open(f"{sd}/joint_positions.pkl", "rb"))
    ot = pickle.load(open(f"{sd}/object_transformations.pkl", "rb"))
    a, b = rec["window"]
    step = max(1, (b - a) // 60)
    T = list(range(a, min(b, len(jp) - 1) + 1, step))
    key = f"{rec['obj']}_base"
    obj_c = np.array([ot[t][key][:3, 3] for t in T])
    # rows verified against bone_vectors: 10 jRightWrist, 14 jLeftWrist, 17/21 ankles.
    both, any_ = _hand_stats(jp[T][:, 14], jp[T][:, 10], obj_c, rec["obj_cm"] / 100)
    return {"both_hands_pct": both, "any_hand_pct": any_,
            "foot_travel_cm": max(_travel(jp[T][:, 17, :2]), _travel(jp[T][:, 21, :2])),
            "obj_move_cm": _travel(obj_c[:, :2])}


def verify_omomo(rec):
    import mujoco

    os.environ.setdefault("MUJOCO_GL", "egl")
    obj = rec["obj"]
    f = os.path.join(ROOT, f"data/hu_d04_retargeted/{obj}/{rec['id']}_original.npz")
    q = np.load(f)["qpos"]
    a, b = rec["window"]
    step = max(1, (b - a) // 60)
    T = list(range(a, min(b, len(q) - 1) + 1, step))
    m = mujoco.MjModel.from_xml_path(f"{PKG}/models/hu_d04/hu_d04_31dof_w_{obj}.xml")
    d = mujoco.MjData(m)
    ids = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
           for n in ("left_hand_contact", "right_hand_contact",
                     "left_foot_contact_center", "right_foot_contact_center")}
    lw, rw, lf, rf = [], [], [], []
    for t in T:
        d.qpos[:] = q[t]
        mujoco.mj_forward(m, d)
        lw.append(d.xpos[ids["left_hand_contact"]].copy())
        rw.append(d.xpos[ids["right_hand_contact"]].copy())
        lf.append(d.xpos[ids["left_foot_contact_center"]].copy())
        rf.append(d.xpos[ids["right_foot_contact_center"]].copy())
    obj_c = q[T][:, OBJ_Q:OBJ_Q + 3]
    both, any_ = _hand_stats(np.array(lw), np.array(rw), obj_c, rec["obj_cm"] / 100)
    return {"both_hands_pct": both, "any_hand_pct": any_,
            "foot_travel_cm": max(_travel(np.array(lf)[:, :2]), _travel(np.array(rf)[:, :2])),
            "obj_move_cm": _travel(obj_c[:, :2])}


VERIFY = {"grab": verify_grab, "parahome": verify_parahome, "omomo": verify_omomo}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-task", type=int, default=6)
    ap.add_argument("--both-hands-pct", type=float, default=50.0,
                    help="window %% with both wrists on the object, above which the segment "
                         "reads as bimanual")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out = {}
    for mp in sorted(glob.glob(os.path.join(SUBSETS, "t*/manifest.json"))):
        man = json.load(open(mp))
        task = man["name"]
        expect_two = "bimanual" in task
        # Sample evenly across the corpora that contribute, so a task carried mostly by one
        # corpus does not hide the other's errors.
        picks = []
        srcs = {c: v for c, v in man["sources"].items() if v}
        per = max(1, args.per_task // max(1, len(srcs)))
        for c, recs in srcs.items():
            idx = rng.choice(len(recs), size=min(per, len(recs)), replace=False)
            picks += [(c, recs[int(i)]) for i in idx]

        rows = []
        for c, rec in picks:
            try:
                mm = VERIFY[c](rec)
            except Exception as e:
                rows.append({"corpus": c, "id": rec["id"], "error": f"{type(e).__name__}: {e}"})
                continue
            observed_two = mm["both_hands_pct"] >= args.both_hands_pct
            rows.append({
                "corpus": c, "id": rec["id"], "window": rec["window"], "obj": rec["obj"],
                "obj_cm": rec["obj_cm"], "assigned_travel_cm": rec["travel_cm"],
                **{k: round(v, 1) for k, v in mm.items()},
                "hand_match": bool(observed_two == expect_two),
            })
            print(f"  {task:26s} {c:9s} {rec['id'][:26]:26s} "
                  f"both={mm['both_hands_pct']:5.1f}% feet={mm['foot_travel_cm']:6.1f}cm "
                  f"obj={mm['obj_move_cm']:6.1f}cm "
                  f"{'ok' if observed_two == expect_two else 'MISMATCH'}", flush=True)
        ok = [r for r in rows if "error" not in r]
        out[task] = {
            "n": len(ok),
            "hand_match_pct": round(100 * np.mean([r["hand_match"] for r in ok]), 1) if ok else None,
            "foot_travel_cm_med": round(float(np.median([r["foot_travel_cm"] for r in ok])), 1) if ok else None,
            "obj_move_cm_med": round(float(np.median([r["obj_move_cm"] for r in ok])), 1) if ok else None,
            "rows": rows,
        }

    if args.json:
        p = os.path.join(SUBSETS, "verify.json")
        json.dump(out, open(p, "w"), indent=2, ensure_ascii=False)
        print(f"\n-> {p}")
    for t, v in out.items():
        print(f"{t:28s} n={v['n']:3d}  hand_match={v['hand_match_pct']}%  "
              f"feet_med={v['foot_travel_cm_med']}cm  obj_med={v['obj_move_cm_med']}cm")


if __name__ == "__main__":
    main()
