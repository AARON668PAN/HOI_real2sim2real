"""Publish GRAIL v9 solves as carve-schema clips: contact window only.

Unlike BONES (fake box welded to the palm for the whole take), GRAIL solves
already carry the real object trajectory (qpos[38:45] = proxy box pose) and a
measured hold window from the recon (meta["window"] = [a, b], first contact
-> end of the hold, after the SETTLE trim). The carve keeps ONLY [a, b]:
no reach-in, no empty-hand frames -- contact for the holding (right) hand is
1.0 on every published frame.

  input     data/processed/v1/<solve_dir>/<seq>.npz + <seq>_meta.json
            (retargeting/scripts/grail_ik_run_one.sh output: v8 lock layer)
  list      data/manifests/grail_table_onehand_rot45_clean.json (default)
  output    data/processed/carry/grail/<proxy>/<obj>__<clip>__c0.npz with
            {qpos, contact, feet, fps}; <proxy> = grailbox_WxDxH (cm) is the
            per-clip box sized from the recon contact cloud; its mesh/URDF/
            MJCF come from utils.fakebox.ensure_fakebox_assets(proxy, dims),
            so dataset.build resolves the geometry unchanged.
            Name: pickup_table__alcohol_0__000 -> alcohol_0__000__c0, so the
            pack's stem split (name.split("__")[0]) groups the clips of one
            object instance (alcohol_0) on one side of train/test.
  feet      carve's labeller rule (sole < 1 cm AND slow < 0.10 m/s).
  manifest  data/manifests/grail_carve.json: per clip name/seq/proxy/dims/
            window/frames + the grail_ik_measure metrics and the proposed
            criteria flags (pass_core7, pass_core7_lim) so a pack can be
            built from any subset without re-carving.

    python -m retargeting.scripts.objectize_grail [--solve grail_ik_v9_full]
        [--list ...rot45_clean.json] [--metrics metrics_table.json]
        [--pass-only core7|core7_lim] [--procs 16] [--limit N]
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

_HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _HOID)

from HOI.utils import paths                                   # noqa: E402
from retargeting.utils.carve import FOOT_FRAMES, robot_pass   # noqa: E402
from retargeting.utils.fakebox import ensure_fakebox_assets   # noqa: E402

LIST = os.path.join(_HOID, "data/manifests/grail_table_onehand_rot45_clean.json")
OUT = os.path.join(_HOID, "data/processed/carry/grail")
MANIFEST = os.path.join(_HOID, "data/manifests/grail_carve.json")
CRIT = {"pt_med": ("pt_med", 1.5), "pt_max": ("pt_max", 3.0), "normal": ("normal", 10.0),
        "slab": ("slab", 0.5), "vel": ("vel", 4.0), "acc_ratio": ("acc_ratio", 1.5),
        "wrist": ("wrist", 60.0), "lim_max": ("lim_max", 10.0)}
CORE7 = ["pt_med", "pt_max", "normal", "slab", "vel", "acc_ratio", "wrist"]

_G = {}


def _init(mjcf):
    import mujoco
    m = mujoco.MjModel.from_xml_path(mjcf)
    _G["model"], _G["data"] = m, mujoco.MjData(m)
    _G["fids"] = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_foot_contact_{p}") for s, p in FOOT_FRAMES]
    _G["wids"] = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_wrist_roll_link") for s in ("left", "right")]


def carve_name(seq):
    parts = seq.split("__")            # pickup_table__alcohol_0__000
    return "__".join(parts[1:]) if len(parts) >= 3 else seq


def one(job):
    seq, solve_dir, out_root = job
    try:
        src = os.path.join(solve_dir, seq + ".npz")
        if not os.path.isfile(src):
            return dict(seq=seq, err="no solve")
        m = json.load(open(os.path.join(solve_dir, seq + "_meta.json")))
        a, b = [int(x) for x in m["window"]]
        z = np.load(src, allow_pickle=True)
        qpos = np.asarray(z["qpos"], np.float64)
        fps = float(z["fps"]) if "fps" in z.files else 30.0
        b = min(b, len(qpos))
        q = qpos[a:b]
        if len(q) < 30:
            return dict(seq=seq, err=f"window {b - a} < 30 frames")
        proxy, dims = m["proxy"], [float(x) for x in m["dims"]]
        ensure_fakebox_assets(proxy, dims=dims)
        fz, fxy, _, _ = robot_pass(q, _G["model"], _G["data"], _G["fids"], _G["wids"])
        v = np.linalg.norm(np.diff(fxy, axis=0), axis=-1) * fps
        v = np.concatenate([v, v[-1:]])
        feet = ((fz < 0.01) & (v < 0.10)).astype(np.float32)
        contact = np.zeros((len(q), 2), np.float32)
        contact[:, 1] = 1.0                      # GRAIL one-hand = right hand
        name = carve_name(seq) + "__c0"
        d = os.path.join(out_root, proxy)
        os.makedirs(d, exist_ok=True)
        np.savez(os.path.join(d, name + ".npz"), qpos=q.astype(np.float32), contact=contact, feet=feet, fps=fps)
        return dict(seq=seq, name=name, proxy=proxy, dims=dims, window=[a, b], frames=int(len(q)), fps=fps,
                    stance_frac=round(float(feet.mean()), 3), path=os.path.relpath(os.path.join(d, name + ".npz"), _HOID), err="")
    except Exception as e:                       # noqa: BLE001
        return dict(seq=seq, err=repr(e)[:200])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solve", default="grail_ik_v9_full", help="dir name under data/processed/v1/")
    ap.add_argument("--list", default=LIST)
    ap.add_argument("--metrics", default=os.path.join(_HOID, "data/processed/v1/grail_ik_v9_full/metrics_table.json"))
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--pass-only", default="", choices=["", "core7", "core7_lim"])
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    solve_dir = os.path.join(_HOID, "data/processed/v1", args.solve)
    seqs = json.load(open(args.list))
    seqs = [s if isinstance(s, str) else (s.get("seq") or s.get("seq_id")) for s in seqs]
    metrics = {}
    if os.path.isfile(args.metrics):
        for r in json.load(open(args.metrics)):
            flags = {k: (r.get(c) is not None and float(r[c]) <= thr) for k, (c, thr) in CRIT.items()}
            metrics["pickup_table__" + r["seq"]] = dict(
                {k: r.get(k) for k in ["reach", "pt_med", "pt_max", "normal", "slab", "vel", "acc_ratio", "wrist", "elbow", "lim_max"]},
                pass_core7=all(flags[k] for k in CORE7), pass_core7_lim=all(flags.values()))
    if args.pass_only:
        key = "pass_" + args.pass_only
        seqs = [s for s in seqs if metrics.get(s, {}).get(key)]
    if args.limit:
        seqs = seqs[: args.limit]
    os.environ.setdefault("MUJOCO_GL", "disable")
    with Pool(args.procs, initializer=_init, initargs=(paths.MJCF,)) as p:
        rows = p.map(one, [(s, solve_dir, args.out) for s in seqs], chunksize=4)
    ok = [r for r in rows if not r["err"]]
    for r in ok:
        r["metrics"] = metrics.get(r["seq"])
    json.dump({"solve": args.solve, "list": os.path.relpath(args.list, _HOID), "pass_only": args.pass_only or None,
               "criteria": {k: f"{c} <= {thr}" for k, (c, thr) in CRIT.items()}, "clips": ok,
               "failed": [r for r in rows if r["err"]]}, open(args.manifest, "w"), indent=1)
    fr = np.array([r["frames"] for r in ok]) if ok else np.zeros(0)
    print(f"[objectize_grail] {len(ok)} clips -> {args.out}  ({len(rows) - len(ok)} failed)  "
          f"frames med {np.median(fr):.0f} min {fr.min() if len(fr) else 0} max {fr.max() if len(fr) else 0}  "
          f"proxies {len({r['proxy'] for r in ok})}  pass_core7 {sum(bool((r['metrics'] or {}).get('pass_core7')) for r in ok)}  "
          f"pass_core7_lim {sum(bool((r['metrics'] or {}).get('pass_core7_lim')) for r in ok)}")
    for r in rows:
        if r["err"]:
            print("  FAIL", r["seq"], r["err"])


if __name__ == "__main__":
    main()
