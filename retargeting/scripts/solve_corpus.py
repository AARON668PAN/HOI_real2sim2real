"""Manifest-driven corpus solver: select_* windows -> robot qpos in processed/v1/.

    python -m retargeting.scripts.solve_corpus --dataset grab
    python -m retargeting.scripts.solve_corpus --dataset grab --execute
    python -m retargeting.scripts.solve_corpus --dataset grab --execute --limit 1
    python -m retargeting.scripts.solve_corpus --dataset all --execute --jobs 64

Without --execute this only prints the plan. With it, each window is loaded,
prepared through pipeline.prepare_scene, and solved. Resume is skip-if-exists.

`--jobs N` runs independent clips in N processes. One clip is still serial
(SQP warm-starts from the previous frame); the speedup is across the corpus.
Keep BLAS at 1 thread (this file already pins that) so 64 workers do not
oversubscribe the machine.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from collections import Counter
from multiprocessing import get_context
from types import SimpleNamespace

_HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _HOID)
MANIFEST_DIR = os.path.join(_HOID, "data/manifests")
OUT_ROOT = os.path.join(_HOID, "data/processed/v1")

# grab/parahome are shelved (2026-08-27): their manifests moved to
# data/pending/manifests and their loaders to retargeting/pending -- solving
# them still works, against the pending tree.
PENDING_MANIFEST_DIR = os.path.join(os.path.dirname(MANIFEST_DIR),
                                    "pending", "manifests")
CORPUS_MANIFEST = {
    "grab": os.path.join(PENDING_MANIFEST_DIR, "grab_carry.json"),
    "parahome": os.path.join(PENDING_MANIFEST_DIR, "parahome_carry.json"),
    "omomo": os.path.join(MANIFEST_DIR, "omomo_carry.json"),
}


def _infer_corpus(path, entries):
    base = os.path.basename(path).lower()
    for name in CORPUS_MANIFEST:
        if name in base:
            return name
    if entries and "text" in entries[0]:
        return "parahome"
    if entries and "/" in str(entries[0].get("seq", "")):
        return "grab"
    return "omomo"


def _load_entry(corpus, entry, robot_height):
    from retargeting.loaders import omomo
    if corpus in ("grab", "parahome"):
        from retargeting.pending.loaders import grab, parahome
    win = entry.get("window")
    if corpus == "grab":
        return grab.load(entry["seq"], robot_height, window=win)
    if corpus == "parahome":
        return parahome.load(entry["seq"], entry["obj"], robot_height, window=tuple(win))
    return omomo.load(entry["seq"], robot_height)


def _pin_threads():
    """One BLAS thread per process so --jobs N actually uses N cores, not N*K."""
    for v in ("OMP", "MKL", "OPENBLAS", "NUMEXPR"):
        os.environ.setdefault(f"{v}_NUM_THREADS", "1")
    os.environ.setdefault("MUJOCO_GL", "disable")


def _solver_for(corpus, obj, rc, rcfg, mc):
    """One InteractionMeshRetargeter per object; clips of that object reuse it."""
    from retargeting.pipeline import (
        build_retargeter_kwargs_from_config,
        create_task_constants,
        setup_object_data,
    )
    from retargeting.utils.assets import asset_name, ensure_object
    from retargeting.utils.solver import InteractionMeshRetargeter

    name = asset_name(corpus, obj)
    ensure_object(corpus, obj)
    tcg = SimpleNamespace(
        object_name=name, object_dir=None, object_sample_count=300,
        ground_range=1.0, ground_size=10,
    )
    c = create_task_constants(rc, mc, tcg, "object_interaction")
    # Scale is per-clip; sample unscaled points once and multiply at solve time.
    opts, _, obj_urdf = setup_object_data(
        "object_interaction", c, None, 1.0, tcg, augmentation=False)
    rt = InteractionMeshRetargeter(
        **build_retargeter_kwargs_from_config(rcfg, c, obj_urdf, "object_interaction"))
    return {"c": c, "rt": rt, "opts": opts}


def _solve_clip(corpus, e, dest_dir, robot_height, rc, rcfg, mc, solvers, fmt,
                tag=""):
    """Solve one window. Returns (status, rec) with status in done/skip/fail."""
    from retargeting.pipeline import _compute_q_init_base, prepare_scene
    from retargeting.utils.assets import clip_id

    cid = clip_id(corpus, e)
    out_path = os.path.join(dest_dir, cid + ".npz")
    obj = e["obj"]
    if os.path.isfile(out_path):
        return "skip", {"ok": True, "id": cid, "obj": obj, "skipped": True}
    t0 = time.time()
    try:
        if obj not in solvers:
            solvers[obj] = _solver_for(corpus, obj, rc, rcfg, mc)
        pack = solvers[obj]
        data = _load_entry(corpus, e, robot_height)
        opts_demo = pack["opts"] * data["scale"]
        scene = prepare_scene(
            data["human_joints"], data["obj_pose"], pack["rt"],
            mc, rcfg, scale=data["scale"])
        qi = _compute_q_init_base(
            "object_interaction", fmt, scene.human,
            scene.object_poses_raw, pack["c"], pack["rt"])
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        pack["rt"].retarget_motion(
            human_joint_motions=scene.human,
            object_poses=scene.object_poses,
            object_poses_augmented=scene.object_poses_augmented,
            object_points_local_demo=opts_demo,
            object_points_local=pack["opts"],
            foot_sticking_sequences=scene.foot_sticking, q_a_init=qi,
            q_nominal_list=None, original=True, dest_res_path=out_path,
        )
        rec = {"ok": True, "id": cid, "obj": obj,
               "T": int(len(data["human_joints"])),
               "scale": round(float(data["scale"]), 4),
               "s": round(time.time() - t0, 1), "scene": scene.summary()}
        print(f"  {tag}{cid}: T={rec['T']} {scene.summary()} {rec['s']:.0f}s",
              flush=True)
        return "done", rec
    except Exception as ex:
        rec = {"ok": False, "id": cid, "obj": obj,
               "error": f"{type(ex).__name__}: {ex}"}
        print(f"  FAIL {tag}{cid}: {ex}", flush=True)
        traceback.print_exc()
        return "fail", rec


def _run_shard(payload):
    """Process one round-robin shard. Spawn-safe: all heavy imports happen here."""
    worker_id, corpus, entries, dest_dir, quiet = payload
    _pin_threads()
    if quiet:
        os.environ["TQDM_DISABLE"] = "1"

    from retargeting.configs import MotionDataConfig
    from retargeting.configs.limits import gentle_robot_config
    from retargeting.configs.retargeter import FootConfig, RetargeterConfig

    fmt = "smplh" if corpus == "omomo" else "smplx"
    rc = gentle_robot_config(root_floor=0.75, posture=True, hip_yaw_cost=0.2)
    mc = MotionDataConfig(data_format=fmt, robot_type="hu_d04")
    rcfg = RetargeterConfig(foot=FootConfig(stick=True))
    robot_height = float(rc.ROBOT_HEIGHT)
    solvers = {}
    done = skip = fail = 0
    log_path = os.path.join(dest_dir, f"solve_log.w{worker_id}.jsonl")
    tag = f"[w{worker_id}] " if quiet else ""
    with open(log_path, "a") as log:
        for e in entries:
            status, rec = _solve_clip(
                corpus, e, dest_dir, robot_height, rc, rcfg, mc, solvers, fmt,
                tag=tag)
            if status == "done":
                done += 1
            elif status == "skip":
                skip += 1
            else:
                fail += 1
            if not rec.get("skipped"):
                log.write(json.dumps(rec) + "\n")
                log.flush()
    return done, skip, fail


def _merge_worker_logs(dest_dir, n_workers, log_path):
    with open(log_path, "a") as out:
        for i in range(n_workers):
            p = os.path.join(dest_dir, f"solve_log.w{i}.jsonl")
            if not os.path.isfile(p):
                continue
            with open(p) as f:
                out.write(f.read())
            os.remove(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--dataset", choices=("grab", "parahome", "omomo", "all"), default=None)
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=1,
                    help="parallel clip workers (1 = serial). 48-64 is the "
                         "useful range on this 192-thread box; one clip cannot "
                         "use more than one core.")
    ap.add_argument("--objects", nargs="*", default=None)
    ap.add_argument("--out", default=OUT_ROOT)
    args = ap.parse_args()

    jobs = []
    if args.manifest:
        entries = json.load(open(args.manifest))
        jobs.append((_infer_corpus(args.manifest, entries), args.manifest, entries))
    else:
        ds = args.dataset or "all"
        names = list(CORPUS_MANIFEST) if ds == "all" else [ds]
        for n in names:
            p = CORPUS_MANIFEST[n]
            if os.path.isfile(p):
                jobs.append((n, p, json.load(open(p))))
            elif ds != "all":
                raise SystemExit(f"missing manifest {p}")
    if not jobs:
        raise SystemExit("pass --manifest or --dataset")

    if args.objects:
        want = set(args.objects)
        jobs = [(c, p, [e for e in ents if e["obj"] in want]) for c, p, ents in jobs]

    total = 0
    for corpus, path, entries in jobs:
        by_obj = Counter(e["obj"] for e in entries)
        print(f"[solve_corpus] {corpus}: {len(entries)} windows, {len(by_obj)} objects "
              f"from {path}")
        for o, n in by_obj.most_common():
            print(f"  {o:20s} {n}")
        total += len(entries)
    print(f"[solve_corpus] {total} windows planned -> {args.out}/<corpus>/")
    if not args.execute:
        print("pass --execute to solve")
        return

    _pin_threads()
    from retargeting.utils.assets import clip_id, ensure_object

    n_jobs = max(1, args.jobs)
    done = fail = skip = 0
    n_run = 0
    t_all = time.time()
    for corpus, path, entries in jobs:
        dest_dir = os.path.join(args.out, corpus)
        os.makedirs(dest_dir, exist_ok=True)
        log_path = os.path.join(dest_dir, "solve_log.jsonl")
        pending = []
        for e in entries:
            if os.path.isfile(os.path.join(dest_dir, clip_id(corpus, e) + ".npz")):
                skip += 1
                continue
            pending.append(e)
        if args.limit:
            pending = pending[:max(0, args.limit - n_run)]
        if not pending:
            continue
        for obj in sorted({e["obj"] for e in pending}):
            ensure_object(corpus, obj)
        n_run += len(pending)
        workers = min(n_jobs, len(pending))
        print(f"[solve_corpus] {corpus}: {len(pending)} to solve, "
              f"{workers} workers", flush=True)
        if workers == 1:
            d, s, f = _run_shard((0, corpus, pending, dest_dir, False))
            _merge_worker_logs(dest_dir, 1, log_path)
        else:
            shards = [
                (i, corpus, pending[i::workers], dest_dir, True)
                for i in range(workers)
            ]
            ctx = get_context("spawn")
            try:
                with ctx.Pool(workers) as pool:
                    parts = pool.map(_run_shard, shards)
            except Exception as e:
                print(f"[solve_corpus] {corpus}: worker pool died: {e!r}",
                      flush=True)
                _merge_worker_logs(dest_dir, workers, log_path)
                raise
            d = s = f = 0
            for dd, ss, ff in parts:
                d += dd
                s += ss
                f += ff
            _merge_worker_logs(dest_dir, workers, log_path)
        done += d
        skip += s
        fail += f
        if args.limit and n_run >= args.limit:
            print(f"[solve_corpus] hit --limit {args.limit}")
            break
    _summary(done, skip, fail, t_all)


def _summary(done, skip, fail, t0):
    print(f"[solve_corpus] wrote {done}  skipped {skip}  failed {fail}  "
          f"in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
