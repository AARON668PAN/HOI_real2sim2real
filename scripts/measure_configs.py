"""Sample every conditioning configuration on the same clips and seed, then measure.

Feeds the openResult acceptance page. Everything here is generation + orchestration; the
metrics themselves come from scripts/traj_metrics.py, which is the single implementation
of sole penetration and hand-object surface distance in this project. Defining them a
second time here is how two numbers for the same quantity start disagreeing.

Held fixed across configurations so that the configuration is the only variable: the same
six held-out clips (sub16/sub17, never trained on), the same diffusion seed, the same
window, and the object mesh each clip actually uses.

    python scripts/measure_configs.py --out /tmp/configs.json
"""

import argparse
import json
import os
import subprocess
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HF = os.path.join(ROOT, "hoifhli_release")
OBJ = 38  # hu_d04 qpos: object pose starts here
COND_FRAMES = [0, 29, 59, 89, 119]

CONFIGS = {
    "uncond": dict(exp="hu_d04_full", data="hu_d04_omomo", cond=False),
    "cond": dict(exp="hu_d04_cond_geom", data="hu_d04_omomo", cond=True),
    "cond_text": dict(exp="hu_d04_cond_text", data="hu_d04_omomo_text", cond=True),
    "cond_text_guided": dict(exp="hu_d04_cond_text", data="hu_d04_omomo_text", cond=True,
                             guide=1.5, w_way=4.0),
    # The official CoarseNet loss set (FK-to-GT on hands and feet, object keypoints in
    # world and in the wrist frame) plus the BPS shape descriptor, and the same again with
    # CHOIS's static-object conditioning. One variable between the last two.
    "v2_official": dict(exp="hu_d04_v2_official", data="hu_d04_full_v2", cond=True),
    "v2_static": dict(exp="hu_d04_v2_static", data="hu_d04_full_v2", cond=True),
    # Same as v2_official with the in-wrist loss gated by contact, the way upstream gates
    # it. Ungated it pulls the object back onto the hand after it has been put down.
    "v3_gated": dict(exp="hu_d04_v3_gated", data="hu_d04_full_v2", cond=True),
}


def sample(name, cfg, out_dir, num, seed):
    ck = os.path.join(HF, f"experiments/{cfg['exp']}/weights/model-200000.pt")
    cmd = [sys.executable, "-m", "manip.coarsenet.sample_coarsenet",
           "--ckpt", ck, "--data-folder", f"./data/{cfg['data']}",
           "--num", str(num), "--fps", "30", "--out-dir", out_dir]
    if cfg["cond"]:
        cmd += ["--cond-from", "test", "--no-replace", "--seed", str(seed)]
        if cfg.get("guide"):
            cmd += ["--guide-scale", str(cfg["guide"]),
                    "--guide-w-way", str(cfg.get("w_way", 0.0)),
                    "--guide-w-static", "0", "--guide-steps", "30"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="2", MUJOCO_GL="egl")
    r = subprocess.run(cmd, cwd=HF, env=env, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{name} sampling failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")


def metrics(npz, obj_name):
    """sole penetration + hand-object surface distance, from traj_metrics.py."""
    r = subprocess.run(
        [sys.executable, os.path.join(ROOT, "scripts/traj_metrics.py"),
         "--npz", npz, "--object", obj_name, "--json"],
        cwd=ROOT, env=dict(os.environ, MUJOCO_GL="egl"), capture_output=True, text=True)
    return json.loads(r.stdout)[0]


def wrist_object_tail(npz, gt, obj_name, frac=1 / 3):
    """How much closer than ground truth the object sits to the nearer wrist over the last
    `frac` of the clip -- i.e. after it has been put down.

    Added because nothing else here catches it. Hand-object distance is reported as a
    median over the whole clip, and the good frames during the carry swamp the tail, so a
    run where the object drifts back onto the hand after release scores the same as one
    where it stays put. It was visible in a video before it was visible in a number.
    """
    m = mujoco.MjModel.from_xml_path(
        os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting/models",
                     "hu_d04", f"hu_d04_31dof_w_{obj_name}.xml"))
    d = mujoco.MjData(m)
    w = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_wrist_roll_link")
         for s in ("left", "right")]

    def nearest(q):
        out = []
        for t in range(len(q)):
            d.qpos[:] = q[t]
            mujoco.mj_forward(m, d)
            out.append(float(np.linalg.norm(d.xpos[w] - q[t, OBJ:OBJ + 3], axis=1).min()))
        return np.asarray(out) * 100

    a, b = np.load(npz)["qpos"], np.load(gt)["qpos"]
    n = min(len(a), len(b))
    k = int(n * (1 - frac))
    return float(nearest(a[:n])[k:].mean() - nearest(b[:n])[k:].mean())


def object_error(npz, gt):
    """Object trajectory error and resting-height bias against the clip it came from."""
    a, b = np.load(npz)["qpos"], np.load(gt)["qpos"]
    n = min(len(a), len(b))
    pa, pb = a[:n, OBJ:OBJ + 3], b[:n, OBJ:OBJ + 3]
    # Height bias is read on the stillest 30 frames of the *ground truth*: that is where
    # the object is demonstrably resting, so any offset there is the model floating it
    # rather than a genuine lift.
    k = int(np.argmin([pb[i:i + 30, 2].std() for i in range(max(n - 30, 1))]))
    return (float(np.linalg.norm(pa - pb, axis=1).mean() * 100),
            float((pa[k:k + 30, 2].mean() - pb[k:k + 30, 2].mean()) * 100),
            [float(np.linalg.norm(pa[c] - pb[c]) * 100) for c in COND_FRAMES if c < n])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/configs.json")
    ap.add_argument("--num", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-sampling", action="store_true")
    args = ap.parse_args()

    res = {}
    for name, cfg in CONFIGS.items():
        d = os.path.join(ROOT, "results/acc", name)
        if not args.skip_sampling:
            os.makedirs(d, exist_ok=True)
            print(f"sampling {name} ...", flush=True)
            sample(name, cfg, d, args.num, args.seed)

        per = []
        for i in range(args.num):
            f = os.path.join(d, f"sample_{i}.npz")
            if not os.path.exists(f):
                continue
            z = np.load(f)
            # The unconditional model has no object identity, so there is no correct mesh
            # for it; largebox is named only so traj_metrics has something to load, and
            # every object-relative number is left out of the record below.
            o = str(z["object"]) if "object" in z.files else "largebox"
            m = metrics(f, o)
            gt = os.path.join(d, f"sample_{i}_gt.npz")
            row = {"object": o, "sole_z_min_cm": m["sole_z_min_cm"],
                   "lift_max_cm": m["lift_max_cm"],
                   "hand_surface_med_cm": m["hand_surface_med_cm"]}
            if os.path.exists(gt):
                e, bias, wp = object_error(f, gt)
                row.update(obj_traj_err_cm=e, obj_height_bias_cm=bias,
                           waypoint_err_cm=float(np.median(wp)) if wp else None,
                           wrist_pull_cm=wrist_object_tail(f, gt, o))
            per.append(row)
            print(f"  {name} {i} {o}: {row}", flush=True)
        res[name] = per

    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
