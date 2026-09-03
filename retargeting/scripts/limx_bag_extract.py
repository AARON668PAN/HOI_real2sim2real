"""bag -> robot-only npz at 30 Hz. One file per bag, plus manifest.json. No video.

  q [T,31]    joint positions (MuJoCo/lerobot order), linear-resampled from /joint/state (1 kHz)
  grip_l/grip_r [T,6]  brainco finger flexion 0-100 (thumb bend, thumb rot, index, middle, ring, pinky), held from 10-15 Hz
  t [T]       seconds from bag start
  wbt_base [T,7] (x y z qw qx qy qz) from /teleop_cmd_WBT base_link when present (box only), else absent
  meta: object, bag, dur, n_close_l/r, first_close, release (30 Hz indices, hysteresis 30/15 on mean(index..pinky))
"""
import glob, json, os, sys, traceback
from multiprocessing import Pool
import numpy as np
from pathlib import Path
from rosbags.highlevel import AnyReader
R = "/mnt/data/oss/users/VLA_Data/Fixed-Feet-Mani"; OUT = os.path.expanduser("~/box_vis/extract"); FPS = 30
def events(g, hi=30, lo=15):
    st = False; n = 0; first = -1; last = -1
    for i, v in enumerate(g):
        if not st and v > hi: st = True; n += 1; first = i if first < 0 else first
        elif st and v < lo: st = False; last = i
    return n, first, (last if not st else len(g)), bool(st)
def one(args):
    o, b = args
    name = b.split(o + "/")[1].replace("/", "_")[:-4]; dst = f"{OUT}/{o}/{name}.npz"
    if os.path.exists(dst): return json.load(open(dst[:-4] + ".json"))
    try:
        with AnyReader([Path(b)]) as r:
            t0 = r.start_time; dur = (r.end_time - t0) / 1e9
            conn = {c.topic: c for c in r.connections}
            tq, Q = [], []
            for c_, ts, raw in r.messages(connections=[conn["/joint/state"]]):
                m = r.deserialize(raw, c_.msgtype); tq.append((ts - t0) / 1e9); Q.append(np.asarray(m.q, np.float32))
            tq, Q = np.array(tq), np.array(Q)
            th, H = [], []
            for c_, ts, raw in r.messages(connections=[conn["/brainco1/hand/state"]]):
                th.append((ts - t0) / 1e9); H.append(np.asarray(r.deserialize(raw, c_.msgtype).data, np.float32))
            th, H = np.array(th), np.array(H)
            T = int(np.floor((tq[-1] - tq[0]) * FPS)) + 1; t = tq[0] + np.arange(T) / FPS
            q = np.stack([np.interp(t, tq, Q[:, j]) for j in range(31)], 1).astype(np.float32)
            idx = np.clip(np.searchsorted(th, t, side="right") - 1, 0, len(th) - 1)      # zero-order hold
            Hs = H[idx]; gl, gr = Hs[:, 0::2], Hs[:, 1::2]
            out = dict(q=q, grip_l=gl, grip_r=gr, t=(t - tq[0]).astype(np.float32))
            if "/teleop_cmd_WBT" in conn:
                tw, W = [], []
                for c_, ts, raw in r.messages(connections=[conn["/teleop_cmd_WBT"]]):
                    m = r.deserialize(raw, c_.msgtype); a = next((a for a in m.anchors if a.name == "base_link"), None)
                    if a is None: continue
                    p, qq = a.pose.position, a.pose.orientation; tw.append((ts - t0) / 1e9); W.append([p.x, p.y, p.z, qq.w, qq.x, qq.y, qq.z])
                if W:
                    tw, W = np.array(tw), np.array(W); out["wbt_base"] = np.stack([np.interp(t, tw, W[:, j]) for j in range(7)], 1).astype(np.float32)
            el, er = events(gl[:, 2:].mean(1)), events(gr[:, 2:].mean(1))
            meta = dict(object=o, bag=b.replace(R + "/", ""), name=name, dur=round(dur, 2), T=T, n_close_l=el[0], first_close=el[1], release=el[2], end_closed_l=el[3],
                        n_close_r=er[0], grip_l_max=float(gl[:, 2:].mean(1).max()), grip_r_max=float(gr[:, 2:].mean(1).max()), hand_hz=round(len(th) / dur, 1), joint_hz=round(len(tq) / dur, 0),
                        has_wbt="wbt_base" in out, L_arm_ROM=round(float(np.ptp(q[:, 17:24], 0).sum()), 3), R_arm_ROM=round(float(np.ptp(q[:, 24:31], 0).sum()), 3),
                        start_end_arm_diff=round(float(np.abs(q[0, 17:31] - q[-1, 17:31]).max()), 3))
            os.makedirs(os.path.dirname(dst), exist_ok=True); np.savez_compressed(dst, **out); json.dump(meta, open(dst[:-4] + ".json", "w"))
            return meta
    except Exception as e:
        return dict(object=o, bag=b.replace(R + "/", ""), name=name, err=repr(e)[:200])
if __name__ == "__main__":
    objs = sys.argv[1].split(","); nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    jobs = [(o, b) for o in objs for b in sorted(glob.glob(f"{R}/{o}/*/*/*.bag"))]
    print(len(jobs), "bags", flush=True)
    with Pool(nproc) as p:
        res = []
        for i, m in enumerate(p.imap_unordered(one, jobs, chunksize=2)):
            res.append(m)
            if i % 100 == 0: print(i, m.get("name"), m.get("err", ""), flush=True)
    json.dump(res, open(f"{OUT}/manifest.json", "w"), indent=0)
    ok = [m for m in res if "err" not in m]; print("done", len(ok), "ok,", len(res) - len(ok), "errors")
    for o in objs:
        ms = [m for m in ok if m["object"] == o]; n1 = sum(m["n_close_l"] == 1 and m["n_close_r"] == 0 for m in ms)
        print(f"  {o:20s} {len(ms):5d} ok  single-closure {n1:5d}  ({100*n1/max(len(ms),1):.0f}%)  T median {np.median([m['T'] for m in ms]):.0f}")
    for m in res:
        if "err" in m: print("  ERR", m["bag"], m["err"][:120])
