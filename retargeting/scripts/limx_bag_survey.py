"""Per-object survey over sampled bags: which arm moves, hand grip signal (brainco 6 fingers/hand), grasp events, end state."""
import glob, json, os, sys, numpy as np
from pathlib import Path
from rosbags.highlevel import AnyReader
R = "/mnt/data/oss/users/VLA_Data/Fixed-Feet-Mani"; OUT = os.path.expanduser("~/box_vis/out"); N = int(sys.argv[2]) if len(sys.argv) > 2 else 15
LARM, RARM = list(range(17, 24)), list(range(24, 31))
def events(g, hi=30, lo=15):
    """grip 0-100 -> (n_close_events, closed_frac, first_close_t_idx, last_open_t_idx) with hysteresis."""
    st = False; n = 0; first = -1; last = -1; closed = np.zeros(len(g), bool)
    for i, v in enumerate(g):
        if not st and v > hi: st = True; n += 1; first = i if first < 0 else first
        elif st and v < lo: st = False; last = i
        closed[i] = st
    return n, float(closed.mean()), first, (last if not st else len(g)), bool(st)
res = {}
for o in sys.argv[1].split(","):
    bags = sorted(glob.glob(f"{R}/{o}/*/*/*.bag")); pick = [bags[int(i)] for i in np.linspace(0, len(bags) - 1, min(N, len(bags)))]
    rows = []
    for b in pick:
        try:
            with AnyReader([Path(b)]) as r:
                js = [c for c in r.connections if c.topic == "/joint/state"]; hs = [c for c in r.connections if c.topic == "/brainco1/hand/state"]
                Q = []; k = 0
                for conn, ts, raw in r.messages(connections=js):
                    if k % 10 == 0: m = r.deserialize(raw, conn.msgtype); Q.append(np.asarray(m.q, np.float32))
                    k += 1
                Q = np.array(Q); H = np.array([np.asarray(r.deserialize(raw, conn.msgtype).data, np.float32) for conn, ts, raw in r.messages(connections=hs)])
                L, Rh = H[:, 0::2], H[:, 1::2]                       # 6 per hand: thumb bend, thumb rot, index, middle, ring, pinky (0-100)
                gl, gr = L[:, 2:].mean(1), Rh[:, 2:].mean(1)         # finger flexion (index..pinky)
                el, er = events(gl), events(gr)
                rows.append(dict(bag=b.split(o + "/")[1], dur=round((r.end_time - r.start_time) / 1e9, 1), nq=len(Q), nh=len(H),
                    L_arm_ROM=round(float(np.ptp(Q[:, LARM], 0).sum()), 2), R_arm_ROM=round(float(np.ptp(Q[:, RARM], 0).sum()), 2),
                    L_grip_max=round(float(gl.max()), 0), R_grip_max=round(float(gr.max()), 0), L_thumb_rot_med=round(float(np.median(L[:, 1])), 0),
                    L_events=el[0], L_closed_frac=round(el[1], 2), L_first_close_s=round(el[2] / max(len(gl), 1) * (r.end_time - r.start_time) / 1e9, 1) if el[2] >= 0 else None,
                    L_release_s=round(el[3] / max(len(gl), 1) * (r.end_time - r.start_time) / 1e9, 1) if el[2] >= 0 else None, L_end_closed=el[4],
                    R_events=er[0], R_closed_frac=round(er[1], 2),
                    start_end_arm_diff=round(float(np.abs(Q[0, LARM + RARM] - Q[-1, LARM + RARM]).max()), 2)))
        except Exception as e: rows.append(dict(bag=b.split(o + "/")[1], err=repr(e)[:120]))
    ok = [x for x in rows if "err" not in x]
    def col(k): return np.array([x[k] for x in ok], float)
    s = dict(n=len(ok), errs=len(rows) - len(ok), dur_med=float(np.median(col("dur"))),
             L_arm_ROM_med=float(np.median(col("L_arm_ROM"))), R_arm_ROM_med=float(np.median(col("R_arm_ROM"))), R_arm_ROM_max=float(col("R_arm_ROM").max()),
             L_grip_max_med=float(np.median(col("L_grip_max"))), R_grip_max_max=float(col("R_grip_max").max()),
             L_events_hist={int(k): int(v) for k, v in zip(*np.unique(col("L_events"), return_counts=True))}, R_events_hist={int(k): int(v) for k, v in zip(*np.unique(col("R_events"), return_counts=True))},
             L_end_closed=int(sum(x["L_end_closed"] for x in ok)), start_end_arm_diff_med=float(np.median(col("start_end_arm_diff"))), start_end_arm_diff_max=float(col("start_end_arm_diff").max()),
             hold_s_med=float(np.median([x["L_release_s"] - x["L_first_close_s"] for x in ok if x["L_first_close_s"] is not None])) if any(x["L_first_close_s"] is not None for x in ok) else None)
    res[o] = dict(summary=s, rows=rows)
    print(o, json.dumps(s), flush=True)
json.dump(res, open(f"{OUT}/bag_survey.json", "w"), indent=1)
