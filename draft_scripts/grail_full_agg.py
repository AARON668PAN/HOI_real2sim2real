import sys, re, json, numpy as np, subprocess
sys.path.insert(0, "draft_scripts")
out = subprocess.run([sys.executable, "draft_scripts/grail_ik_multi_table.py", sys.argv[1]], capture_output=True, text=True).stdout.splitlines()
hdr = [h.strip() for h in out[0].split("|")]
rows = []
for l in out[1:]:
    c = [x.strip() for x in l.split("|")]
    if len(c) != len(hdr): continue
    d = dict(zip(hdr, c))
    if d["done"] != "True" or d["pt_med"] == "?": continue
    for k in ["reach","pt_med","pt_max","normal","slab","hull","vel","acc","sqp_acc","elbow","wrist"]:
        d[k] = float(d[k]) if d[k] != "?" else np.nan
    d["lim"] = json.loads(d["limits"]) if d["limits"] != "?" else None
    d["lim_frames"] = sum(d["lim"]) if d["lim"] else np.nan
    d["lim_max"] = max(d["lim"]) if d["lim"] else np.nan
    d["acc_ratio"] = d["acc"] / max(d["sqp_acc"], 1)
    rows.append(d)
n = len(rows)
print(f"clips with full metrics: {n}")
def q(v): v = np.array(v, float); v = v[~np.isnan(v)]; return f"med {np.median(v):.2f}  p90 {np.percentile(v,90):.2f}  max {v.max():.2f}"
for k, name in [("pt_med","palm→target median (cm)"),("pt_max","palm→target max (cm)"),("normal","palm normal vs face (deg)"),("slab","slab penetration max (cm)"),("hull","hull penetration max (cm)"),("vel","joint speed max (rad/s)"),("acc","arm acc p90"),("sqp_acc","SQP arm acc p90"),("acc_ratio","acc / SQP acc"),("elbow","elbow swivel max (deg)"),("wrist","wrist bend max (deg)"),("lim_frames","joint-limit frames (sum)"),("lim_max","joint-limit frames (worst joint)")]:
    print(f"{name:34s} {q([r[k] for r in rows])}")
crit = {"pt_med<=1.5": lambda r: r["pt_med"] <= 1.5, "pt_max<=3": lambda r: r["pt_max"] <= 3.0, "normal<=10": lambda r: r["normal"] <= 10,
        "slab<=0.5": lambda r: r["slab"] <= 0.5, "vel<=4": lambda r: r["vel"] <= 4.0, "acc<=1.5xSQP": lambda r: r["acc_ratio"] <= 1.5,
        "wrist<=60": lambda r: r["wrist"] <= 60, "elbow<=60": lambda r: r["elbow"] <= 60, "limit_frames==0": lambda r: r["lim_frames"] == 0, "limit_worst<=10": lambda r: r["lim_max"] <= 10}
print("\nper-criterion pass count:")
for k, f in crit.items():
    print(f"  {k:18s} {sum(f(r) for r in rows):4d}/{n}  ({100*sum(f(r) for r in rows)/n:.1f}%)")
core = ["pt_med<=1.5","pt_max<=3","normal<=10","slab<=0.5","vel<=4","acc<=1.5xSQP","wrist<=60"]
allc = core + ["limit_worst<=10"]
pc = [r for r in rows if all(crit[k](r) for k in core)]
pa = [r for r in rows if all(crit[k](r) for k in allc)]
print(f"\nall core (no limit criterion): {len(pc)}/{n} ({100*len(pc)/n:.1f}%)   core+limit_worst<=10: {len(pa)}/{n} ({100*len(pa)/n:.1f}%)")
fails = [r for r in rows if not all(crit[k](r) for k in allc)]
from collections import Counter
print("failure reasons (a clip may have several):", Counter(k for r in fails for k in allc if not crit[k](r)))
print("worst 12 by pt_max:")
for r in sorted(rows, key=lambda r: -r["pt_max"])[:12]:
    print(f"  {r['seq']:28s} reach {r['reach']:.2f} pt {r['pt_med']:.1f}/{r['pt_max']:.1f} n {r['normal']:.0f} slab {r['slab']:.2f} vel {r['vel']:.1f} acc {r['acc']:.0f}/{r['sqp_acc']:.0f} wrist {r['wrist']:.0f} lim {r['limits']}")
print("worst 12 by wrist:")
for r in sorted(rows, key=lambda r: -r["wrist"])[:12]:
    print(f"  {r['seq']:28s} reach {r['reach']:.2f} pt {r['pt_med']:.1f}/{r['pt_max']:.1f} n {r['normal']:.0f} slab {r['slab']:.2f} vel {r['vel']:.1f} wrist {r['wrist']:.0f} elbow {r['elbow']:.0f} lim {r['limits']}")
# reach vs pass
rv = np.array([r["reach"] for r in rows]); ok = np.array([all(crit[k](r) for k in allc) for r in rows])
for lo, hi in [(0,0.5),(0.5,0.6),(0.6,0.7),(0.7,0.8),(0.8,0.86)]:
    m = (rv >= lo) & (rv < hi) & ~np.isnan(rv)
    if m.sum(): print(f"reach [{lo},{hi}): {m.sum():4d} clips, pass {ok[m].mean()*100:.0f}%")
json.dump([{k: (v if not isinstance(v, float) or not np.isnan(v) else None) for k, v in r.items()} for r in rows], open(sys.argv[2], "w"))
with open(sys.argv[3], "w") as f:
    f.write("\n".join(r["seq"] for r in fails) + "\n")
print(f"fail list ({len(fails)}) -> {sys.argv[3]}")
