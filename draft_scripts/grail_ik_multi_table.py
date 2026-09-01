"""Summarise grail_ik_run_one.sh logs into one table. usage: python draft_scripts/grail_ik_multi_table.py [log_dir]"""
import re, glob, os
import sys; LOGDIR = sys.argv[1] if len(sys.argv) > 1 else "data/processed/v1/grail_ik_v9_multi/logs"
rows = []
for f in sorted(glob.glob(f"{LOGDIR}/pickup_table__*.log")):
    seq = os.path.basename(f)[:-4]; t = open(f).read()
    g = lambda pat, d="?": (re.search(pat, t).group(1) if re.search(pat, t) else d)
    rows.append(dict(seq=seq.replace("pickup_table__", ""), proxy=g(r"proxy (grailbox_\S+)"), face=g(r"face \((\d, -?1\.0)\)"),
        h_orig=g(r"orig ([\d.]+) cm -> new"), h_new=g(r"-> new ([\d.]+) cm"), clamped=g(r"clamped (\d+)"), reach=g(r"reach_med ([\d.]+)"),
        pt_med=g(r"in-window palm->target: median ([\d.]+)"), pt_max=g(r"max ([\d.]+)\npalm normal"), normal=g(r"palm normal vs locked face: median (\d+) deg"),
        slab=g(r"palm/finger slabs max ([\d.]+) cm"), hull=g(r"hull \(thumb incl.\) max ([\d.]+) cm"), vel=g(r"in-window max ([\d.]+) \|"),
        acc=g(r"arm \|acc\| in-window median \d+ p90 (\d+)"), sqp_acc=g(r"\(SQP p90 (\d+)\)"), limits=g(r"frames at joint limit per arm joint: (\[[^\]]*\])"),
        elbow=g(r"elbow swivel.*?median (\d+)°"), wrist=g(r"wrist bend.*?max (\d+)°"), done="DONE" in t))
hdr = ["seq", "proxy", "face", "h_orig", "h_new", "clamped", "reach", "pt_med", "pt_max", "normal", "slab", "hull", "vel", "acc", "sqp_acc", "elbow", "wrist", "limits", "done"]
print(" | ".join(hdr)); [print(" | ".join(str(r[k]) for k in hdr)) for r in rows]
