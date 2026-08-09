"""Materialise the kept set as a symlink tree, leaving the raw outputs untouched."""
import json, os, re, collections
ROOT=os.environ.get("R2SR_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
d=json.load(open(f"{ROOT}/data/keep_v3.json"))
OUT=f"{ROOT}/data/dataset_v1"
os.system(f"rm -rf {OUT}")
def fam(b):
    if b.endswith("_base.npz"): return "base"
    m=re.search(r"_h(\d0)_(s[+\-0-9]+)IK\.npz$",b)
    if m: return f"omomo_h{m.group(1)}_{m.group(2)}"
    m=re.search(r"_(s[+-]\d+)\.npz$",b)
    if m: return f"rot_{m.group(1)}"
    return "other"
cnt=collections.Counter()
for p in d["keep"]:
    b=os.path.basename(p); f=fam(b)
    task=p.split("/")[-2]
    dst=f"{OUT}/{f}/{task}"
    os.makedirs(dst,exist_ok=True)
    os.symlink(os.path.abspath(os.path.join(ROOT,p)), f"{dst}/{b}")
    cnt[f]+=1
print(f"{'子目录':22s}{'条数':>8s}")
print("-"*32)
for k in sorted(cnt): print(f"{k:22s}{cnt[k]:8d}")
print("-"*32)
print(f"{'合计':22s}{sum(cnt.values()):8d}")
