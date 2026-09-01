"""Held-out loss of a waypoint checkpoint split by source corpus (omomo / bones / grail)
on the merged pack's test split, same evaluate() as HOI.train.
    CUDA_VISIBLE_DEVICES=0 python draft_scripts/eval_by_corpus.py <ckpt.pt> <pack_dir> [grail_carve.json]"""
import os, sys, json, torch
os.environ.setdefault("MUJOCO_GL", "disable")
HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, HOID)
from torch.utils.data import DataLoader
from dataset.loader import HOIDataset
from HOI.configs import RECIPES
from HOI.model.coarsenet import OliCoarseNet
from HOI.model.process import create_gaussian_diffusion
ckpt_p, pack = sys.argv[1], sys.argv[2]
carve = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HOID, "data/manifests/grail_carve.json")
grail = {c["name"] for c in json.load(open(carve))["clips"]}
def corpus(n): return "omomo" if n.startswith("sub") else ("grail" if n in grail else "bones")
ck = torch.load(ckpt_p, map_location="cpu"); recipe = ck.get("recipe_dict") or RECIPES[ck["recipe"]]
device = "cuda" if torch.cuda.is_available() else "cpu"
net = OliCoarseNet(**recipe["model"]).to(device); net.load_state_dict(ck["model"]); net.eval()
diffusion = create_gaussian_diffusion(); cond, weights = recipe["cond"], recipe["weights"]
eval_w = {**weights, "start_pose": cond.get("start_pose", False)}
ds = HOIDataset(pack, "test", window=120, train=False); full_index = list(ds.index)
print(f"ckpt {os.path.basename(os.path.dirname(ckpt_p))}/{os.path.basename(ckpt_p)} step {ck.get('step')} pack {os.path.basename(pack)}  test windows {len(full_index)}")
rows = {}
for c in ["all", "omomo", "bones", "grail"]:
    ds.index = [it for it in full_index if c == "all" or corpus(it[0]) == c]
    if not ds.index: print(f"  {c:6s} no windows"); continue
    dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0)
    held, parts = diffusion.evaluate(net, dl, device, ds=ds, seed=0, waypoint_every=cond.get("waypoint_every", 30), weights=eval_w)
    shown = {k: (v.item() if hasattr(v, "item") else float(v)) for k, v in parts.items() if not k.startswith("_")}
    rows[c] = dict(held=float(held), windows=len(ds.index), **shown)
    print(f"  {c:6s} windows {len(ds.index):5d}  held {held:.4f}  " + "  ".join(f"{k}={v:.3f}" for k, v in shown.items()), flush=True)
json.dump(rows, open(os.path.join(os.path.dirname(ckpt_p), "heldout_by_corpus.json"), "w"), indent=1)
