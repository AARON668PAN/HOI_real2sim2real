"""Build holosoma object assets for every OMOMO object, not just largebox.

holosoma ships `models/largebox/` and `models/templates/largebox.urdf.jinja`, so
`--task-config.object-name` only works for largebox out of the box. The OMOMO source
dataset carries meshes for all of them under `captured_objects/`, and the retargeter
only ever needs three things per object:

    models/<obj>/<obj>.obj        the mesh, for sampling interaction points
    models/<obj>/<obj>.urdf       viser visualisation
    models/templates/<obj>.urdf.jinja   the augmentation pass renders scaled copies

Everything is cloned from the largebox files with the name swapped -- the inertia,
friction and contact numbers there are placeholders (mass 0.1 kg for every object),
and retargeting is kinematic, so they do not need to be per-object accurate.
"""

import os
import re
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting")
MODELS = os.path.join(PKG, "models")
TEMPLATES = os.path.join(MODELS, "templates")
# NOT captured_objects/. Those meshes share the topology but not the scale: largebox
# measures 1.349 m there against the 0.471 m of holosoma's own copy, and the rest are
# worse -- plasticbox came out 22 m across, woodchair 25 m. Retargeting against them
# still "succeeds", it just solves for the wrong object: the interaction-mesh cost ran
# 15-300x the largebox baseline (0.68) for every object built this way. The `objects/`
# tree in eden_omomo is metric and matches holosoma's largebox exactly.
MESH_REPO = "Kashu7100/eden_omomo"
SRC_MESHES = os.path.join(ROOT, "data/omomo_objects")

# Sanity bound: every OMOMO object is furniture or a container a person carries.
MAX_EXTENT_M = 2.5


def objects_with_motion():
    """Object names that actually have sequences, from the .pt filenames."""
    data = os.path.join(ROOT, "data/omomo_source")
    names = set()
    for dirpath, _, files in os.walk(data):   # still under processed/ mid-download
        for f in files:
            m = re.match(r"sub\d+_([a-z]+)_\d+\.pt$", f)
            if m:
                names.add(m.group(1))
    return sorted(names)


def fetch_mesh(obj):
    """Metric mesh for `obj`, downloaded on demand. Returns a path or None."""
    import os as _os

    _os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import hf_hub_download

    local = os.path.join(SRC_MESHES, f"objects/{obj}/{obj}.obj")
    if os.path.exists(local):
        return local
    try:
        return hf_hub_download(MESH_REPO, f"objects/{obj}/{obj}.obj",
                               repo_type="dataset", local_dir=SRC_MESHES)
    except Exception as e:  # noqa: BLE001
        print(f"      download failed: {type(e).__name__}: {str(e)[:80]}")
        return None


def extent(path):
    import numpy as np
    import trimesh

    v = np.asarray(trimesh.load(path, process=False, force="mesh").vertices)
    return v.max(0) - v.min(0)


def build(obj, ref="largebox"):
    dest = os.path.join(MODELS, obj)
    mesh_src = fetch_mesh(obj)
    if mesh_src is None:
        return "no metric mesh available"
    ext = extent(mesh_src)
    if ext.max() > MAX_EXTENT_M:
        return f"rejected: {ext.round(2).tolist()} m exceeds {MAX_EXTENT_M} m -- wrong scale?"
    os.makedirs(dest, exist_ok=True)

    shutil.copy(mesh_src, os.path.join(dest, f"{obj}.obj"))
    for ext in ("urdf", "xml"):
        src = os.path.join(MODELS, ref, f"{ref}.{ext}")
        if os.path.exists(src):
            with open(src) as f:
                text = f.read().replace(ref, obj)
            with open(os.path.join(dest, f"{obj}.{ext}"), "w") as f:
                f.write(text)

    src = os.path.join(TEMPLATES, f"{ref}.urdf.jinja")
    with open(src) as f:
        text = f.read().replace(ref, obj)
    with open(os.path.join(TEMPLATES, f"{obj}.urdf.jinja"), "w") as f:
        f.write(text)
    return "ok"


def main():
    objs = objects_with_motion()
    print(f"{len(objs)} objects have motion data: {' '.join(objs)}\n")
    for obj in objs:
        if obj == "largebox":
            print(f"  {obj:14s} ships with holosoma, left alone")
            continue
        r = build(obj)
        if r == "ok":
            r = f"ok   {extent(os.path.join(MODELS, obj, obj + '.obj')).round(3).tolist()} m"
        print(f"  {obj:14s} {r}")


if __name__ == "__main__":
    main()
