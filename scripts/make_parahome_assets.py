"""Build holosoma object assets for ParaHome's 22 objects, so they can be retargeted.

The retargeter needs three things per object and generates none of them:

    models/<obj>/<obj>.obj                  mesh, for sampling interaction points
    models/<obj>/<obj>.urdf                 viser visualisation
    models/hu_d04/hu_d04_31dof_w_<obj>.xml  the robot-plus-object scene it actually opens

This mirrors `make_object_assets.py` (which does the same for OMOMO) and reuses
`make_hu_d04_models.with_object` for the scene, so there is one implementation of the
scene layout rather than two that can drift.

ParaHome already ships `.obj` (`scan/<obj>/simplified/base.obj`), so unlike the GRAB
version there is no format conversion -- the file is copied under the name the scene
generator expects. No decimation and no recentering: the mesh's own frame is the frame
`object_transformations.pkl` expresses every per-frame 4x4 in, so moving the origin would
silently offset every pose in the corpus.

Large fixtures are skipped. The retargeting scene holds the robot and exactly one
manipulated free body; a refrigerator or a dining table is scenery, and adding it as a
second free body would change qpos width and break the [7 base | 31 joints | 7 object]
layout everything downstream assumes. They are also already excluded from the task
manifests by the pole and irregular-shape filters, so nothing references them.

    python scripts/make_parahome_assets.py
"""

import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting")
MODELS = os.path.join(PKG, "models")
TEMPLATES = os.path.join(MODELS, "templates")
SCAN = os.path.join(ROOT, "data/raw/parahome/scan")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

# Fixtures: bolted down, walked up to, opened -- never carried. Several are also
# articulated (drawer, refrigerator, microwave), which stage 1 excludes outright.
SKIP = {"diningtable", "desk", "chair", "bookshelf", "refrigerator", "gasstove",
        "washingmachine", "microwave", "sink", "drawer", "trashbin"}


def main():
    import mujoco
    import trimesh
    import make_hu_d04_models as mk

    src_urdf = os.path.join(MODELS, "largebox", "largebox.urdf")
    src_jinja = os.path.join(TEMPLATES, "largebox.urdf.jinja")
    names = sorted(n for n in os.listdir(SCAN)
                   if os.path.exists(os.path.join(SCAN, n, "simplified", "base.obj")))
    made, skipped, broken = [], [], []

    for obj in names:
        if obj in SKIP:
            skipped.append(obj)
            continue
        d = os.path.join(MODELS, obj)
        os.makedirs(d, exist_ok=True)
        objp = os.path.join(d, f"{obj}.obj")
        if not os.path.exists(objp):
            shutil.copy(os.path.join(SCAN, obj, "simplified", "base.obj"), objp)
        for src, dst in ((src_urdf, os.path.join(d, f"{obj}.urdf")),
                         (src_jinja, os.path.join(TEMPLATES, f"{obj}.urdf.jinja"))):
            if os.path.exists(src) and not os.path.exists(dst):
                shutil.copy(src, dst)
                # The cloned files still say "largebox" inside; swap the name so viser and
                # the augmentation renderer pick up the right mesh.
                with open(dst) as f:
                    t = f.read()
                with open(dst, "w") as f:
                    f.write(t.replace("largebox", obj))
        scene = mk.with_object(obj)
        # Load it back. A truncated write produces a file that exists, has plausible size
        # and passes every check short of parsing -- one of these 55 came out cut off
        # mid-element and only surfaced as an "XML parse error 6" hours later, inside a
        # retargeting worker, attributed to the wrong thing. Verifying here costs
        # milliseconds and moves the failure to where it can be understood.
        try:
            mujoco.MjModel.from_xml_path(scene)
        except Exception as e:
            broken.append((obj, str(e).splitlines()[0][:70]))
            continue
        made.append(obj)

    print(f"{len(made)} objects -> models/<obj>/ + hu_d04_31dof_w_<obj>.xml")
    print(f"  skipped: {', '.join(skipped)}")
    if broken:
        print(f"  BROKEN ({len(broken)}): " + "; ".join(f"{o}: {e}" for o, e in broken))
    print(f"  e.g. {', '.join(made[:8])} ...")


if __name__ == "__main__":
    main()
