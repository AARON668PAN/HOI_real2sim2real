"""Build holosoma object assets for GRAB's 51 objects, so they can be retargeted.

The retargeter needs three things per object and generates none of them:

    models/<obj>/<obj>.obj                  mesh, for sampling interaction points
    models/<obj>/<obj>.urdf                 viser visualisation
    models/hu_d04/hu_d04_31dof_w_<obj>.xml  the robot-plus-object scene it actually opens

This mirrors `make_object_assets.py` (which does the same for OMOMO) and reuses
`make_hu_d04_models.with_object` for the scene, so there is one implementation of the
scene layout rather than two that can drift.

GRAB ships `.ply`; MuJoCo's mesh loader wants `.obj` here because that is what the
existing `models/<obj>/` convention and the `../../<obj>/<obj>.obj` path in the generated
scene expect. Conversion is a straight trimesh re-export -- no decimation, no
recentering: the object's own frame is the frame GRAB's per-frame transforms are
expressed in, and moving the origin would silently offset every pose.

`table.ply` is skipped. Every GRAB sequence has one, and it matters for understanding the
motion, but the retargeting scene holds the robot and exactly one manipulated object --
the table is neither, and adding it as a second free body would change qpos width and
break the [7 base | 31 joints | 7 object] layout everything downstream assumes.

    python scripts/make_grab_assets.py
"""

import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting")
MODELS = os.path.join(PKG, "models")
TEMPLATES = os.path.join(MODELS, "templates")
GRAB_MESHES = os.path.join(ROOT, "data/raw/grab/GRAB/tools/object_meshes/contact_meshes")
sys.path.insert(0, os.path.join(ROOT, "scripts"))

SKIP = {"table", "body"}   # scene furniture and the human, not manipulable objects


def main():
    import mujoco
    import trimesh
    import make_hu_d04_models as mk

    src_urdf = os.path.join(MODELS, "largebox", "largebox.urdf")
    src_jinja = os.path.join(TEMPLATES, "largebox.urdf.jinja")
    plys = sorted(p for p in os.listdir(GRAB_MESHES) if p.endswith(".ply"))
    made, skipped, broken = [], [], []

    for ply in plys:
        obj = ply[:-4]
        if obj in SKIP:
            skipped.append(obj)
            continue
        d = os.path.join(MODELS, obj)
        os.makedirs(d, exist_ok=True)
        objp = os.path.join(d, f"{obj}.obj")
        if not os.path.exists(objp):
            trimesh.load(os.path.join(GRAB_MESHES, ply), process=False,
                         force="mesh").export(objp)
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
