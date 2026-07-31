"""Turn the LimX HU_D04 description package into retargeting-ready model files.

The shipped package cannot be loaded as-is: both the MJCF and the URDF reference
finger meshes under names that are not in `meshes/HU_D04_01/` (`*_distal_link.STL`
vs the shipped `*_dist_link.STL`, `pinky` vs `little`, and `*_thumb_metacarpal_link`
/ `*_tip_link` with no counterpart at all). MuJoCo refuses to open the file at the
first one it hits.

Fingers carry no joints in either file -- they are rigid decoration hanging off the
palm -- and OmniRetarget only ever solves for the body chain, so they are dropped
rather than repaired. That also matches what the G1 side does: `g1_29dof.xml` has
plain hand links, no fingers.

The whole hand sub-assembly is from a different revision of the hand, not just renamed:
substituting the shipped meshes puts the finger roots 3.8-4.6 cm off the palm and rotates
the palm plate 82 deg away from the forearm (the G1's sits at 21 deg). So the hand draws
nothing at all here -- see the notes in strip_mjcf().

Result: models/hu_d04/{hu_d04_31dof.xml,hu_d04_31dof.urdf} under holosoma_retargeting,
with meshes symlinked, 31 actuated joints (29 G1-equivalent + head yaw/pitch).
"""

import os
import re
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Overridable so a new description package can be built into its own directory and
# compared against the live one without disturbing a running batch.
SRC = os.environ.get("R2SR_HU_SRC", os.path.join(ROOT, "models/HU_D04_description"))
DST = os.environ.get("R2SR_HU_DST", os.path.join(
    ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting/models/hu_d04"
))
NAME = os.path.basename(DST)
MESHES = os.path.join(SRC, "meshes/HU_D04_01")

FINGER = re.compile(r"thumb|index|middle|ring|pinky|little", re.I)
# The ankle and waist parallel linkages: closed loops held by `connect` equalities, with
# ball joints on the rods. They are how the joint is actually driven, not extra freedom --
# ankle pitch/roll and waist yaw/roll/pitch already exist as hinges in the serial chain.
# Retargeting solves kinematics only, and holosoma indexes qpos as [free | robot_dof], so
# the loops are removed to land on nq = 7 + 31 like the G1's nq = 7 + 29.
LINKAGE = re.compile(r"achilles|waist_[AB](_rod)?_(link|joint)", re.I)


# The shipped meshes use different words than the model files ask for. Applied only to
# names that do not resolve as written, so `base_link.STL` (the torso, which exists) is
# never rewritten to `palm_link.STL`.
# NOT aliased: `{left,right}_base_link.STL`, the palm the model asks for. Substituting
# the shipped `*_palm_link.STL` was tried and reverted -- it is from the same mismatched
# hand revision as the fingers and lands rotated 82 deg off the forearm, sticking out
# sideways like a fin. Nothing renders there now, which is honest: this package ships no
# hand geometry that matches the model's frames.
MESH_ALIAS = (("proximal", "prox"), ("distal", "dist"), ("pinky", "little"))


def resolve_mesh(fname, have):
    """Return the shipped file for `fname`, or None if nothing matches.

    22 of the 24 finger meshes the model references are present under another name;
    `*_thumb_metacarpal_link` and the URDF's `*_tip_link` have no counterpart at all.
    """
    base = os.path.basename(fname)
    if base in have:
        return base
    alt = base
    for a, b in MESH_ALIAS:
        alt = alt.replace(a, b)
    return alt if alt in have else None


def prettify(root):
    """Give the scene the G1's look: it is a nicer render, and nothing here affects solving.

    The stock HU_D04 scene is deliberately plain -- flat white floor with zero
    reflectance, a white skybox that hides the haze colour, and a single light with no
    shadows. The G1 scene instead uses a checkered plane at reflectance 0.5, haze for the
    background, and two shadow-casting lights. Shadow size and multisampling go beyond
    what the G1 sets, since offscreen renders are where aliasing shows up most.
    """
    for asset in root.findall("asset"):
        for tex in list(asset.findall("texture")):
            if tex.get("type") == "skybox":
                asset.remove(tex)  # a pure-white skybox overrides the haze background
            elif tex.get("name") == "plane":
                tex.attrib.pop("mark", None)
                tex.attrib.pop("markrgb", None)
                tex.set("builtin", "checker")
                tex.set("rgb1", ".2 .3 .4")
                tex.set("rgb2", ".1 .15 .2")
        for mat in asset.findall("material"):
            if mat.get("name") == "plane":
                mat.set("reflectance", "0.5")
                mat.set("shininess", "0.01")
                mat.set("specular", "0.1")
                mat.set("texrepeat", "1 1")
                mat.set("texuniform", "true")

    vis = root.find("visual")
    if vis is None:
        vis = ET.SubElement(root, "visual")
    for tag, attrs in (
        ("headlight", {"diffuse": "0.6 0.6 0.6", "ambient": "0.1 0.1 0.1", "specular": "0.9 0.9 0.9"}),
        ("rgba", {"haze": "0.15 0.25 0.35 1"}),
        ("global", {"azimuth": "-140", "elevation": "-20"}),
        ("quality", {"shadowsize": "4096", "offsamples": "8"}),
    ):
        el = vis.find(tag)
        if el is None:
            el = ET.SubElement(vis, tag)
        el.attrib.update(attrs)

    # Hide collision primitives. This robot carries 27 capsules/cylinders at
    # rgba="0.5 0.6 0.7 0.5" in group 0 alongside the visual meshes in group 1, plus red
    # marker spheres on the contact frames -- MuJoCo draws groups 0-2 by default, so they
    # all show up as translucent blue shapes poking out of the robot. Group 3 is the
    # convention for collision-only geometry and is off by default in both the renderer
    # and the viewer. `group` is purely visual; contype/conaffinity still drive contacts.
    # Only real geoms under worldbody -- `root.iter("geom")` would also catch the <geom>
    # templates inside <default>, and since the visual meshes carry no explicit group they
    # inherit from those. Setting the template to 3 hides the entire robot.
    hidden = 0
    for geom in root.find("worldbody").iter("geom"):
        if geom.get("mesh") or geom.get("type") == "plane":
            continue  # visual meshes and the ground stay visible
        geom.set("group", "3")
        hidden += 1

    wb = root.find("worldbody")
    for light in wb.findall("light"):
        light.set("castshadow", "true")
    ET.SubElement(wb, "light", {
        "name": "sun", "pos": "0 0 5", "dir": "0 0 -1", "directional": "true",
        "diffuse": "1 1 1", "ambient": "0.2 0.2 0.2", "specular": "0.2 0.2 0.2",
        "castshadow": "true",
    })
    print(f"      hid {hidden} collision/marker geoms (group 3)")


def strip_mjcf():
    tree = ET.parse(os.path.join(SRC, "xml/HU_D04_01.xml"))
    root = tree.getroot()

    # meshdir is relative to the model file; point it at the symlink we create.
    for c in root.iter("compiler"):
        c.set("meshdir", "meshes/")

    # Drop the finger and parallel-linkage branches.
    #
    # Restoring the fingers was tried and reverted: remapping the names does make the
    # model load, but the shipped meshes belong to a different revision of the hand. At
    # the zero pose the four proximal segments float 3.8-4.6 cm off the palm and adjacent
    # segments leave 1.9-2.4 cm gaps, so the hand renders as a cloud of loose parts.
    # The meshes themselves are fine (vertex centroids sit 0.1-0.6 cm from their link
    # origins); it is the link frames and the geometry that disagree. Ask the asset
    # provider which hand revision the XML is meant to pair with.
    dropped = linkage = 0
    for parent in root.iter():
        for body in list(parent.findall("body")):
            name = body.get("name", "")
            if FINGER.search(name):
                parent.remove(body)
                dropped += 1
            elif LINKAGE.search(name):
                parent.remove(body)
                linkage += 1

    # The equalities that closed those loops now reference bodies that are gone.
    for eq in root.findall("equality"):
        for con in list(eq):
            if LINKAGE.search(con.get("body1", "") + con.get("body2", "")):
                eq.remove(con)
        if len(eq) == 0:
            root.remove(eq)

    # The ankles and waist are actuated *through* those linkages -- the actuators drive
    # `left_A_achilles_joint` and friends, not ankle pitch/roll -- and there are position
    # sensors on the same joints. Every reference to a name we just deleted has to go with
    # it, or the compiler stops at the first dangling one. That makes this file
    # kinematics-only: fine for retargeting and playback, NOT usable for torque control.
    stale = 0
    for section in ("actuator", "sensor", "tendon", "contact"):
        for parent in root.findall(section):
            for el in list(parent):
                refs = " ".join(v for k, v in el.attrib.items() if k != "name")
                if LINKAGE.search(refs) or FINGER.search(refs):
                    parent.remove(el)
                    stale += 1
            if len(parent) == 0:
                root.remove(parent)
    print(f"      removed {stale} actuator/sensor entries referencing dropped joints")

    # holosoma separates base from actuated joints by *name*:
    #     actuated = [(i, n) for i, n in enumerate(joint_names) if n]   # drop unnamed
    # which silently assumes the floating base is an anonymous <freejoint/>, the way the
    # G1 and T1 models write it. HU_D04 names its base `floating_base_joint`, so it
    # survives that filter, shifts every joint limit down one slot, and hands
    # left_hip_pitch the base's `range="0 0"` -- pinning the hip to zero and making the
    # very first QP infeasible. Match the convention the loader expects.
    for parent in root.iter():
        for j in list(parent.findall("joint")):
            if j.get("type") == "free":
                parent.remove(j)
                free = ET.Element("freejoint")
                parent.insert(list(parent).index(parent.find("inertial")) if parent.find("inertial") is not None else 0, free)

    # Foot sticking is gated on the link name twice over: the solver picks its left/right
    # keys with `key.lower().startswith("l"/"r")` and then applies a constraint only when
    # `"left" in key` / `"right" in key`. HU_D04's frames are `contact_foot_heel_L`, which
    # satisfies neither, so every foot-sticking constraint is silently skipped and the
    # feet slide. Rename side-first so both tests pass.
    for body in root.iter("body"):
        n = body.get("name", "")
        if n.startswith("contact_foot_") and n[-2:] in ("_L", "_R"):
            side = "left" if n.endswith("_L") else "right"
            body.set("name", f"{side}_foot_contact_{n[len('contact_foot_'):-2]}")

    # The collision prefilter keeps only pairs where one geom is the object or is named
    # "ground" -- a substring test, `"ground" in geom_name`. HU_D04 calls its plane
    # "floor", with two consequences: robot-vs-ground pairs are never generated (the
    # robot may sink through the floor), and the object-vs-ground exclusion just above it
    # never fires, so the box resting 3 mm into the plane becomes a constraint with an
    # all-zero Jacobian -- `0 >= 0.002`, infeasible on frame 0. Rename to match.
    for geom in root.iter("geom"):
        if geom.get("name") == "floor":
            geom.set("name", "ground")

    # Point every mesh asset at a file that actually ships, and drop the handful that
    # have no counterpart -- along with any geom still referencing them, or the compiler
    # stops on a dangling mesh name.
    have = set(os.listdir(MESHES))
    remapped, unresolved = 0, set()
    for asset in root.iter("asset"):
        for mesh in list(asset.findall("mesh")):
            src = mesh.get("file", "")
            dst = resolve_mesh(src, have)
            if dst is None:
                unresolved.add(mesh.get("name"))
                asset.remove(mesh)
            elif dst != os.path.basename(src):
                mesh.set("file", dst)
                remapped += 1
    for parent in root.iter():
        for geom in list(parent.findall("geom")):
            if geom.get("mesh") in unresolved:
                parent.remove(geom)
    print(f"      remapped {remapped} mesh files, dropped {len(unresolved)} with no "
          f"shipped counterpart: {sorted(unresolved)}")

    prettify(root)

    out = os.path.join(DST, f"{NAME}_31dof.xml")
    tree.write(out, encoding="utf-8", xml_declaration=True)
    print(f"MJCF  dropped {dropped} finger + {linkage} linkage bodies -> {out}")


def strip_urdf():
    tree = ET.parse(os.path.join(SRC, "urdf/HU_D04_01.urdf"))
    root = tree.getroot()

    # package:// does not resolve outside a ROS workspace; make paths relative to the
    # file, resolving each against what actually ships. Elements whose mesh has no
    # counterpart (thumb metacarpals, fingertips) lose their geometry rather than their
    # link -- the link still carries the kinematics, it just draws nothing.
    finger_links = {l.get("name") for l in root.findall("link") if FINGER.search(l.get("name", ""))}
    for link in list(root.findall("link")):
        if link.get("name") in finger_links:
            root.remove(link)
    for joint in list(root.findall("joint")):
        child, parent = joint.find("child"), joint.find("parent")
        touches = {child.get("link") if child is not None else None,
                   parent.get("link") if parent is not None else None}
        if FINGER.search(joint.get("name", "")) or touches & finger_links:
            root.remove(joint)

    have = set(os.listdir(MESHES))
    remapped = dropped_geom = 0
    for holder in list(root.iter("link")):
        for tag in ("visual", "collision"):
            for el in list(holder.findall(tag)):
                mesh = el.find("geometry/mesh")
                if mesh is None:
                    continue
                dst = resolve_mesh(mesh.get("filename", ""), have)
                if dst is None:
                    holder.remove(el)
                    dropped_geom += 1
                else:
                    if dst != os.path.basename(mesh.get("filename", "")):
                        remapped += 1
                    mesh.set("filename", "meshes/" + dst)

    out = os.path.join(DST, f"{NAME}_31dof.urdf")
    tree.write(out, encoding="utf-8", xml_declaration=True)
    dof = sum(1 for j in root.findall("joint") if j.get("type") in ("revolute", "continuous", "prismatic"))
    print(f"URDF  remapped {remapped} meshes, dropped {dropped_geom} geometry-less, "
          f"{dof} actuated joints -> {out}")


def with_object(obj):
    """The robot-plus-object scene the object_interaction task loads, one per object.

    `interaction_mesh_retargeter` derives the path by string surgery on the URDF name
    (`.urdf` -> `_w_largebox.xml`) and just opens it -- nothing generates it, the G1's
    copy is checked into the repo by hand. This builds the same thing: the robot model
    with the box appended to worldbody on a freejoint, so qpos becomes
    [7 base | 31 joints | 7 box] = 45, mirroring the G1's [7 | 29 | 7] = 43.
    """
    tree = ET.parse(os.path.join(DST, f"{NAME}_31dof.xml"))
    root = tree.getroot()

    # Mesh paths resolve against `meshdir` (models/hu_d04/meshes/), not the model file,
    # so reaching the shared object mesh needs two levels up -- as the G1 scene does.
    asset = root.findall("asset")[-1]
    ET.SubElement(asset, "mesh", {
        "name": f"{obj}_mesh", "file": f"../../{obj}/{obj}.obj", "scale": "1 1 1",
    })

    wb = root.find("worldbody")
    body = ET.SubElement(wb, "body", {"name": f"{obj}_link"})
    ET.SubElement(body, "freejoint")
    ET.SubElement(body, "inertial", {"pos": "0 0 0", "mass": "0.1", "diaginertia": "0.002 0.002 0.002"})
    ET.SubElement(body, "geom", {
        "name": obj, "type": "mesh", "mesh": f"{obj}_mesh",
        "contype": "1", "conaffinity": "1", "pos": "0 0 0", "quat": "1 0 0 0",
        "rgba": "0.7 0.8 0.9 0.7", "friction": "0.9 0.5 0.5",
        "solref": "0.02 1", "solimp": "0.9 0.95 0.001",
    })

    out = os.path.join(DST, f"{NAME}_31dof_w_{obj}.xml")
    tree.write(out, encoding="utf-8", xml_declaration=True)
    return out


def main():
    os.makedirs(DST, exist_ok=True)
    link = os.path.join(DST, "meshes")
    if not os.path.exists(link):
        os.symlink(MESHES, link)
    strip_mjcf()
    strip_urdf()
    # One scene per object that has assets; object_interaction derives the path by string
    # surgery on the URDF name, so every object it may be asked for needs a file here.
    models = os.path.dirname(DST)
    objs = sorted(d for d in os.listdir(models)
                  if os.path.exists(os.path.join(models, d, f"{d}.obj")))
    for obj in objs:
        with_object(obj)
    print(f"SCENE {len(objs)} robot+object scenes: {' '.join(objs)}")


if __name__ == "__main__":
    main()
