"""Per-object MuJoCo/URDF scenes the solver string-derives from the robot URDF.

`InteractionMeshRetargeter` opens `hu_d04_31dof_w_{obj}.xml` next to the robot
URDF. Only largebox is checked in; everything else is generated here from the
capture mesh (ParaHome scan / GRAB contact mesh), not from whatever happens to
live under holosoma/models -- holosoma cup/knife/bowl are a different shape.
"""
from __future__ import annotations

import os

_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HOID = os.path.dirname(_PKG)
MODELS = os.path.join(_PKG, "models")
PARAHOME_SCAN = os.path.join(_HOID, "data/raw/parahome/scan")
GRAB_MESH = os.path.join(_HOID, "data/raw/grab/GRAB/tools/object_meshes/contact_meshes")
WIN_MESH = os.path.join(_HOID, "data/processed/windows/_meshes")
HOLO = os.path.join(
    os.path.dirname(_HOID),
    "holosoma/src/holosoma_retargeting/holosoma_retargeting/models",
)
MAX_FACES = 4000
# Furniture bigger than this (metres) is the unscaled OMOMO scan, not metric.
_METRIC_MAX_EXTENT = 2.0
# AABB-center the scan, then scale so rest-pose origin height (object z p5 in
# the .pt) puts the mesh bottom on the floor. Same recipe as the checked-in
# largebox: captured * 0.357 ~= 0.48 m. InterMimic translations are COM-frame;
# the raw scan origin is tens of metres off, which is the "20 m flying" bug.
OMOMO_REST_SCALE = {
    "clothesstand": 0.1856,
    "floorlamp": 0.3996,
    "largebox": 0.3569,
    "largetable": 0.0395,
    "monitor": 0.1668,
    "plasticbox": 0.0236,
    "smallbox": 0.3646,
    "smalltable": 0.0238,
    "suitcase": 0.4327,
    "trashcan": 0.2155,
    "tripod": 0.1772,
    "whitechair": 0.4677,
    "woodchair": 0.0244,
}


def asset_name(corpus, obj):
    """MuJoCo/URDF folder name. ParaHome is prefixed: grab and parahome both
    have a bowl/cup/knife, and they are not the same mesh."""
    if corpus == "parahome":
        return f"ph_{obj}"
    return obj


def clip_id(corpus, entry):
    a, b = entry.get("window") or (None, None)
    if corpus == "grab":
        sbj, name = entry["seq"].split("/")
        return f"{sbj}__{name}__{a:05d}_{b:05d}"
    if corpus == "parahome":
        return f"{entry['seq']}__{entry['obj']}__{a:05d}_{b:05d}"
    return entry["seq"]


def source_mesh(corpus, obj):
    """Capture mesh that matches the object pose, in preference order."""
    if corpus == "parahome":
        cands = (
            os.path.join(WIN_MESH, f"parahome_{obj}.obj"),
            os.path.join(PARAHOME_SCAN, obj, "simplified", "base.obj"),
        )
    elif corpus == "grab":
        cands = (
            os.path.join(WIN_MESH, f"grab_{obj}.obj"),
            os.path.join(GRAB_MESH, f"{obj}.ply"),
            os.path.join(GRAB_MESH, f"{obj}.obj"),
            os.path.join(HOLO, obj, f"{obj}.obj"),
        )
    else:
        # OMOMO: capture meshes live next to the .pt files, not under holosoma.
        cands = (
            os.path.join(_HOID, "data/raw/omomo/captured_objects",
                         f"{obj}_cleaned_simplified.obj"),
            os.path.join(MODELS, obj, f"{obj}.obj"),
            os.path.join(HOLO, obj, f"{obj}.obj"),
        )
    for p in cands:
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"{corpus}/{obj}: no source mesh in {cands}")


def _decimate(m):
    """Drop face count for MJCF. Never convex-hull: a lamp/chair hull is a blob."""
    faces = getattr(m, "faces", None)
    if faces is None or len(faces) <= MAX_FACES:
        return m
    try:
        return m.simplify_quadric_decimation(face_count=MAX_FACES)
    except Exception:
        return m


def _failed_hull(src, dst):
    """True when dest is a convex blob of a non-convex capture mesh."""
    if not os.path.isfile(dst) or not os.path.isfile(src):
        return False
    import trimesh
    d = trimesh.load(dst, force="mesh", process=False)
    if not bool(getattr(d, "is_convex", False)):
        return False
    s = trimesh.load(src, force="mesh", process=False)
    return (not bool(getattr(s, "is_convex", False))) and len(s.faces) > MAX_FACES


def _extent_max(path):
    if not os.path.isfile(path):
        return None
    import trimesh
    return float(trimesh.load(path, force="mesh", process=False).extents.max())


def _write_mesh(src, dst):
    if os.path.isfile(dst):
        return dst
    import trimesh
    m = _decimate(trimesh.load(src, force="mesh", process=False))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    m.export(dst)
    return dst


def _write_omomo_mesh(src, dst, obj):
    """Write a COM-centered, metre-scale copy of an OMOMO capture mesh.

    Always regenerates from `src` (the capture scan). largebox is not routed
    here -- the checked-in metric mesh is kept.
    """
    import trimesh
    s = OMOMO_REST_SCALE.get(obj)
    have = _extent_max(dst)
    if have is not None and have <= _METRIC_MAX_EXTENT and not _failed_hull(src, dst):
        return dst
    if s is None:
        have = _extent_max(dst) or _extent_max(src)
        if have is not None and have <= _METRIC_MAX_EXTENT:
            if not os.path.isfile(dst):
                return _write_mesh(src, dst)
            return dst
        raise ValueError(
            f"omomo/{obj}: capture mesh is not metres and has no rest-scale "
            f"in OMOMO_REST_SCALE (extent {have})")
    if os.path.abspath(src) == os.path.abspath(dst):
        raise ValueError(f"omomo/{obj}: source is the dest mesh; need captured_objects")
    m = trimesh.load(src, force="mesh", process=False)
    c = 0.5 * (m.bounds[0] + m.bounds[1])
    m.apply_translation(-c)
    m.apply_scale(s)
    m = _decimate(m)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    m.export(dst)
    return dst


def _write_urdf(obj, dst):
    if os.path.isfile(dst):
        return dst
    src = os.path.join(MODELS, "largebox", "largebox.urdf")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w") as f:
        f.write(open(src).read().replace("largebox", obj))
    return dst


def _write_scene_xml(obj):
    dst = os.path.join(MODELS, "hu_d04", f"hu_d04_31dof_w_{obj}.xml")
    if os.path.isfile(dst):
        return dst
    src = os.path.join(MODELS, "hu_d04", "hu_d04_31dof_w_largebox.xml")
    with open(dst, "w") as f:
        f.write(open(src).read().replace("largebox", obj))
    return dst


def ensure_object(corpus, obj):
    """Mesh + URDF + robot+object MJCF under retargeting/models/. Idempotent."""
    name = asset_name(corpus, obj)
    if name == "largebox" and os.path.isfile(os.path.join(MODELS, "largebox", "largebox.obj")):
        xml = os.path.join(MODELS, "hu_d04", "hu_d04_31dof_w_largebox.xml")
        if os.path.isfile(xml):
            return os.path.join(MODELS, "largebox", "largebox.urdf")
    dest = os.path.join(MODELS, name)
    src = source_mesh(corpus, obj)
    dst_mesh = os.path.join(dest, f"{name}.obj")
    if corpus == "omomo":
        _write_omomo_mesh(src, dst_mesh, obj)
    else:
        _write_mesh(src, dst_mesh)
    urdf = _write_urdf(name, os.path.join(dest, f"{name}.urdf"))
    _write_scene_xml(name)
    return urdf
