"""Materialise select_* windows as on-disk clips (human + object, not robot).

    data/processed/windows/parahome/<seq>__<obj>__<a>_<b>.npz
    data/processed/windows/grab/<sbj>__<name>.npz   (symlink to raw)
    data/processed/windows/preview/*.mp4            (one clip per object, plus a few GRAB)

This is the select-cut, not retarget output. Robot qpos stays in processed/v1/.

    python -m retargeting.scripts.export_windows
    python -m retargeting.scripts.export_windows --preview-only
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
from collections import Counter, defaultdict

import numpy as np
from scipy.spatial.transform import Rotation as R

_HOID = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MANIFEST_DIR = os.path.join(_HOID, "data/manifests")
OUT = os.path.join(_HOID, "data/processed/windows")
PARAHOME_RAW = os.path.join(_HOID, "data/raw/parahome")
GRAB_RAW = os.path.join(_HOID, "data/raw/grab/GRAB/grab")
GRAB_MESH = os.path.join(_HOID, "data/raw/grab/GRAB/tools/object_meshes/contact_meshes")
ROBOT_HEIGHT = 1.613

SMPLX_BONES = (
    (0, 1), (0, 2), (0, 3),
    (1, 4), (2, 5), (3, 6),
    (4, 7), (5, 8), (6, 9),
    (7, 10), (8, 11), (9, 12), (9, 13), (9, 14),
    (12, 15), (13, 16), (14, 17),
    (16, 18), (17, 19),
    (18, 20), (19, 21),
)
# ParaHome joint_positions.pkl is Xsens MVN; body is the first 23 rows.
XSENS23_BONES = (
    (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6),
    (4, 7), (7, 8), (8, 9), (9, 10),
    (4, 11), (11, 12), (12, 13), (13, 14),
    (0, 15), (15, 16), (16, 17), (17, 18),
    (0, 19), (19, 20), (20, 21), (21, 22),
)

SCENE = """
<mujoco model="window_preview">
  <compiler meshdir="{meshdir}" angle="radian"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.1 0.1 0.1" specular="0.9 0.9 0.9"/>
    <rgba haze="0.15 0.25 0.35 1"/>
  </visual>
  <asset>
    <texture name="tex" type="2d" builtin="checker" width="256" height="256"
             rgb1=".2 .3 .4" rgb2=".1 .15 .2"/>
    <material name="grid" texture="tex" texrepeat="1 1" texuniform="true"/>
    <mesh name="object" file="{meshfile}"/>
  </asset>
  <worldbody>
    <geom name="ground" type="plane" size="10 10 0.1" material="grid"/>
    <light pos="0 0 4" dir="0 0 -1" directional="true"/>
    <body name="object"><freejoint/><geom type="mesh" mesh="object" rgba="0.75 0.8 0.88 0.85"/></body>
  </worldbody>
</mujoco>
"""


def _parahome_id(e):
    a, b = e["window"]
    return f"{e['seq']}__{e['obj']}__{a:05d}_{b:05d}"


def _grab_id(e):
    sbj, name = e["seq"].split("/")
    a, b = e.get("window", [0, 0])
    return f"{sbj}__{name}__{a:05d}_{b:05d}"


def _mats_to_pose7(mats):
    mats = np.asarray(mats, dtype=np.float64)
    quat = R.from_matrix(mats[:, :3, :3]).as_quat(scalar_first=True)
    return np.concatenate([quat, mats[:, :3, 3]], axis=1)


def export_parahome(entries):
    dest = os.path.join(OUT, "parahome")
    os.makedirs(dest, exist_ok=True)
    by_seq = defaultdict(list)
    for e in entries:
        by_seq[e["seq"]].append(e)
    n = 0
    keep = set()
    for seq, segs in sorted(by_seq.items()):
        pose = pickle.load(open(os.path.join(PARAHOME_RAW, "smplx_seq", seq, "smplx_pose.pkl"), "rb"))
        jp = pickle.load(open(os.path.join(PARAHOME_RAW, "seq", seq, "joint_positions.pkl"), "rb"))
        ot = pickle.load(open(os.path.join(PARAHOME_RAW, "seq", seq, "object_transformations.pkl"), "rb"))
        tmax = min(jp.shape[0] - 1, pose["body_pose"].shape[0] - 1, max(ot))
        for e in segs:
            a, b = e["window"]
            b = min(b, tmax)
            T = list(range(a, b + 1))
            key = f"{e['obj']}_base"
            mats = np.stack([np.asarray(ot[t][key], dtype=np.float64) for t in T])
            sl = slice(a, b + 1)
            np.savez_compressed(
                os.path.join(dest, _parahome_id(e) + ".npz"),
                human_xsens=np.asarray(jp[sl], dtype=np.float32),
                obj_pose=_mats_to_pose7(mats).astype(np.float64),
                body_pose=np.asarray(pose["body_pose"][sl], dtype=np.float32),
                global_orient=np.asarray(pose["global_orient"][sl], dtype=np.float32),
                transl=np.asarray(pose["transl"][sl], dtype=np.float32),
                hand_pose=np.asarray(pose["hand_pose"][sl], dtype=np.float32),
                seq=e["seq"], object=e["obj"], text=e["text"],
                window=np.array([a, b], dtype=np.int32), fps=np.float32(30.0),
            )
            keep.add(_parahome_id(e) + ".npz")
            n += 1
        print(f"  {seq:6s} {len(segs):3d} windows", flush=True)
    for name in os.listdir(dest):
        if name.endswith(".npz") and name not in keep:
            os.remove(os.path.join(dest, name))
    return n


def export_grab(entries):
    dest = os.path.join(OUT, "grab")
    os.makedirs(dest, exist_ok=True)
    n = 0
    keep = set()
    by_seq = defaultdict(list)
    for e in entries:
        by_seq[e["seq"]].append(e)
    for seq, segs in sorted(by_seq.items()):
        sbj, name = seq.split("/")
        raw = np.load(os.path.join(GRAB_RAW, sbj, f"{name}.npz"), allow_pickle=True)
        o = raw["object"].item()["params"]
        idx = list(range(0, int(raw["n_frames"]), 4))
        quat = R.from_rotvec(np.asarray(o["global_orient"])[idx]).as_quat(scalar_first=True)
        trans = np.asarray(o["transl"])[idx]
        for e in segs:
            a, b = e["window"]
            sl = slice(a, b + 1)
            pose = np.concatenate([quat[sl], trans[sl]], axis=1)
            fn = _grab_id(e) + ".npz"
            np.savez_compressed(
                os.path.join(dest, fn),
                obj_pose=pose.astype(np.float64),
                seq=e["seq"], object=e["obj"],
                window=np.array([a, b], dtype=np.int32), fps=np.float32(30.0),
            )
            keep.add(fn)
            n += 1
    for name in os.listdir(dest):
        p = os.path.join(dest, name)
        if name.endswith(".npz") and name not in keep:
            os.remove(p)
        elif os.path.islink(p):
            os.remove(p)
    return n


def _write_meta(ph, gr):
    meta = {
        "schema": "windows.v0",
        "note": "select-cut human+object, not robot qpos (that is processed/v1/)",
        "parahome": {
            "n": len(ph),
            "n_seq": len({e["seq"] for e in ph}),
            "by_object": dict(Counter(e["obj"] for e in ph).most_common()),
            "manifest": os.path.join(MANIFEST_DIR, "parahome_carry.json"),
            "contents": "xsens joints + SMPL-X params + obj_pose [qwxyz xyz]",
        },
        "grab": {
            "n": len(gr),
            "n_seq": len({e["seq"] for e in gr}),
            "by_object": dict(Counter(e["obj"] for e in gr).most_common()),
            "manifest": os.path.join(MANIFEST_DIR, "grab_carry.json"),
            "contents": "windowed obj_pose at 30 fps; human joints via loaders.grab.load(window=)",
        },
    }
    os.makedirs(OUT, exist_ok=True)
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=2)
    return meta


def _first_per_object(entries):
    seen, out = set(), []
    for e in entries:
        if e["obj"] in seen:
            continue
        seen.add(e["obj"])
        out.append(e)
    return out


def _prep_mesh(src, dst, max_faces=4000):
    import trimesh
    m = trimesh.load(src, force="mesh", process=False)
    if len(getattr(m, "faces", [])) > max_faces:
        try:
            m = m.simplify_quadric_decimation(face_count=max_faces)
        except Exception:
            pass
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    m.export(dst)
    return dst


def _parahome_scan_mesh(obj):
    return os.path.join(PARAHOME_RAW, "scan", obj, "simplified", "base.obj")


def _grab_contact_mesh(obj):
    for name in (f"{obj}.ply", f"{obj}.obj"):
        p = os.path.join(GRAB_MESH, name)
        if os.path.isfile(p):
            return p
    hits = sorted(f for f in os.listdir(GRAB_MESH) if f.lower().startswith(obj.lower()))
    if hits:
        return os.path.join(GRAB_MESH, hits[0])
    raise FileNotFoundError(obj)


def _add_capsule(scn, mujoco, a, b, radius, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3),
        np.zeros(3), np.eye(3).flatten(), np.array(rgba, np.float32))
    mujoco.mjv_connector(
        g, mujoco.mjtGeom.mjGEOM_CAPSULE, radius,
        a.astype(np.float64), b.astype(np.float64))
    scn.ngeom += 1


def _add_sphere(scn, mujoco, pos, radius, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0, 0]),
        pos.astype(np.float64), np.eye(3).flatten(), np.array(rgba, np.float32))
    scn.ngeom += 1


def render_clip(human, obj_pose, mesh_src, mp4, label, fps=30.0,
                bones=SMPLX_BONES, wrists=(20, 21), mesh_tag="object"):
    os.environ.setdefault("MUJOCO_GL", "glfw")
    import imageio.v2 as imageio
    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    meshdir = os.path.join(OUT, "_meshes")
    meshfile = f"{mesh_tag}.obj"
    dst = os.path.join(meshdir, meshfile)
    if not os.path.isfile(dst):
        _prep_mesh(mesh_src, dst)
    xml = SCENE.format(meshdir=meshdir, meshfile=meshfile)
    model = mujoco.MjModel.from_xml_string(xml)
    W, H = 640, 480
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, W)
    model.vis.global_.offheight = max(model.vis.global_.offheight, H)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=H, width=W, max_geom=3000)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.distance, cam.azimuth, cam.elevation = 2.6, 140.0, -12.0
    look = human[0, 0].astype(np.float64).copy()
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    os.makedirs(os.path.dirname(mp4), exist_ok=True)
    w = imageio.get_writer(
        mp4, fps=int(round(fps)), codec="libx264",
        output_params=["-crf", "24", "-pix_fmt", "yuv420p"],
        macro_block_size=1)
    for t in range(len(human)):
        data.qpos[0:3] = obj_pose[t, 4:7]
        data.qpos[3:7] = obj_pose[t, 0:4]
        mujoco.mj_forward(model, data)
        tgt = human[t, 0].astype(np.float64)
        look[:2] += 0.08 * (tgt[:2] - look[:2])
        look[2] = tgt[2]
        cam.lookat[:] = look
        renderer.update_scene(data, camera=cam)
        scn = renderer.scene
        j = human[t]
        for a, b in bones:
            _add_capsule(scn, mujoco, j[a], j[b], 0.018, (0.85, 0.87, 0.9, 1))
        for wi in wrists:
            _add_sphere(scn, mujoco, j[wi], 0.03, (0.95, 0.15, 0.15, 1))
        img = renderer.render()
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        dr.rectangle((8, 8, 632, 36), fill=(0, 0, 0, 160))
        dr.text((16, 12), f"{label}  f{t:03d}/{len(human)-1}", fill=(255, 255, 255), font=font)
        w.append_data(np.asarray(im))
    w.close()
    renderer.close()
    print("  wrote", mp4, len(human), "frames", flush=True)


def preview_parahome(entries):
    clips = _first_per_object(entries)
    prev = os.path.join(OUT, "preview")
    dest = os.path.join(OUT, "parahome")
    rows = []
    for e in clips:
        name = f"parahome_{e['obj']}_{e['seq']}"
        mp4 = os.path.join(prev, name + ".mp4")
        row = {"corpus": "parahome", "id": _parahome_id(e),
               "obj": e["obj"], "text": e["text"], "mp4": f"preview/{name}.mp4"}
        if os.path.isfile(mp4):
            print("  skip", mp4, flush=True)
            rows.append(row)
            continue
        d = np.load(os.path.join(dest, _parahome_id(e) + ".npz"))
        human = np.asarray(d["human_xsens"][:, :23], dtype=np.float64)
        render_clip(
            human, np.asarray(d["obj_pose"]), _parahome_scan_mesh(e["obj"]),
            mp4, f"{e['obj']}  {e['text']}", fps=float(d["fps"]),
            bones=XSENS23_BONES, wrists=(10, 14), mesh_tag=f"parahome_{e['obj']}")
        rows.append(row)
    return rows


def preview_grab(entries, n=6):
    from retargeting.loaders import grab as grab_load
    want = []
    for intent in ("lift", "pass", "offhand"):
        for e in entries:
            if e["seq"].split("/")[-1].split("_")[1] == intent and e not in want:
                want.append(e)
                break
        if len(want) >= n:
            break
    extra = [e for e in entries if e not in want]
    want = (want + extra)[:n]
    prev = os.path.join(OUT, "preview")
    rows = []
    for e in want:
        tag = e["seq"].replace("/", "__")
        a, b = e["window"]
        name = f"grab_{tag}__{a:05d}_{b:05d}"
        mp4 = os.path.join(prev, name + ".mp4")
        row = {"corpus": "grab", "id": name, "obj": e["obj"],
               "text": f"{e['seq']}  [{a},{b}]", "mp4": f"preview/{name}.mp4"}
        if os.path.isfile(mp4):
            print("  skip", mp4, flush=True)
            rows.append(row)
            continue
        data = grab_load.load(e["seq"], ROBOT_HEIGHT, window=e["window"])
        render_clip(
            data["human_joints"], data["obj_pose"], _grab_contact_mesh(e["obj"]),
            mp4, f"{e['seq']} [{a}-{b}]", fps=data["fps"], mesh_tag=f"grab_{e['obj']}")
        rows.append(row)
    return rows


def write_index(rows, meta):
    import glob
    from html import escape

    cap = {r["mp4"]: r for r in rows}
    prev = os.path.join(OUT, "preview")
    cards = []
    for mp4 in sorted(glob.glob(os.path.join(prev, "*.mp4"))):
        rel = "preview/" + os.path.basename(mp4)
        r = cap.get(rel, {})
        title = escape(str(r.get("text") or os.path.basename(mp4)[:-4]))
        head = escape(f"{r.get('corpus', '')}/{r.get('obj', '')}".strip("/"))
        cards.append(
            "<figure>\n"
            f'  <video src="{rel}" controls muted loop playsinline preload="metadata"></video>\n'
            f"  <figcaption><b>{head}</b> {title}</figcaption>\n"
            "</figure>"
        )
    if not cards:
        raise RuntimeError(f"no preview mp4 under {prev}")
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>carry windows preview</title>
<style>
  body {{ font: 15px/1.45 sans-serif; background: #111; color: #ddd; margin: 24px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(420px, 1fr)); gap: 16px; }}
  video {{ width: 100%; background: #000; display: block; }}
  figcaption {{ margin-top: 6px; color: #bbb; }}
  a {{ color: #9cf; }}
</style>
</head>
<body>
<h1>select-cut windows</h1>
<p>ParaHome {meta['parahome']['n']} segments / GRAB {meta['grab']['n']} clips
({len(cards)} preview videos). This folder is human+object;
robot qpos goes to <code>processed/v1/</code>.</p>
<p>If the editor preview is blank, open this file in a browser
(Cursor / VS Code often will not play local <code>mp4</code>).</p>
<div class="grid">
{chr(10).join(cards)}
</div>
</body>
</html>
"""
    path = os.path.join(OUT, "index.html")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(html)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    print(f"index {path} ({os.path.getsize(path)} bytes, {len(cards)} videos)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("parahome", "grab", "all"), default="all")
    ap.add_argument("--preview-only", action="store_true")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--preview-grab", type=int, default=6)
    args = ap.parse_args()
    ph = json.load(open(os.path.join(MANIFEST_DIR, "parahome_carry.json")))
    gr = json.load(open(os.path.join(MANIFEST_DIR, "grab_carry.json")))
    if not args.preview_only:
        if args.dataset in ("parahome", "all"):
            print(f"[export] parahome {len(ph)} windows")
            export_parahome(ph)
        if args.dataset in ("grab", "all"):
            print(f"[export] grab {len(gr)} windows")
            export_grab(gr)
    meta = _write_meta(ph, gr)
    print(f"[export] -> {OUT}")
    if args.no_preview:
        return
    rows = []
    if args.dataset in ("parahome", "all"):
        print("[preview] parahome one per object")
        rows += preview_parahome(ph)
    if args.dataset in ("grab", "all"):
        print(f"[preview] grab {args.preview_grab}")
        rows += preview_grab(gr, n=args.preview_grab)
    write_index(rows, meta)


if __name__ == "__main__":
    main()
