"""Measure the things we keep arguing about, on a retargeted trajectory.

Every claim about retargeting quality here has been of one of six kinds, so they all get
one definition and one implementation instead of being recomputed ad hoc per experiment:

  sole_z_min   deepest of the six foot contact frames. This is exactly what the floor
               constraint bounds, so it is the number the constraint should move.
  mesh_z_min   deepest vertex of the foot meshes. What you actually see in a render --
               the sole frames sit on the sole plane, the mesh corners go slightly lower.
  lift_max     highest either foot's sole reaches. Guards against "fixed" the penetration
               by forbidding stepping, which is the failure the two-sided pin had.
  slide        total XY path length of contact frames while they are on the floor
               (< 1 cm). Skating shows up here, and only here.
  ankle_jitter RMS second difference of the four ankle angles, in mrad. Chatter.
  hand_gap     closest approach from either hand FRAME to the object mesh. Kept for
               continuity, but read hand_surface instead: this robot's description bakes
               an open hand into `*_wrist_roll_link`, a 26.2 cm mesh, and the frame the
               retargeting maps `L_Wrist` onto sits 5.8 cm down it -- 17.5 cm short of the
               fingertips. Measuring from it says "the hand is 5 cm from the box" about a
               hand that is touching the box.
  hand_surface closest approach from the hand mesh's own vertices to the object's. This is
               what would collide, and it is the number to compare against the human's
               fingertip distance. UNSIGNED -- it is a nearest-neighbour query against the
               object's vertices, so a hand buried in the middle of a box still returns a
               small positive number. It says "the hand is at the surface"; it cannot say
               which side. Read `hand_pen` alongside it, always.
  hand_pen     signed distance from the hand mesh to the object, negative inside. Computed
               against the object's CONVEX HULL, which is exact for the boxes and cases
               that carry most of this corpus and an under-estimate of penetration for a
               concave object (a trashcan's interior reads as inside the hull). It exists
               because `hand_surface` read 0.06 cm on trajectories whose hands sat a
               median 1.8 cm INSIDE the box, and nothing in the loss or the metrics
               noticed -- ground truth itself penetrates on 43.7% of frames, because
               retargeting maps L_Wrist onto a frame 17.5 cm short of the fingertips and
               then puts that frame where the human's wrist was.

    python scripts/traj_metrics.py --npz a.npz --object largebox
    python scripts/traj_metrics.py --npz before.npz --npz after.npz --object largebox --json
"""

import argparse
import json
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FOOT_CONTACTS = [f"{s}_foot_contact_{p}" for s in ("left", "right")
                 for p in ("heel", "center", "tip")]
HAND_CONTACTS = ["left_hand_contact", "right_hand_contact"]
ANKLES = [f"{s}_ankle_{a}_joint" for s in ("left", "right") for a in ("pitch", "roll")]
FOOT_BODIES = ["left_ankle_roll_link", "right_ankle_roll_link"]
HAND_BODIES = ["left_wrist_roll_link", "right_wrist_roll_link"]
ON_FLOOR = 0.01  # a contact frame this close to z=0 is bearing weight


def body_id(model, name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)


def mesh_verts_of(model, body_names):
    """(geom_id, local_verts) for every mesh geom under these bodies."""
    wanted = {body_id(model, n) for n in body_names} - {-1}
    out = []
    for g in range(model.ngeom):
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        if model.geom_bodyid[g] not in wanted:
            continue
        m = model.geom_dataid[g]
        a, n = model.mesh_vertadr[m], model.mesh_vertnum[m]
        out.append((g, model.mesh_vert[a:a + n].astype(np.float64)))
    return out


def glide_ratio(foot_xy, qpos, fps=30.0, moving=0.05):
    """How much of the body's motion the feet are NOT paying for. Dimensionless.

    Per frame: the speed of the SLOWEST of the six contact points, over the root's speed.
    0 means something is planted while the body moves -- walking. 1 means the slowest
    contact point travels as fast as the body -- the whole robot translating, feet
    included, which is what gliding looks like.

    Args:
        foot_xy: [T, 6, 2] world xy of the six sole contact bodies, per frame.
        qpos:    [T, nq] the same frames; only the root's xy is read.

    Returns a dict, so `measure` can splat it into its own.

    Three earlier versions of this were wrong and the errors all pointed the same way --
    they made ground truth look bad, which sent the diagnosis after the data instead of
    the model:

      * `slide_cm` (still reported above) sums all six points and counts swing phase, so
        it charges a normal step for lifting a foot. It read 34.8 cm/s on ground truth
        that visibly does not slide.
      * A foot-flat variant required a segment where a whole sole stayed planted, which
        the gliding clips never satisfy -- so exactly the trajectories under suspicion
        were excluded from their own metric.
      * Normalising by the median body speed rather than per frame lets a clip that
        stands still for half its length dilute the half where it slides.

    The min-over-six, per-frame, ratio form has no exclusions and no aggregate in the
    denominator. Reference values on this corpus: ground truth 0.12, retargeted official
    walk 0.07, CoarseNet samples 0.39-0.56.

    Frames where the root is barely moving are dropped: the ratio's denominator goes to
    zero there and the quotient stops meaning anything. `moving` is in m/s.
    """
    if len(qpos) < 2:
        return {"glide": None, "glide_slowest_cm_s": None}
    vp = np.linalg.norm(np.diff(foot_xy, axis=0), axis=2) * fps      # [T-1, 6]
    vr = np.linalg.norm(np.diff(qpos[:, :2], axis=0), axis=1) * fps  # [T-1]
    mov = vr > moving
    if mov.sum() < 10:
        return {"glide": None, "glide_slowest_cm_s": None}
    slowest = vp.min(axis=1)
    return {"glide": round(float(np.median(slowest[mov] / vr[mov])), 3),
            "glide_slowest_cm_s": round(float(np.median(slowest[mov])) * 100, 1)}


def measure(npz, mjcf):
    d = np.load(npz)
    qpos = d["qpos"]
    fps = float(d["fps"])
    model = mujoco.MjModel.from_xml_path(mjcf)
    if model.nq != qpos.shape[1]:
        raise SystemExit(f"{os.path.basename(npz)}: nq={model.nq} vs qpos {qpos.shape[1]}")
    data = mujoco.MjData(model)

    feet = [body_id(model, n) for n in FOOT_CONTACTS]
    hands = [i for i in (body_id(model, n) for n in HAND_CONTACTS) if i >= 0]
    ankle_qadr = []
    for n in ANKLES:
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
        if j >= 0:
            ankle_qadr.append(model.jnt_qposadr[j])
    foot_meshes = mesh_verts_of(model, FOOT_BODIES)
    hand_meshes = mesh_verts_of(model, HAND_BODIES)

    # The object body is the only free joint besides the base; its mesh gives hand_gap.
    obj_geoms = []
    ob = body_id(model, next((mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b)
                              for b in range(model.nbody)
                              if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "")
                              .endswith("_link")
                              and (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "")
                              .split("_link")[0] in os.path.basename(mjcf)), ""))
    if ob >= 0:
        for g in range(model.ngeom):
            if model.geom_bodyid[g] == ob and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                m = model.geom_dataid[g]
                a, n = model.mesh_vertadr[m], model.mesh_vertnum[m]
                obj_geoms.append((g, model.mesh_vert[a:a + n].astype(np.float64)))

    # Built once, in the object's own frame. Every geom under the object body shares that
    # body's pose, so stacking their local vertices gives a cloud that is fixed for the
    # whole sequence -- only the hand has to be transformed into it per frame.
    obj_tree = cKDTree(np.vstack([v for _, v in obj_geoms])) if obj_geoms else None
    # Face planes of the object's convex hull, in the object's own frame -- see `hand_pen`.
    # Wrapped: ConvexHull raises on a degenerate or tiny point set, and a missing signed
    # metric is better than a metrics call that dies on one odd object.
    obj_hull = None
    if obj_geoms:
        try:
            from scipy.spatial import ConvexHull
            obj_hull = ConvexHull(np.vstack([v for _, v in obj_geoms])).equations
        except Exception:
            obj_hull = None

    sole_z, mesh_z, lift, gaps, surf, pen = [], [], [], [], [], []
    prev_xy, slide = None, 0.0
    foot_xy = []          # every frame's six contact points, for `glide`
    ankles = []
    for t in range(len(qpos)):
        data.qpos[:] = qpos[t]
        mujoco.mj_forward(model, data)

        p = data.xpos[feet]                                    # (6,3)
        sole_z.append(p[:, 2].min())
        lift.append(max(p[:3, 2].min(), p[3:, 2].min()))       # the higher foot's sole
        if prev_xy is not None:
            on = p[:, 2] < ON_FLOOR
            slide += float(np.linalg.norm(p[on, :2] - prev_xy[on, :2], axis=1).sum())
        prev_xy = p
        foot_xy.append(p[:, :2].copy())

        lo = np.inf
        for g, v in foot_meshes:
            lo = min(lo, float((data.geom_xpos[g] + v @ data.geom_xmat[g].reshape(3, 3).T)[:, 2].min()))
        mesh_z.append(lo)

        if obj_geoms:
            if hands or hand_meshes:
                # The object is rigid, so its vertices are fixed in its OWN frame -- build
                # the KD-tree once (outside the loop) and bring the hand into that frame
                # each frame instead. Rebuilding it per frame was the whole cost here:
                # monitor is 36.8k vertices x 204 frames.
                g0 = obj_geoms[0][0]
                R_obj = data.geom_xmat[g0].reshape(3, 3)
                p_obj = data.geom_xpos[g0]
            if hands:
                hp_local = (data.xpos[hands] - p_obj) @ R_obj
                gaps.append(float(obj_tree.query(hp_local, k=1)[0].min()))
            if hand_meshes:
                hv = np.vstack([data.geom_xpos[g] + v @ data.geom_xmat[g].reshape(3, 3).T
                                for g, v in hand_meshes])
                hl = (hv - p_obj) @ R_obj
                surf.append(float(obj_tree.query(hl, k=1)[0].min()))
                if obj_hull is not None:
                    # Signed, against the hull: positive outside every face, negative in.
                    pen.append(float((hl @ obj_hull[:, :3].T + obj_hull[:, 3]).max(1).min()))
        ankles.append([qpos[t, a] for a in ankle_qadr])

    ankles = np.asarray(ankles)
    jitter = (float(np.sqrt((np.diff(ankles, n=2, axis=0) ** 2).mean()) * 1e3)
              if len(ankles) > 2 and ankles.size else float("nan"))
    return {
        "file": os.path.basename(npz),
        "frames": int(len(qpos)),
        "fps": fps,
        "sole_z_min_cm": round(float(np.min(sole_z)) * 100, 2),
        "mesh_z_min_cm": round(float(np.min(mesh_z)) * 100, 2),
        "lift_max_cm": round(float(np.max(lift)) * 100, 2),
        "slide_cm": round(slide * 100, 1),
        **glide_ratio(np.asarray(foot_xy), qpos),
        "ankle_jitter_mrad": round(jitter, 1),
        "hand_gap_min_cm": round(float(np.min(gaps)) * 100, 2) if gaps else None,
        "hand_gap_med_cm": round(float(np.median(gaps)) * 100, 2) if gaps else None,
        "hand_surface_min_cm": round(float(np.min(surf)) * 100, 2) if surf else None,
        "hand_surface_med_cm": round(float(np.median(surf)) * 100, 2) if surf else None,
        "hand_pen_min_cm": round(float(np.min(pen)) * 100, 2) if pen else None,
        "hand_pen_med_cm": round(float(np.median(pen)) * 100, 2) if pen else None,
        "hand_pen_frac": round(float(np.mean([p < 0 for p in pen])), 3) if pen else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", action="append", required=True)
    ap.add_argument("--object", required=True)
    ap.add_argument("--robot", default="hu_d04")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    mjcf = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting/models",
                        args.robot, f"{args.robot}_31dof_w_{args.object}.xml")
    rows = [measure(p, mjcf) for p in args.npz]
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    keys = ["frames", "sole_z_min_cm", "mesh_z_min_cm", "lift_max_cm", "slide_cm",
            "ankle_jitter_mrad", "hand_surface_min_cm", "hand_surface_med_cm",
            "hand_gap_med_cm"]
    print(f"{'':34s}" + "".join(f"{k.replace('_cm','').replace('_mrad',''):>16s}" for k in keys))
    for r in rows:
        print(f"{r['file'][:33]:34s}" + "".join(f"{r[k]!s:>16s}" for k in keys))


if __name__ == "__main__":
    main()
