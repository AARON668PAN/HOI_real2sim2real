"""Where does a designed task put the object relative to the body, and what penetrates?
python draft_scripts/task_pass_diag.py <task_pass_*.npz> ..."""
import sys, os, numpy as np, mujoco
from scipy.spatial.transform import Rotation as Rot
HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); XML = os.path.join(HOID, "retargeting/models/hu_d04")
def root_frame(q, p):
    R = Rot.from_quat(q[[4, 5, 6, 3]]).as_matrix(); yaw = np.arctan2(R[1, 0], R[0, 0]); Ry = Rot.from_euler("z", yaw).as_matrix()
    return Ry.T @ (p - q[0:3])
def pen(m, d, q, obj_root, hand_bodies):
    d.qpos[:] = q; mujoco.mj_forward(m, d); oo = oh = ht = 0.0; who = ""
    for c in d.contact[:d.ncon]:
        if c.dist >= 0: continue
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]; n1, n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b1), mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b2)
        o1, o2 = m.body_rootid[b1] == obj_root, m.body_rootid[b2] == obj_root; h1, h2 = b1 in hand_bodies, b2 in hand_bodies
        if (o1 or o2) and not (o1 and o2):
            rb = n2 if o1 else n1
            if (h2 if o1 else h1): oh = max(oh, -c.dist)
            else:
                if -c.dist > oo: oo, who = -c.dist, rb
        elif (h1 != h2) and not (o1 or o2): ht = max(ht, -c.dist)
    return oo, oh, ht, who
def dims_of(obj):
    if obj.startswith("grailbox_"): return np.array([float(v) for v in obj[9:].split("x")]) / 1000.0   # name is in mm
    sys.path.insert(0, HOID); from retargeting.utils.fakebox import VARIANTS; return np.array(VARIANTS[obj], float)
def palm_sdf(m, d, q, wb, half):
    d.qpos[:] = q; mujoco.mj_forward(m, d); Rw = d.xmat[wb].reshape(3, 3); palm = d.xpos[wb] + Rw @ np.array([0, 0, -0.115]); n = Rw @ np.array([0, 1.0 if "right" in mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, wb) else -1.0, 0])   # left palm faces -y
    Rb = Rot.from_quat(q[[42, 43, 44, 41]]).as_matrix(); loc = Rb.T @ (palm - q[38:41]); out = np.abs(loc) - half
    sd = np.linalg.norm(np.maximum(out, 0)) + min(out.max(), 0); ax = int(np.argmax(out)); face_n = Rb[:, ax] * np.sign(loc[ax])
    return sd * 100, np.degrees(np.arccos(np.clip(-np.dot(n, face_n), -1, 1)))   # palm normal should point INTO the face (-face_n)
for f in sys.argv[1:]:
    z = np.load(f, allow_pickle=True); obj = str(z["obj"]); hold = str(z["hold"]); m = mujoco.MjModel.from_xml_path(os.path.join(XML, f"hu_d04_31dof_w_{obj}.xml")); d = mujoco.MjData(m)
    wb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{hold}_wrist_roll_link"); robot_root = m.body_rootid[wb]
    obj_root = next(m.body_rootid[b] for b in range(1, m.nbody) if m.body_rootid[b] not in (0, robot_root))
    hand_bodies = {b for b in range(m.nbody) if f"{hold}_" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "") and any(k in mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for k in ("wrist", "hand", "finger", "thumb", "palm"))}
    q = z["q"]; qr = z["q_raw"]; T = len(q); to = z["task_obj"]; half = 0.5 * dims_of(obj)
    gt0 = z["gt_q0"] if "gt_q0" in z.files else None
    for tag, qq in (("GT frame0 (pack)", gt0), ("gen t=0 raw", qr[0]), ("gen t=0 gripIK", q[0])):
        if qq is None: continue
        sd, ang = palm_sdf(m, d, qq, wb, half); print(f"   {tag:18s}: palm point->box surface {sd:5.1f} cm (palm surface is 1.7 cm in front)  palm normal vs nearest face {ang:4.0f} deg")
    tilt = lambda qq: np.degrees(np.arccos(np.abs(Rot.from_quat(qq[:, [42, 43, 44, 41]]).as_matrix()[:, 2, :]).max(1)))
    tg, tr = tilt(q), tilt(qr); print(f"   box tilt from level (deg): GT frame0 {tilt(gt0[None])[0]:.0f} | gen t=0 {tg[0]:.0f} | over clip med {np.median(tg):.0f} max {tg.max():.0f}")
    for tag, qq in (("raw   ", qr), ("gripIK", q)):
        v = np.array([palm_sdf(m, d, qq[t], wb, half)[0] for t in range(T)]); print(f"   {tag} palm point->box surface over clip: med {np.median(v):.1f} p90 {np.percentile(v,90):.1f} max {v.max():.1f} cm")
    a0, ae = root_frame(q[0], to[0]), root_frame(q[-1], to[-1]); mid = root_frame(q[T // 2], to[T // 2])
    print(f"== {os.path.basename(f)}  start clip {str(z['name'])[:40]}  hold {hold}")
    print(f"   object in ROOT frame (x fwd, y left, z above pelvis) m: start {a0.round(2)}  mid {mid.round(2)}  end {ae.round(2)}  | designed end - start world: {(to[-1]-to[0]).round(2)}")
    for tag, qq in (("raw   ", qr), ("gripIK", q)):
        res = np.array([pen(m, d, qq[t], obj_root, hand_bodies)[:3] for t in range(T)]) * 100; whos = [pen(m, d, qq[t], obj_root, hand_bodies)[3] for t in range(0, T, 10)]
        print(f"   {tag}: object-BODY(non-hand) pen max {res[:,0].max():.1f} cm ({(res[:,0]>0.5).sum()} frames >0.5) parts {sorted({w for w in whos if w})[:4]} | object-HAND pen max {res[:,1].max():.1f} | hand-TORSO/other pen max {res[:,2].max():.1f} ({(res[:,2]>0.5).sum()} frames)")
