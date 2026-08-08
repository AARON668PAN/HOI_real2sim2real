"""Do planted feet stay on the ground? Measured against the clip's own nominal.

`lift_max_cm` and `sole_z_min_cm` cannot answer this. The first is the max over the clip of
the higher foot, which the swing phase dominates; the second is a single minimum over the
whole clip, so one frame touching down satisfies it. What matters is the contact points that
the UN-AUGMENTED solve had on the ground: if those are in the air in the augmented solve,
the robot is walking on nothing.
"""
import os, sys, glob, random
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) \
    if "__file__" in dir() else "/root/HOI_real2sim2real"
PKG = os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting")
FOOT = ["left_foot_contact_heel", "left_foot_contact_center", "left_foot_contact_tip",
        "right_foot_contact_heel", "right_foot_contact_center", "right_foot_contact_tip"]
CACHE = {}
def feetz(p, obj):
    if obj not in CACHE:
        m = mujoco.MjModel.from_xml_path(f"{PKG}/models/hu_d04/hu_d04_31dof_w_{obj}.xml")
        CACHE[obj] = (m, mujoco.MjData(m),
                      [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in FOOT])
    m, d, ids = CACHE[obj]
    q = np.load(p)["qpos"]
    out = np.empty((len(q), 6))
    for t in range(len(q)):
        d.qpos[:] = q[t]; mujoco.mj_forward(m, d)
        out[t] = [d.xpos[i][2] for i in ids]
    return out * 100

def main():
    pat = sys.argv[1] if len(sys.argv) > 1 else "t*/*_h20_s0.npz"
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    fs = sorted(glob.glob(os.path.join(ROOT, "data/hu_d04_tasks", pat)))
    random.Random(0).shuffle(fs); fs = fs[:N]
    rows = []
    for p in fs:
        stem = os.path.basename(p)[:-4]
        import re
        m0 = re.match(r"^(sub\d+_([a-z]+)_\d+)", stem)   # OMOMO only: it is the lifted corpus
        if not m0: continue
        seq, obj = m0.group(1), m0.group(2)
        nom = os.path.join(ROOT, f"data/hu_d04_retargeted/{obj}/{seq}_original.npz")
        if not os.path.exists(nom): continue
        try:
            a = feetz(p, obj); b = feetz(nom, obj)
        except Exception:
            continue
        n = min(len(a), len(b)); a, b = a[:n], b[:n]
        plant = b < 1.0
        if plant.sum() == 0: continue
        exc = (a - b)[plant]
        rows.append((stem, float(np.median(exc)), float(np.percentile(exc, 95)),
                     float(exc.max()), float(100*(exc > 1.0).mean())))
    if not rows:
        raise SystemExit("no clips matched")
    med = np.array([r[1] for r in rows])
    print(f"{pat}   {len(rows)} 条抽样")
    print(f"  支撑腿浮起（相对 nominal）中位的中位  {np.median(med):5.2f} cm")
    print(f"  最差的一条                          {max(r[1] for r in rows):5.2f} cm")
    print(f"  超过 1 cm 的支撑帧占比 中位          {np.median([r[4] for r in rows]):5.1f}%")
    print(f"  中位浮起 >1cm 的 clip               {sum(1 for x in med if x>1.0)}/{len(rows)}")
    print("\n  最差 6 条:")
    for s, m2, p95, mx, pc in sorted(rows, key=lambda r: -r[1])[:6]:
        print(f"    {s[:34]:36s}中位 {m2:5.2f}  p95 {p95:5.2f}  最大 {mx:5.2f} cm  >1cm 的帧 {pc:4.0f}%")


if __name__ == "__main__":
    main()
