"""Round-trip check for the VLK G1 representation, plus a look at the contact labels.

encode() must be lossless: every number CoarseNet will be trained on has to carry
enough information to rebuild the trajectory, or the model is being asked to learn a
representation that cannot be played back.

Usage:
  python -m manip.coarsenet.check_repr
"""

import numpy as np
import torch

from manip.coarsenet import paths
from manip.coarsenet import repr as R
from manip.coarsenet.check_fk_vs_mujoco import reorder_published_to_mujoco
from manip.coarsenet.fk import BODY_NAMES, HAND_NAMES, ForwardKinematics

MODELS = paths.MODELS
LARGEBOX = paths.LARGEBOX_MESH
# Any single retargeted sequence works. Which one, and whether its base pose needs
# reordering, depends on the robot -- see paths.default_sequence().
SEQ_NPZ, SEQ_IS_PUBLISHED = paths.default_sequence()


def check_round_trip(qpos, fk, contact):
    x = R.encode(qpos, fk, contact=contact)
    out = R.decode(x, R.object_ref_rot(qpos))

    print("\n--- round trip ---")
    ok = True

    def report(label, err, tol, unit=""):
        nonlocal ok
        status = "ok " if err < tol else "BAD"
        print(f"  {status} {label:24s} {err:.3e} {unit:5s} (tol {tol:g})")
        ok &= err < tol

    # Exact: these values are copied through, not transformed.
    report("joint angles", (out["joint_angles"] - qpos[:, 7:7 + R.NUM_JOINTS]).abs().max().item(), 1e-12, "rad")
    report("root position", (out["qpos"][:, 0:3] - qpos[:, 0:3]).abs().max().item(), 1e-12, "m")
    report("object position", (out["obj_trans"] - qpos[:, R.QPOS_OBJ.start:R.QPOS_OBJ.start + 3]).abs().max().item(), 1e-12, "m")
    # `p` is no longer stored, so there is no second copy to disagree with: the root
    # pose and the joint angles are the only source, and FK of them is the body poses.
    report("root round-trip", (out["root_pos"] - qpos[:, 0:3]).abs().max().item(), 1e-5, "m")

    # Looser: rebuilding a qpos means going matrix -> quaternion, and that conversion
    # takes a square root, so it only keeps about half the digits. 1e-7 on a unit
    # quaternion is ~2e-7 rad, i.e. a ten-thousandth of a degree.
    for name, a, b in [
        ("root quaternion", out["qpos"][:, 3:7], qpos[:, 3:7]),
        ("object quaternion", out["qpos"][:, R.QPOS_OBJ.start + 3:R.QPOS_OBJ.stop],
         qpos[:, R.QPOS_OBJ.start + 3:R.QPOS_OBJ.stop]),
    ]:
        # Quaternions are sign-ambiguous, so compare through |dot|.
        report(name, (1.0 - (a * b).sum(-1).abs()).abs().max().item(), 1e-6)

    print(f"  -> {'PASS' if ok else 'FAIL'}")
    return ok


def report_contact(qpos, dist, contact):
    c = contact.numpy()
    d = dist.numpy()
    T = len(c)
    box_z = qpos[:, 38].numpy()

    print("\n--- contact labels ---")
    print(f"  left  {int(c[:, 0].sum()):3d}/{T} frames    right {int(c[:, 1].sum()):3d}/{T} frames")
    print(f"  gap: min {d.min() * 100:.2f} cm   median {np.median(d) * 100:.2f} cm   max {d.max() * 100:.2f} cm")

    def span(mask):
        idx = np.where(mask)[0]
        return (idx[0], idx[-1]) if len(idx) else None

    both = span(c[:, 0] * c[:, 1] > 0)
    # The box leaving the floor is an independent witness of when it is being held.
    lifted = span(box_z > box_z[0] + 0.03)
    print(f"  both hands in contact : frames {both}")
    print(f"  box off the floor     : frames {lifted}")
    if both and lifted:
        print(f"  contact starts {lifted[0] - both[0]:+d} frames before the lift, "
              f"ends {both[1] - lifted[1]:+d} frames after the set-down")

    print("\n  frame   L_gap   R_gap   L R    box_z")
    for t in range(0, T, 10):
        print(f"  {t:5d}  {d[t, 0]:6.3f}  {d[t, 1]:6.3f}   {int(c[t, 0])} {int(c[t, 1])}   {box_z[t]:.3f}")


def main():
    urdf = paths.URDF
    fk = ForwardKinematics(urdf, body_names=BODY_NAMES, dtype=torch.float64)
    fk_hands = ForwardKinematics(urdf, body_names=HAND_NAMES, dtype=torch.float64)

    if SEQ_IS_PUBLISHED:
        paths.check_dataset()
    raw = np.load(paths.require(SEQ_NPZ, "no retargeted sequence to check against"))
    q = raw["qpos"].astype(np.float64)
    qpos = torch.from_numpy(reorder_published_to_mujoco(q) if SEQ_IS_PUBLISHED else q)
    rest_verts = R.load_rest_verts(LARGEBOX, dtype=torch.float64)
    hand_points = R.load_hand_points(f"{MODELS}/assets", dtype=torch.float64)

    print(f"qpos {tuple(qpos.shape)}   object {tuple(rest_verts.shape)}   hands {tuple(hand_points.shape)}")
    print(f"REPR_DIM = {R.REPR_DIM}")
    for name in ["OBJ_TRANS", "OBJ_ROT6D", "ROOT_POS", "ROOT_ROT6D", "JOINT_SIN", "JOINT_COS", "CONTACT", "CONTACT_FEET"]:
        s = getattr(R, name)
        print(f"  {name:11s} [{s.start:3d}:{s.stop:3d}]  {s.stop - s.start:3d}")

    dist = R.hand_surface_distance(qpos, fk_hands, hand_points, rest_verts)
    contact = (dist < 0.02).double()

    ok = check_round_trip(qpos, fk, contact)
    report_contact(qpos, dist, contact)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
