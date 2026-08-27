import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
"""Check `ForwardKinematics` against MuJoCo's `mj_forward`.

MuJoCo is the reference: the retargeting was solved in it, so if the FK layer
disagrees, every global position/rotation we feed CoarseNet is wrong.

Runs three cases:
  1. a real retargeted trajectory (raw solver output, MuJoCo qpos layout)
  2. the same sequence from the published HF dataset (needs field reordering)
  3. random configurations, to cover poses the data never visits

Usage:
  python -m manip.coarsenet.check_fk_vs_mujoco
"""

import argparse
import os

import mujoco
import numpy as np
import torch

from HOI.utils import paths
from HOI.utils.fk import BODY_NAMES, HAND_NAMES, NUM_JOINTS, ForwardKinematics

MODELS = paths.MODELS
PUBLISHED_NPZ, _ = paths.default_sequence()   # HOID: use a locally retargeted sequence
# Only present once the retargeting has been run locally; the check skips it if not.
RAW_NPZ = PUBLISHED_NPZ   # HOID: local sequences are already MuJoCo-ordered; no G1 release file


def reorder_published_to_mujoco(q):
    """[qw,qx,qy,qz,x,y,z|...] -> MuJoCo [x,y,z,qw,qx,qy,qz|...]; see preprocess_omomo.py --base-layout."""
    out = q.copy()
    out[:, 0:3], out[:, 3:7] = q[:, 4:7], q[:, 0:4]
    n = 7 + NUM_JOINTS
    if q.shape[1] >= n + 7:
        out[:, n:n + 3], out[:, n + 3:n + 7] = q[:, n + 4:n + 7], q[:, n:n + 4]
    return out


def mujoco_reference(model, qpos, body_names):
    """Ground-truth global body poses from mj_forward. [T,J,3], [T,J,3,3]."""
    data = mujoco.MjData(model)
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in body_names]
    if -1 in ids:
        raise ValueError(f"missing bodies: {[b for b, i in zip(body_names, ids) if i == -1]}")

    pos = np.zeros((len(qpos), len(ids), 3))
    rot = np.zeros((len(qpos), len(ids), 3, 3))
    for t, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        pos[t] = data.xpos[ids]
        rot[t] = data.xmat[ids].reshape(-1, 3, 3)
    return pos, rot


def rotation_angle_deg(a, b):
    """Angle between rotation matrices, stable near identity.

    The usual arccos((tr - 1)/2) is ill-conditioned there: its derivative blows up,
    so float32 rounding in the trace shows up as ~0.03 deg of phantom error. Going
    through arcsin of the Frobenius norm keeps the small-angle regime well behaved.
    """
    delta = np.einsum("...ij,...kj->...ik", a, b) - np.eye(3)
    s = np.linalg.norm(delta, axis=(-2, -1)) / (2.0 * np.sqrt(2.0))
    return np.degrees(2.0 * np.arcsin(np.clip(s, -1.0, 1.0)))


def compare(name, fk, model, qpos, body_names, dtype, pos_tol, rot_tol):
    ref_pos, ref_rot = mujoco_reference(model, qpos, body_names)

    q = torch.from_numpy(qpos).to(dtype)
    got_pos, got_rot = fk.from_qpos(q)
    got_pos = got_pos.double().numpy()
    got_rot = got_rot.double().numpy()

    pos_err = np.linalg.norm(got_pos - ref_pos, axis=-1) * 1000.0  # mm
    rot_err = rotation_angle_deg(got_rot, ref_rot)

    tag = "float64" if dtype == torch.float64 else "float32"
    print(f"\n{name}  [{tag}]  ({qpos.shape[0]} frames x {len(body_names)} bodies)")
    print(f"  position  max {pos_err.max():.3e} mm    mean {pos_err.mean():.3e} mm")
    print(f"  rotation  max {rot_err.max():.3e} deg   mean {rot_err.mean():.3e} deg")

    worst = np.unravel_index(pos_err.argmax(), pos_err.shape)
    print(f"  worst body: {body_names[worst[1]]} @ frame {worst[0]}")

    ok = pos_err.max() < pos_tol and rot_err.max() < rot_tol
    print(f"  -> {'PASS' if ok else 'FAIL'}  (tol {pos_tol:g} mm / {rot_tol:g} deg)")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-random", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    body_names = BODY_NAMES + HAND_NAMES
    model = mujoco.MjModel.from_xml_path(paths.MJCF)
    fk64 = ForwardKinematics(
        paths.URDF, body_names=body_names, dtype=torch.float64
    )
    fk32 = ForwardKinematics(paths.URDF, body_names=body_names)
    print(f"FK bodies: {fk64.num_bodies}   MuJoCo nq: {model.nq}")

    results = []

    pass  # HOID: OmniRetarget dataset not needed
    pub = reorder_published_to_mujoco(np.load(PUBLISHED_NPZ)["qpos"])[:, :7 + NUM_JOINTS]

    # Random poses: joint limits from the model, root anywhere, arbitrary orientation.
    rng = np.random.default_rng(args.seed)
    n = args.n_random
    lo, hi = model.jnt_range[1:, 0], model.jnt_range[1:, 1]
    quat = rng.normal(size=(n, 4))
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    rand = np.concatenate(
        [
            rng.uniform(-5, 5, size=(n, 3)),
            quat,
            rng.uniform(lo, hi, size=(n, NUM_JOINTS)),
        ],
        axis=1,
    )

    cases = [("published dataset (reordered)", pub), ("random configurations", rand)]
    if os.path.exists(RAW_NPZ):
        # The solver's own output, before the published reordering -- worth covering
        # when it is around, since that is the layout preprocess_omomo reads.
        cases.insert(0, ("raw retargeting output", np.load(RAW_NPZ)["qpos"][:, :7 + NUM_JOINTS]))
    else:
        print(f"\n(skipping raw retargeting output; not found at {RAW_NPZ})")

    # Agreement bottoms out around 1e-3 mm no matter the dtype, because the two model
    # files disagree slightly with each other: the URDF stores link orientations as rpy
    # at 5 significant digits, the MJCF stores the equivalent quaternion at 6, and each
    # rounds its own text. ~1e-6 of quaternion error over a ~0.3 m lever arm is ~0.6 um,
    # which is what shows up here. Tolerances sit just above that floor -- a real FK bug
    # (wrong axis, wrong parent, wrong joint order) misses by millimetres or more.
    print("\n" + "=" * 70 + "\nCORRECTNESS (float64 vs MuJoCo)\n" + "=" * 70)
    for name, q in cases:
        results.append(compare(name, fk64, model, q, body_names, torch.float64, 1e-2, 1e-3))

    # float32 is what training will actually run in.
    print("\n" + "=" * 70 + "\nPRECISION AS TRAINED (float32)\n" + "=" * 70)
    for name, q in cases:
        results.append(compare(name, fk32, model, q, body_names, torch.float32, 1e-2, 1e-3))

    print("\n" + ("ALL PASS" if all(results) else "FAILURES PRESENT"))
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
