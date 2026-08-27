"""qpos <-> network motion vector. Channel meaning lives only here; no raw slices in loader/loss.

HU_D04, 372-D (schema v2). On disk: MuJoCo qpos [T, 45]:

    [xyz, qwxyz, 31 joints, object xyz+qwxyz]

The network sees:

    [  0:  3]  object translation
    [  3:  9]  object rotation 6D, relative to frame 0 of this window
    [  9: 12]  root position
    [ 12: 18]  root heading 6D
    [ 18: 49]  sin(q), 31
    [ 49: 80]  cos(q), 31
    [ 80: 84]  foot contact L heel L toe R heel R toe
    [ 84:177]  global body positions, 31 x 3   (FK of qpos, supervision heads)
    [177:363]  global body rotations, 31 x 6D  (FK of qpos, supervision heads)

The global p/R channels exist so L_diff supervises world geometry directly
(that is what let L_fk drop to position-only and fk_r be deleted). They are
supervision heads: decode ignores them and rebuilds qpos from root + angles;
when geometry must agree, FK `q`. The ROOT is deliberately absent from them --
its global pose already lives at [9:18] -- so the block holds the 31 non-root
bodies and FK body index i maps to global-channel body i-1.

Wrist contact is NOT a channel: under CarryNet every clip holds throughout, so
the per-hand label is clip-constant -- it stays in the pack on disk and reaches
losses as the `wrist_contact` batch field, never as a model output.

Features are per-dim normalized by the loader (stats cached as stats_v2.npz in
the pack dir, train-split statistics); `loader.denormalize` is the single
conversion point back to raw units.

Do not store per-link p/R: decode rebuilds qpos from root pose and joint angles.
Those 279 dims never reach the output; in the old 365-D representation they ate
76% of the diffusion gradient and the hip drifted 76°. When geometry must
agree, FK `q` — do not write it into this vector.

Rotations are 6D (continuous, no double cover); joint angles are (sin, cos) to
avoid the ±π wrap. Object 6D is relative to the window's first frame: absolute
heading is near-uniform in the canonical frame; relative rotation is "how much
the object turned this window". decode must carry object_ref_rot or the object
is off by an arbitrary rotation.

    from dataset.representation import encode, decode, R
    x = encode(qpos, feet=f)
    out = decode(x, object_ref_rot(qpos))   # out["qpos"]

Self-test:  python -m dataset.representation
"""
import numpy as np
import torch
import torch.nn.functional as F

NUM_JOINTS = 31
QPOS_DIM = 7 + NUM_JOINTS + 7  # 45
QPOS_OBJ = slice(7 + NUM_JOINTS, QPOS_DIM)  # 38:45

OBJ_TRANS = slice(0, 3)
OBJ_ROT6D = slice(3, 9)
ROOT_POS = slice(9, 12)
ROOT_ROT6D = slice(12, 18)
JOINT_SIN = slice(18, 18 + NUM_JOINTS)
JOINT_COS = slice(JOINT_SIN.stop, JOINT_SIN.stop + NUM_JOINTS)
CONTACT_FEET = slice(JOINT_COS.stop, JOINT_COS.stop + 4)
N_GLOBAL = NUM_JOINTS  # non-root bodies only; root's global pose is [9:18]
GLOBAL_P = slice(CONTACT_FEET.stop, CONTACT_FEET.stop + N_GLOBAL * 3)
GLOBAL_R6D = slice(GLOBAL_P.stop, GLOBAL_P.stop + N_GLOBAL * 6)
DIM = GLOBAL_R6D.stop  # 363


class R:
    """Named slices for x[..., R.OBJ_TRANS]. Same objects as the module-level constants."""
    NUM_JOINTS = NUM_JOINTS
    QPOS_DIM = QPOS_DIM
    QPOS_OBJ = QPOS_OBJ
    OBJ_TRANS = OBJ_TRANS
    OBJ_ROT6D = OBJ_ROT6D
    ROOT_POS = ROOT_POS
    ROOT_ROT6D = ROOT_ROT6D
    JOINT_SIN = JOINT_SIN
    JOINT_COS = JOINT_COS
    CONTACT_FEET = CONTACT_FEET
    N_GLOBAL = N_GLOBAL
    GLOBAL_P = GLOBAL_P
    GLOBAL_R6D = GLOBAL_R6D
    DIM = DIM


# HU_D04 joint limits, degrees, MuJoCo qpos order. atan2 returns (-π, π]; four
# shoulder limits cross that cut (left roll to 185°, left yaw to -195°), so a
# true 185° unfolds as -175° and looks out of range. Fold to the nearest turn
# around the interval centre. Every range is <360°, so there is at most one
# legal representative. Numbers are from hu_d04_31dof.xml; do not copy another robot.
_RANGE_DEG = (
    (-150.00, 150.00), (-50.00, 119.98), (-150.00, 150.00),
    (-4.98, 147.99), (-57.98, 35.01), (-24.98, 24.98),
    (-150.00, 150.00), (-119.98, 50.00), (-150.00, 150.00),
    (-4.98, 147.99), (-57.98, 35.01), (-24.98, 24.98),
    (-150.00, 150.00), (-30.02, 30.02), (-30.02, 44.98),
    (-44.98, 44.98), (-30.02, 44.98),
    (-159.97, 159.97), (-4.98, 185.01), (-194.98, 90.01),
    (-139.97, 90.01), (-134.99, 44.98), (-90.01, 90.01), (-90.01, 90.01),
    (-159.97, 159.97), (-185.01, 4.98), (-90.01, 194.98),
    (-139.97, 90.01), (-44.98, 134.99), (-90.01, 90.01), (-90.01, 90.01),
)
if len(_RANGE_DEG) != NUM_JOINTS:
    raise RuntimeError(f"joint ranges {len(_RANGE_DEG)} != {NUM_JOINTS}")
_JOINT_CENTRE = torch.deg2rad(torch.tensor([(a + b) / 2.0 for a, b in _RANGE_DEG]))


class _Atan2Stable(torch.autograd.Function):
    """atan2(s, c) with Jacobian bounded by 1.

    True d atan2/d(s,c) is (c/r^2, -s/r^2). Data (sin, cos) sits on the unit
    circle so r^2 = 1 and this is exact. Early diffusion x0 can collapse both
    channels to 0; flooring r^2 at 1 (not 1e-4) keeps L_fk Lipschitz there
    instead of amplifying 1e4-fold.
    """

    @staticmethod
    def forward(ctx, s, c):
        ctx.save_for_backward(s, c)
        return torch.atan2(s, c)

    @staticmethod
    def backward(ctx, g):
        s, c = ctx.saved_tensors
        r2 = (s * s + c * c).clamp_min(1.0)
        return g * (c / r2), g * (-s / r2)


def atan2_stable(s, c):
    return _Atan2Stable.apply(s, c)


def fold_to_joint_range(q):
    """Fold atan2's (-π, π] into each joint's own limits. No-op if the range already sits in (-π, π]."""
    c = _JOINT_CENTRE.to(device=q.device, dtype=q.dtype)
    return q + (2 * torch.pi) * torch.round((c - q) / (2 * torch.pi))


def _as_tensor(x, dtype=None):
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)
    if dtype is not None:
        x = x.to(dtype)
    return x


def _quat_wxyz_to_mat(q):
    """Unit quaternion [..., 4] wxyz -> [..., 3, 3]."""
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack((
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ), dim=-1).reshape(q.shape[:-1] + (3, 3))


def _mat_to_quat_wxyz(m):
    """[..., 3, 3] -> [..., 4] wxyz, real part taken non-negative (pytorch3d convention)."""
    batch = m.shape[:-2]
    m = m.reshape(-1, 3, 3)
    t = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    r = (1 + t).clamp_min(0).sqrt()
    w = 0.5 * r
    x = (m[:, 2, 1] - m[:, 1, 2]) / (2 * r).clamp_min(1e-8)
    y = (m[:, 0, 2] - m[:, 2, 0]) / (2 * r).clamp_min(1e-8)
    z = (m[:, 1, 0] - m[:, 0, 1]) / (2 * r).clamp_min(1e-8)
    # Unstable when the trace is near -1; take the largest-diagonal branch.
    bad = t < 0
    if bad.any():
        d0, d1, d2 = m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]
        case = torch.stack((d0, d1, d2), -1).argmax(-1)
        out = torch.stack((w, x, y, z), -1)
        for i, (a, b, c) in enumerate(((0, 1, 2), (1, 2, 0), (2, 0, 1))):
            sel = bad & (case == i)
            if not sel.any():
                continue
            s = (1 + m[sel, a, a] - m[sel, b, b] - m[sel, c, c]).clamp_min(0).sqrt()
            q = out[sel]
            q[:, 0] = (m[sel, c, b] - m[sel, b, c]) / (2 * s).clamp_min(1e-8)
            q[:, 1 + a] = 0.5 * s
            q[:, 1 + b] = (m[sel, a, b] + m[sel, b, a]) / (2 * s).clamp_min(1e-8)
            q[:, 1 + c] = (m[sel, a, c] + m[sel, c, a]) / (2 * s).clamp_min(1e-8)
            out[sel] = q
        w, x, y, z = out.unbind(-1)
    q = torch.stack((w, x, y, z), -1)
    q = F.normalize(q, dim=-1)
    q = torch.where((q[..., :1] < 0), -q, q)
    return q.reshape(batch + (4,))


def _mat_to_6d(m):
    """pytorch3d convention: first two rows of the rotation matrix."""
    return m[..., :2, :].reshape(m.shape[:-2] + (6,))


def _unit(v, min_norm=1.0):
    """v / max(||v||, min_norm). Exact on the data manifold (6D columns have
    length 1); Lipschitz at 0, so aux losses cannot send 1/||x|| through a
    collapsed diffusion x0. A straight-through 'pretend 6D is already R[:2]'
    is finite too, but dumps the full rotation gradient onto a near-zero 6D
    and fights L_diff."""
    return v / v.norm(dim=-1, keepdim=True).clamp_min(min_norm)


def _6d_to_mat(d, min_norm=1.0):
    """Zhou 6D -> 3x3 via Gram-Schmidt, Lipschitz in the columns."""
    d = _as_tensor(d)
    a1, a2 = d[..., :3], d[..., 3:]
    b1 = _unit(a1, min_norm)
    b2 = _unit(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, min_norm)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def object_ref_rot(qpos):
    """Object heading at window frame 0, 3x3. OBJ_ROT6D is relative to this; keep it with the encode window."""
    qpos = _as_tensor(qpos, torch.float32)
    return _quat_wxyz_to_mat(qpos[0, QPOS_OBJ.start + 3:QPOS_OBJ.stop])


def encode(qpos, feet=None, fk=None):
    """[T, 45] qpos -> [T, 363]. Object rotation is relative to frame 0; pass
    object_ref_rot(qpos) to decode.

    `fk` is a callable (root_pos, root_quat_wxyz, q) -> (pos [T,B,3], rot
    [T,B,3,3]) filling the global channels -- the loader always passes one.
    With fk=None those channels stay ZERO: acceptable only for pure-math
    self-tests, never for training data.
    """
    qpos = _as_tensor(qpos, torch.float32)
    if qpos.ndim != 2 or qpos.shape[-1] != QPOS_DIM:
        raise ValueError(f"expected [T, {QPOS_DIM}] qpos, got {tuple(qpos.shape)}")
    T = qpos.shape[0]
    x = qpos.new_zeros(T, DIM)
    x[:, ROOT_POS] = qpos[:, 0:3]
    x[:, ROOT_ROT6D] = _mat_to_6d(_quat_wxyz_to_mat(qpos[:, 3:7]))
    q = qpos[:, 7:7 + NUM_JOINTS]
    x[:, JOINT_SIN] = torch.sin(q)
    x[:, JOINT_COS] = torch.cos(q)
    obj = qpos[:, QPOS_OBJ]
    x[:, OBJ_TRANS] = obj[:, 0:3]
    obj_rot = _quat_wxyz_to_mat(obj[:, 3:7])
    ref = obj_rot[0:1]
    x[:, OBJ_ROT6D] = _mat_to_6d(obj_rot @ ref.transpose(-1, -2))
    if feet is not None:
        x[:, CONTACT_FEET] = _as_tensor(feet, x.dtype)
    if fk is not None:
        pos, rot = fk(qpos[:, 0:3], qpos[:, 3:7], q)
        x[:, GLOBAL_P] = pos[:, 1:].reshape(T, N_GLOBAL * 3).to(x.dtype)
        x[:, GLOBAL_R6D] = _mat_to_6d(rot[:, 1:]).reshape(T, N_GLOBAL * 6).to(x.dtype)
    return x


def decode(x, obj_ref_rot):
    """[T, 363] -> dict including reconstructed qpos. Global p/R channels are
    supervision heads and are ignored here: qpos rebuilds from root + angles. obj_ref_rot is required; see the module header."""
    x = _as_tensor(x, torch.float32)
    if x.ndim != 2 or x.shape[-1] != DIM:
        raise ValueError(f"expected [T, {DIM}] motion, got {tuple(x.shape)}")
    if obj_ref_rot is None:
        raise ValueError("decode needs obj_ref_rot: OBJ_ROT6D is relative to the window's first-frame object heading")
    ref = _as_tensor(obj_ref_rot, x.dtype)
    root_pos = x[:, ROOT_POS]
    root_rot = _6d_to_mat(x[:, ROOT_ROT6D])
    q = fold_to_joint_range(atan2_stable(x[:, JOINT_SIN], x[:, JOINT_COS]))
    obj_trans = x[:, OBJ_TRANS]
    obj_rot = _6d_to_mat(x[:, OBJ_ROT6D]) @ ref
    qpos = x.new_zeros(x.shape[0], QPOS_DIM)
    qpos[:, 0:3] = root_pos
    qpos[:, 3:7] = _mat_to_quat_wxyz(root_rot)
    qpos[:, 7:7 + NUM_JOINTS] = q
    qpos[:, QPOS_OBJ.start:QPOS_OBJ.start + 3] = obj_trans
    qpos[:, QPOS_OBJ.start + 3:QPOS_OBJ.stop] = _mat_to_quat_wxyz(obj_rot)
    return {
        "root_pos": root_pos,
        "root_rot": root_rot,
        "joint_angles": q,
        "obj_trans": obj_trans,
        "obj_rot": obj_rot,
        "feet_contact": x[:, CONTACT_FEET],
        "qpos": qpos,
    }


def _random_quat(n, rng):
    q = torch.as_tensor(rng.normal(size=(n, 4)), dtype=torch.float32)
    return F.normalize(q, dim=-1)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    T = 40
    qpos = torch.zeros(T, QPOS_DIM)
    qpos[:, 0:3] = torch.as_tensor(rng.normal(size=(T, 3)), dtype=torch.float32) * 0.1
    qpos[:, 2] += 0.9
    qpos[:, 3:7] = _random_quat(T, rng)
    lo = torch.deg2rad(torch.tensor([a for a, _ in _RANGE_DEG]))
    hi = torch.deg2rad(torch.tensor([b for _, b in _RANGE_DEG]))
    u = torch.as_tensor(rng.random(size=(T, NUM_JOINTS)), dtype=torch.float32)
    qpos[:, 7:7 + NUM_JOINTS] = lo + u * (hi - lo)
    qpos[:, QPOS_OBJ.start:QPOS_OBJ.start + 3] = torch.as_tensor(
        rng.normal(size=(T, 3)), dtype=torch.float32) * 0.2
    qpos[:, QPOS_OBJ.start + 3:QPOS_OBJ.stop] = _random_quat(T, rng)
    feet = torch.ones(T, 4)

    x = encode(qpos, feet=feet)
    assert x.shape == (T, DIM)
    out = decode(x, object_ref_rot(qpos))
    q_err = (out["joint_angles"] - qpos[:, 7:7 + NUM_JOINTS]).abs().max().item()
    p_err = (out["qpos"][:, 0:3] - qpos[:, 0:3]).abs().max().item()
    obj_p = (out["obj_trans"] - qpos[:, QPOS_OBJ.start:QPOS_OBJ.start + 3]).abs().max().item()

    def qdot(a, b):
        return (1.0 - (a * b).sum(-1).abs()).abs().max().item()

    rq = qdot(out["qpos"][:, 3:7], qpos[:, 3:7])
    oq = qdot(out["qpos"][:, QPOS_OBJ.start + 3:QPOS_OBJ.stop],
              qpos[:, QPOS_OBJ.start + 3:QPOS_OBJ.stop])
    print(f"  joints {q_err:.3e} rad   root {p_err:.3e} m   obj {obj_p:.3e} m")
    print(f"  root quat {rq:.3e}   obj quat {oq:.3e}")
    assert q_err < 1e-5 and p_err < 1e-6 and obj_p < 1e-6
    assert rq < 1e-5 and oq < 1e-5
    assert torch.equal(out["feet_contact"], feet)
    # Shoulder roll across the cut: 185° must fold into the limit, not stay at atan2's -175°.
    q_over = qpos.clone()
    q_over[:, 7 + 18] = torch.deg2rad(torch.tensor(185.0))  # left_shoulder_roll
    x2 = encode(q_over)
    rec = decode(x2, object_ref_rot(q_over))["joint_angles"][0, 18]
    rec_deg = float(torch.rad2deg(rec))
    print(f"  L shoulder roll 185° -> {rec_deg:.2f}°")
    assert 180.0 < rec_deg < 186.0
    z = torch.zeros(4, 6, requires_grad=True)
    (_6d_to_mat(z).sum()).backward()
    assert torch.isfinite(z.grad).all(), "6D backward must be finite at 0"
    assert z.grad.abs().max().item() <= 1.0 + 1e-5, "6D Jacobian must be Lipschitz"
    s = torch.zeros(8, requires_grad=True)
    c = torch.zeros(8, requires_grad=True)
    atan2_stable(s, c).sum().backward()
    assert torch.isfinite(s.grad).all() and torch.isfinite(c.grad).all()
    # On-manifold 6D (first two rows of a rotation) must match true Gram-Schmidt.
    R = _quat_wxyz_to_mat(_random_quat(16, rng))
    d = _mat_to_6d(R)
    rec = _6d_to_mat(d)
    assert (rec - R).abs().max().item() < 1e-5
    print("SELFTEST OK")
