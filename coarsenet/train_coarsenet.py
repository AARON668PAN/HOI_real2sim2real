"""Train CoarseNet on G1 trajectories.

A lean stand-in for `trainer_interaction_motion_diffusion.py`. That file is 4238 lines
and its `p_losses` slices the SMPL layout unconditionally --- `target[:, :, 12:12+24*3]`,
`hand_idx = [20, 21, 22, 23]` --- with no flag to turn it off, so it cannot be pointed at
a G1 representation without surgery in ~80 places. The denoising architecture itself is
clean and gets reused verbatim, which is also what VLK says they did: "we retain the
Transformer-based denoising architecture".

What is here: the diffusion process (cosine schedule, x0-prediction, the same settings
CoarseNet trains with) and the FK loss. What is deliberately not here yet: BPS object
geometry, CLIP text, waypoints, contact and penetration losses. Those come back once
this converges.

Usage:
  python -m manip.coarsenet.train_coarsenet --overfit 32 --steps 3000      # sanity check
  python -m manip.coarsenet.train_coarsenet --exp-name g1_cnet_v1          # full run
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from manip.coarsenet import repr as R
from manip.coarsenet.dataset import DEFAULT_URDF, G1ObjectTrajDataset
from manip.coarsenet.fk import BODY_NAMES, NUM_JOINTS, ForwardKinematics
from manip.model.transformer_object_motion_cond_diffusion import (
    TransformerDiffusionModel,
    cosine_beta_schedule,
    extract,
)


HAND_BODIES = [24, 31]   # left/right wrist_roll_link in BODY_NAMES -- the arm chain's end
FOOT_BODIES = [6, 12]    # left/right ankle_roll_link
# The four feet-contact labels are (L-heel, L-tip, R-heel, R-tip), but FK only gives body
# origins, and there is no separate heel/tip body -- both sit on the same ankle_roll_link.
# So the velocity term reads that one body twice per foot, once against each of its two
# labels: heel-planted and tip-planted are different frames of the same gait, and a foot
# with either in contact should not be translating.
FOOT_FRAME_BODIES = [6, 6, 12, 12]

FPS = 30.0

# A `glide` term lived here and was removed. It penalised a foot that was low AND moving,
# the dual of `feet`, aimed at the 60% of frames every configuration spent neither planted
# nor lifted against ground truth's 15.9%. Its four-quadrant unit test passed exactly as
# designed and it still failed, because it left an exit the test could not see: the height
# factor `(2cm - z)+` is zero whenever the foot is above 2 cm, so lifting the whole robot
# clears the term everywhere at once, far more cheaply than learning a gait.
#
# `feet` should have anchored the foot down, and did not, because it gates on the model's
# own predicted contact labels: feet that never land make the model predict "never
# planted", which zeroes that term too. One action escaped both. Anything reintroduced here
# needs an anchor that does not depend on labels the model also produces -- constraining
# the predicted stance fraction towards ground truth's is the obvious candidate, since
# levitating is then the *most* expensive option rather than the cheapest.
#
# That anchor is NOT what v8's sliding needs, though, and it is worth being precise about
# why before reaching for it again. Measured on the v8 run: ground truth is planted 48.6%
# of the time and the model predicts 45.2%, so the gate is intact. What is not intact is
# the term's share of the objective -- 3.3%, because it is a per-frame displacement in
# metres at 30 fps and 14.5 cm/s of sliding is 0.005 m/frame, a small number by
# construction rather than by weighting. Raising `--loss-w-feet` is the lever; a stance
# anchor addresses a failure that is not currently happening.


def build_cond_mask(x, valid, waypoint_every=30, static=None, full_object=False,
                    start_pose=False, start_pose_drop=0.0,
                    end_pose=False, end_pose_drop=0.0, root_waypoint_every=0):
    """Which entries of the representation are *given*. CHOIS's convention: 0 = given,
    1 = to be generated, and the condition itself is `x * (1 - cond_mask)`.

    With `full_object` the object's pose [0:9] is given on EVERY valid frame and the
    model predicts the robot alone. That is a different problem from CHOIS's, and it is
    the right one when the object trajectory is an input rather than something to invent
    -- a planner or a demonstration supplies it, and what is wanted back is a robot that
    walks to it and grips it. Three things follow, none of them small:

      * `obj_pts` becomes supervision of a channel that inference overwrites at every
        denoising step. It was 16.6% of the objective. Drop it.
      * The diffusion L1 stops scoring the 9 object channels (another 3.5%), so a fifth
        of the objective is freed for the robot. That is a larger reallocation than any
        weight on the terms that remain.
      * The seam disappears. Hard replacement at sparse anchors teleports the object --
        measured on v8, 4.7 cm median and up to 21 cm in a single frame at 30 fps, which
        is the flicker visible in the renders. Given every frame, there is no seam to
        paper over.

    `waypoint_every` and `static` are ignored when `full_object` is set.

    Otherwise, given:
      * frame 0, object pose [0:9] --- the initial state
      * every `waypoint_every`-th frame, object pose [0:9] --- the waypoints
      * the last valid frame, object pose [0:9] --- the final target

    The waypoints carry ORIENTATION as well as position, which CHOIS's do not and which
    v7 did not. Measured on v7's 16 test samples, object orientation is the one channel
    the model contributes nothing to: on the frames where it is not given, the sampled
    object is a mean 35.8 deg off ground truth, which is WORSE than slerping the two
    endpoints it was already given (29.9 deg) and only a little better than holding the
    initial orientation fixed (48.9 deg). It cannot be learnt from position alone --
    ground truth turns a mean 61 deg between consecutive anchors and up to 175 -- and on
    frames where orientation IS given the error is 0.0 deg, so conditioning is honoured
    exactly. Slerping through waypoints with the true orientation scores 10.1 deg, which
    is what this change buys, and it buys it without the model's help.

    Worth being precise about what was wrong: the generated interaction is internally
    consistent -- hand-to-object surface distance is a median 0.08 cm against ground
    truth's 0.34 -- so the model puts its hands on the object it invented. What it
    cannot do is put that object in the pose you asked for. This is a controllability
    fix, not a quality fix.

    The two changes the plan asks for against CHOIS are both free in this representation
    rather than being work:

      * "way point 由 [x, y] 改为 [x, y, z]" --- CHOIS masks `data[:, :, :2]`, an xy pair,
        because its waypoints are floor positions. `OBJ_TRANS` is already the full 3-vector
        (repr.py:39), so conditioning on it is xyz by construction.
      * "物体最终目标位置改为目标位置 + rot6d" --- `OBJ_ROT6D` already sits at [3:9]
        (repr.py:40), so the goal slice is [0:9] rather than a position alone.

    Waypoints past the end of a short window are dropped. Windows are zero-padded to a
    fixed length, so conditioning on a padded frame would teach the model that the object
    goes to the origin whenever a clip runs out.

    `end_pose` and `root_waypoint_every` turn this into a NAVIGATION mask. The object
    waypoints above answer "put this object here"; navigation asks the opposite question,
    "put the ROBOT here, in this pose", so the anchors move from the object's 9 channels
    to the robot's own. Both endpoints given makes windows chain exactly -- one window's
    end pose IS the next one's start pose, so a walk longer than the window has no seam
    to smooth over. That is the property upstream's navigation model cannot have: its
    mask gives a full body pose at frame 0 only, and its sampler never re-imposes the
    conditioning at all (`transformer_navigation_cond_diffusion.py:826` is commented
    out), which is why its root lands a measured 45-60 cm from each requested waypoint.
    Ours are hard-replaced every denoising step, so a given entry is exact.
    """
    m = torch.ones_like(x)
    bs, T, _ = x.shape
    ar = torch.arange(T, device=x.device)
    rows = torch.arange(bs, device=x.device)
    # The last REAL frame, not T-1: windows are zero-padded, and anchoring the end pose to
    # padding would teach the model that every short clip finishes collapsed at the origin.
    last = (valid.sum(dim=1).long() - 1).clamp_min(0)
    # Root and joints, not the contact labels -- those are consequences of the pose, and
    # handing them over would let the model read off its own stance instead of deciding it.
    pose = slice(R.ROOT_POS.start, R.JOINT_COS.stop)

    if start_pose:
        # Frame 0's robot pose -- root and joints, not the contact labels -- given rather
        # than generated, so a task can specify what the robot is standing in when the
        # clip opens. Forcing this at sampling time on a model trained without it does
        # NOT work: measured, the pose obeys but frames 0 and 1 differ by 46-61 degrees,
        # because nothing ever taught the network that those channels arrive filled in.
        # Same seam the object's sparse anchors used to produce, same fix -- put it in
        # training.
        #
        # Dropped per sample, like the text and the hand switch, so one checkpoint serves
        # both "start from this pose" and "you decide".
        keep = (torch.rand(bs, device=x.device) >= start_pose_drop).float()[:, None]
        m[:, 0, pose] = m[:, 0, pose] * (1.0 - keep)

    if end_pose:
        # The keyframe. Same channels as `start_pose` at the other end of the window, and
        # dropped independently -- a checkpoint that only ever saw both endpoints given
        # cannot answer "walk this way and stop wherever is natural", which is what the
        # last window of a chain wants when no grasp follows it.
        keep = (torch.rand(bs, device=x.device) >= end_pose_drop).float()[:, None]
        m[rows, last, pose] = m[rows, last, pose] * (1.0 - keep)

    if root_waypoint_every:
        # Position AND heading, [9:18]. Heading is not a refinement: a route is a sequence
        # of places to BE and directions to FACE, and a robot that hits every waypoint
        # walking sideways has satisfied the positions and failed the route. It is also
        # what the object waypoints already learnt the hard way -- v7 gave position alone
        # and the model contributed nothing to orientation, scoring worse than slerping
        # the two endpoints it was handed for free.
        rw = slice(R.ROOT_POS.start, R.ROOT_ROT6D.stop)
        sel = torch.zeros(bs, T, dtype=torch.bool, device=x.device)
        sel[:, ar[root_waypoint_every - 1::root_waypoint_every]] = True
        sel &= valid.bool()
        m[..., rw] = torch.where(sel[..., None], torch.zeros_like(m[..., rw]), m[..., rw])

    goal = slice(R.OBJ_TRANS.start, R.OBJ_ROT6D.stop)  # [0:9], translation + rot6d

    if full_object:
        # Padded frames stay masked. Conditioning on one would teach the model that the
        # object goes to the origin whenever a clip runs out -- the same trap the
        # waypoint path guards against, and it does not go away here.
        m[..., goal] = torch.where(valid.bool()[..., None],
                                   torch.zeros_like(m[..., goal]), m[..., goal])
        return m

    wp = torch.zeros(bs, T, dtype=torch.bool, device=x.device)
    wp[:, ar[waypoint_every - 1::waypoint_every]] = True
    wp &= valid.bool()
    m[..., goal] = torch.where(wp[..., None], torch.zeros_like(m[..., goal]), m[..., goal])

    m[:, 0, goal] = 0
    m[rows, last, goal] = 0

    if static is not None:
        # CHOIS's `--add_object_static`: wherever neither hand is on the object and it is
        # not moving, its position is *given* rather than generated. Measured on our
        # samples, those are exactly the frames that go wrong -- the object floats
        # +2.06 cm there while frames under an actual carry are off by -1.50 cm, and the
        # generated object keeps drifting for 1.5 s after ground truth has put it down.
        # Nothing has to learn "resting means perfectly still" if it is simply told.
        s = static.bool()
        m[..., R.OBJ_TRANS] = torch.where(
            s[..., None], torch.zeros_like(m[..., R.OBJ_TRANS]), m[..., R.OBJ_TRANS])
        # Orientation is given only on a random subset of the static clips, matching
        # upstream. Always giving it would let the model lean on a channel it will not
        # have at sampling time for a novel task; never giving it wastes the easiest
        # supervision there is.
        keep = (torch.rand(bs, 1, device=x.device) > 0.5).float()[..., None]
        so = (static * keep.squeeze(-1)).bool()
        m[..., R.OBJ_ROT6D] = torch.where(
            so[..., None], torch.zeros_like(m[..., R.OBJ_ROT6D]), m[..., R.OBJ_ROT6D])
    return m


ANKLE_ROLL = [6, 12]  # left/right ankle_roll_link in BODY_NAMES
# The sole sits 6.50 cm below the ankle_roll_link origin, measured with mj_forward over a
# retargeted clip: the six `*_foot_contact_*` frames bottom out at -0.0050 m while the
# ankle body origin bottoms out at 0.0583 m. FK gives body origins, so without this offset
# a floor term reads `min(ankle_z, 0)` and stays at exactly zero through 6.5 cm of real
# penetration -- which is what the first version of this did. Same trap as `hand_gap` vs
# `hand_surface` in scripts/traj_metrics.py: the frame is not the surface.
SOLE_BELOW_ANKLE = 0.0650

# The height a sole has to clear before the label calls it swinging, and the same 1 cm
# `preprocess_omomo.feet_contact_labels` uses. Ground truth's planted soles sit at -0.36 cm
# median (p95 0.60) and its swinging ones at 1.62 cm (p10 0.06) -- a 2 cm question with 17%
# overlap, against the hands' 42 cm with 3%.
#
# GRASP_MARGIN lived beside this and went with `grasp`: 0.154 m, the distance from the
# wrist_roll_link origin to the nearest object keypoint when the demonstration says that
# hand holds -- median 9.93 cm, p95 15.38, against 51.89 for frames it calls not-holding,
# with 3% overlap. Worth keeping on the record: whatever replaces `grasp` will want it, and
# the 42 cm separation between those two populations is why the hands could be pinned by
# geometry where the feet (2 cm apart, 17% overlap) could not.
FLOOR_MARGIN = 0.01


def _hand_local_points(n_per_hand=48, seed=0):
    """[2, P, 3] hand-surface points in each wrist_roll_link's own frame."""
    import mujoco
    from manip.coarsenet import paths
    m = mujoco.MjModel.from_xml_path(paths.MJCF)
    rng = np.random.default_rng(seed)
    out = []
    for side in ("left", "right"):
        pts = []
        for g in range(m.ngeom):
            bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
            if bn != f"{side}_wrist_roll_link" or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mi = m.geom_dataid[g]
            a, k = m.mesh_vertadr[mi], m.mesh_vertnum[mi]
            v = m.mesh_vert[a:a + k].astype(np.float64)
            Rg = np.empty(9)
            mujoco.mju_quat2Mat(Rg, m.geom_quat[g])
            pts.append(m.geom_pos[g] + v @ Rg.reshape(3, 3).T)
        if not pts:
            raise KeyError(f"no hand mesh on {side}_wrist_roll_link in {paths.MJCF}")
        pts = np.vstack(pts)
        out.append(pts[rng.permutation(len(pts))[:n_per_hand]])
    n = min(len(o) for o in out)
    return torch.tensor(np.stack([o[:n] for o in out]), dtype=torch.float32)


def guidance_loss(x0, ds, fk, x_known, cond_mask,
                  w_floor=1.0, w_way=0.3, w_static=0.3, normalize_terms=False):
    """Differentiable constraints on a predicted clean trajectory, for sampling-time
    guidance. Returns (total, parts) with everything in metres.

    Three terms, one per defect that measurement actually found in the samples:

      floor   the ankle-roll bodies sit 1.5-3.6 cm through the ground. One-sided, like the
              retargeting solver's floor bound and CHOIS's `loss_floor_object` --- it
              penalises going below, never being above, so stepping stays possible. The
              two-sided version pins the feet down; see the README table.
      way     the object misses its own waypoints by ~12 cm when the trajectory is left
              free, and jumps 10-40 cm in one frame when they are hard-replaced instead.
              A gradient pulls it towards them over many steps rather than teleporting it
              in one, which is what makes the difference between the two visible.
      static  a resting object wobbles 1.7 cm where ground truth is flat to 0.00 cm.
              Penalises object velocity wherever the model's own contact labels say
              neither hand is on it, which is CHOIS's static-flag condition
              (`no contact AND slow`) used as a loss instead of as a condition.

    Positions come from FK of the predicted joint angles rather than from the predicted
    body positions: the two disagree by 1-3 cm in these samples, and FK is the half that
    the robot can actually hold.
    """
    # `.to()` on a module is in-place, and sample_coarsenet's `diagnose` moves this same
    # FK to the CPU to check a ground-truth window before sampling starts. Pinning the
    # device here rather than trusting the caller keeps that from turning into a
    # mid-sampling device mismatch.
    fk = fk.to(x0.device)
    raw = ds.denormalize(x0)
    parts = {}

    import pytorch3d.transforms as transforms
    q = torch.atan2(raw[..., R.JOINT_SIN], raw[..., R.JOINT_COS])
    root_quat = transforms.matrix_to_quaternion(
        transforms.rotation_6d_to_matrix(raw[..., R.ROOT_ROT6D]))
    fk_pos, _ = fk(raw[..., R.ROOT_POS], root_quat, q)    # [B, T, 32, 3]

    sole_z = fk_pos[..., ANKLE_ROLL, 2] - SOLE_BELOW_ANKLE
    parts["floor"] = torch.minimum(sole_z, torch.zeros_like(sole_z)).abs().mean()

    # The floor term must not be free to drag the object along with it. It acts on the
    # root and the leg joints; the object channels are a separate part of the same vector,
    # and with one summed loss the optimiser will happily pay 76 cm of waypoint error to
    # buy 5 cm of foot clearance -- which is exactly what an unseparated version did.
    # Detaching here keeps each term's gradient on the channels it is actually about.
    obj = raw[..., R.OBJ_TRANS]
    known = ds.denormalize(x_known)[..., R.OBJ_TRANS]
    # cond_mask is 0 where an entry is given; collapse the 3 translation channels to a
    # per-frame weight so a frame counts once whether 3 or 9 of its entries were pinned.
    w = (1.0 - cond_mask[..., R.OBJ_TRANS]).amax(dim=-1)  # [B, T]
    # `.norm()` is exactly zero when a sample already sits on its waypoint, and the
    # gradient of the Euclidean norm at the origin is undefined -- autograd returns NaN
    # there and it spreads through the whole step. The epsilon keeps it differentiable.
    def safe_norm(v):
        return (v.pow(2).sum(dim=-1) + 1e-12).sqrt()

    parts["way"] = (safe_norm(obj - known) * w).sum() / w.sum().clamp_min(1)

    v = safe_norm(obj[:, 1:] - obj[:, :-1])               # [B, T-1]
    free = (raw[..., R.CONTACT] < 0.5).all(dim=-1).float()[:, 1:]
    parts["static"] = (v * free).sum() / free.sum().clamp_min(1)

    # Terms stay in metres and are summed with fixed weights. Dividing each by a detached
    # copy of its own magnitude was tried and is worse, not better: a term that starts
    # near zero -- `way` is exactly 0 when the sample already sits on its waypoints --
    # gets its gradient amplified by 1/clamp_min(1e-4), i.e. ten thousand-fold, and the
    # first step throws the object four metres before the amplification decays enough to
    # crawl back. Kept behind a flag as a record of that.
    if normalize_terms:
        total = sum(w * p / p.detach().clamp_min(1e-4)
                    for w, p in [(w_floor, parts["floor"]), (w_way, parts["way"]),
                                 (w_static, parts["static"])])
    else:
        total = (w_floor * parts["floor"] + w_way * parts["way"]
                 + w_static * parts["static"])
    return total, parts


class G1CoarseNet(torch.nn.Module):
    """x0-prediction diffusion over the 339-D G1 representation."""

    def __init__(
        self,
        d_feats=R.REPR_DIM,
        d_model=512,
        n_dec_layers=4,
        n_head=4,
        d_k=256,
        d_v=256,
        max_timesteps=121,
        timesteps=1000,
        urdf=DEFAULT_URDF,
        conditional=False,
        clip_dim=512,
        bps_dim=0,
        bps_feat=256,
        obj_ref_dim=6,
        hand_mode_dim=0,
        slim_object=False,
        no_contact=False,
    ):
        super().__init__()
        self.d_feats = d_feats
        self.conditional = conditional
        self.bps_dim = bps_dim
        self.hand_mode_dim = hand_mode_dim
        # 物体整轨给定（full_object）后，物体 9 通道是"无人评分、每步被覆盖"的死
        # 输出。slim 在模型边界截掉它们：去噪器进出都只有机器人通道，物体真值在
        # 出口拼回，对外仍是完整表示——repr/数据集/损失/采样管线一概不动。物体轨迹
        # 从条件通道进来（那份是掩码后的真值，天然完整），所以只在 conditional 下
        # 合法。附带收益：x0 的物体通道从此恒为真值，几何损失在 full_object 下再
        # 没有"读到无监督垃圾"的坑（pen 曾经就踩在这上面）。
        self.slim_object = slim_object
        self.obj_ch = R.OBJ_ROT6D.stop if slim_object else 0
        # 接触 6 通道的消融。它们曾是采样期的工作记忆——干预实验（2026-08-17）：把
        # 网络读到的接触输入置零，动作平均偏 6.8°/root 8.8 cm，比换种子重采还大。
        # 这刀砍掉整条回路：不读不写，问主干能否把相位内化进隐状态。feet/in-hand
        # 损失不受影响——生产配方的门控读的是 GT 标签，不是这几维。
        self.no_contact = no_contact
        self.ct_ch = (R.CONTACT_FEET.stop - R.CONTACT.start) if no_contact else 0
        self.gen_hi = d_feats - self.ct_ch
        if slim_object and not conditional:
            raise ValueError("slim_object needs the conditional channels: "
                             "the object trajectory only enters through them")
        # CHOIS concatenates a masked copy of the motion onto the input channels, which is
        # why its `d_input_feats` is `2 * d_feats`. Unconditional keeps the zero-width
        # condition the port started with, so both modes share one architecture.
        d_core = d_feats - self.obj_ch - self.ct_ch
        self.denoise_fn = TransformerDiffusionModel(
            d_input_feats=(d_core + d_feats
                           + (bps_feat if bps_dim else 0) + obj_ref_dim
                           + hand_mode_dim)
            if conditional else d_core,
            d_feats=d_core,
            d_model=d_model,
            n_dec_layers=n_dec_layers,
            n_head=n_head,
            d_k=d_k,
            d_v=d_v,
            max_timesteps=max_timesteps,
        )

        # cosine_beta_schedule builds in float64; keep the maths there, store float32
        # so q_sample doesn't silently promote the batch and trip the conv layers.
        betas = cosine_beta_schedule(timesteps)
        alphas_cumprod = torch.cumprod(1.0 - betas, dim=0).float()
        betas = betas.float()
        self.num_timesteps = int(timesteps)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", alphas_cumprod.sqrt())
        self.register_buffer("sqrt_one_minus_alphas_cumprod", (1.0 - alphas_cumprod).sqrt())

        # Text arrives as a precomputed 512-D CLIP embedding, not as a string: CHOIS
        # freezes CLIP (`load_and_freeze_clip`), so encoding once during preprocessing is
        # equivalent and keeps CLIP out of the training loop and off the GPU box. This
        # projection is the only learned part, and it matches CHOIS's own `clip_encoder`.
        self.clip_encoder = torch.nn.Linear(clip_dim, d_model) if conditional else None

        # Object shape, as CHOIS feeds it: a 1024x3 basis-point-set descriptor squeezed
        # to 256 and repeated across time, so it sits in the condition channels beside
        # the waypoints rather than in the timestep embedding beside the text. Shape is
        # the one input the model has never had -- with only a 9-D object pose it decides
        # where to put a hand while knowing nothing about where the surface is.
        self.bps_encoder = (torch.nn.Sequential(
            torch.nn.Linear(bps_dim, 512), torch.nn.ReLU(), torch.nn.Linear(512, bps_feat))
            if (conditional and bps_dim) else None)

        # Kept on the module so the FK loss runs on whatever device the model is on.
        self.fk = ForwardKinematics(urdf, body_names=BODY_NAMES)

        # Points on each hand, in its wrist_roll_link's frame, for the penetration term.
        # Selected by BODY name: those mesh geoms are unnamed, so filtering on the geom
        # name matches nothing and yields a loss that is silently always zero.
        self.register_buffer("hand_local", _hand_local_points(), persistent=False)

    def q_sample(self, x_start, t, noise):
        return (
            extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    def forward(self, x_start, mask, ds=None,
                cond_mask=None, text_emb=None, text_drop=0.0,
                obj_kpts=None, bps=None, weights=None,
                obj_ref_rot=None, obj_ref_rot6d=None,
                hand_mode=None, hand_mode_drop=0.0, obj_hull=None):
        weights = weights or {}
        bs = x_start.shape[0]
        t = torch.randint(0, self.num_timesteps, (bs,), device=x_start.device).long()
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start, t, noise)

        # `padding_mask` is BS X 1 X (T+1): the transformer prepends a token for t.
        padding_mask = torch.cat(
            [torch.ones(bs, 1, device=mask.device), mask], dim=1
        )[:, None, :]
        # `condition` is concatenated onto the input channels; a zero-width tensor is
        # how "no conditioning" is expressed without touching the architecture.
        if self.conditional and cond_mask is not None:
            cond = x_start * (1.0 - cond_mask)
        else:
            cond = x_noisy.new_zeros(bs, x_noisy.shape[1], 0)
        cond = self._add_bps(cond, bps)
        cond = self._add_obj_ref(cond, obj_ref_rot6d)
        if hand_mode is not None and hand_mode_drop > 0:
            # Same device as text dropout, and for the same reason: without ever seeing
            # "unspecified" the model has no unconditional branch and `--hands auto` at
            # sampling time is extrapolating. Zeroing all three channels is what the
            # `specified` flag exists to make unambiguous.
            keep = (torch.rand(bs, 1, device=hand_mode.device) >= hand_mode_drop).float()
            hand_mode = hand_mode * keep
        cond = self._add_hand_mode(cond, hand_mode)

        lang = None
        if self.clip_encoder is not None and text_emb is not None:
            lang = self.clip_encoder(text_emb)
            if text_drop > 0:
                # Classifier-free guidance needs the unconditional branch to exist, so a
                # fraction of samples are trained with the text dropped. Without this the
                # model has never seen "no text" and guidance at sampling time is
                # extrapolating from a distribution it was never given.
                keep = (torch.rand(bs, 1, device=lang.device) >= text_drop).float()
                lang = lang * keep

        cut = bool(self.obj_ch or self.ct_ch)
        x_in = x_noisy[..., self.obj_ch:self.gen_hi] if cut else x_noisy
        x0 = self.denoise_fn(x_in, t, cond, language_embedding=lang,
                             padding_mask=padding_mask)
        if cut:
            # 出口拼回真值：物体通道（给定项，损失本就记零分）和接触通道（拼
            # x_start 后 L1 结构性为零；门控类损失读的本来就是 GT 标签）。
            x0 = torch.cat([x_start[..., :self.obj_ch], x0,
                            x_start[..., self.gen_hi:]], dim=-1)

        # Score only what the model is actually asked to generate. CHOIS scores every
        # channel including the given ones, which is harmless while the given set is a
        # handful of anchor frames -- and pure waste once the whole object trajectory is
        # handed over, because inference overwrites those 9 channels at every denoising
        # step. Measured on v8's objective they were 3.5% of the total.
        #
        # `w` becomes [B,T,D] rather than [B,T,1], so `w.sum()` now counts scored ENTRIES
        # and the trailing `/ d_feats` that turned an entry-sum into an entry-mean has to
        # go with it. Leaving it in divides the diffusion term by 86 a second time and
        # silently drops it to ~1% of the objective.
        # Gated on `full_object` rather than applied unconditionally: under the waypoint
        # mask the given set is five frames of nine channels, 0.4% of the tensor, and
        # changing it would move the v7/v8 baselines this run is measured against for no
        # gain.
        w = mask[:, :, None]
        if cond_mask is not None and weights.get("full_object"):
            # Only the OBJECT's channels come out. Masking every given entry is what broke
            # v13: with `--start-pose` the robot's frame-0 channels are given on 80% of
            # samples and dropped on 20%, so excluding them from the loss left the model
            # scored on producing them one time in five. It stopped being able to. Sampled
            # with the pose not given, its frame-0 knee came out at 187 degrees against a
            # limit of 148, and with the pose given the seam moved to frame 1 and read 187
            # degrees there instead. Training said the same thing first -- diffusion,
            # pose_p and pose_r all 4x worse than v9d while `feet` and `obj_pts_in_hand`,
            # which are velocity- and object-relative, were unchanged.
            #
            # The object is different in kind: it is given on every frame of every sample,
            # so nothing is ever asked to produce it and dropping it from the loss frees
            # capacity rather than starving a skill.
            w = w.repeat(1, 1, x_start.shape[-1]).clone()
            og = slice(R.OBJ_TRANS.start, R.OBJ_ROT6D.stop)
            w[..., og] = w[..., og] * cond_mask[..., og]
            loss = (F.l1_loss(x0, x_start, reduction="none") * w).sum() / w.sum().clamp_min(1)
        else:
            loss = (F.l1_loss(x0, x_start, reduction="none") * w).sum() \
                / w.sum().clamp_min(1) / x_start.shape[-1]

        # The switch as the loss sees it is the DROPPED one: on a sample whose
        # switch was zeroed there is nothing being asked for, so `hands` must not
        # score it. `sw` is all-zero there and both terms vanish on their own.
        parts = {"diffusion": loss.detach()}
        for k, v in self.aux_losses(x0, x_start, mask, ds, obj_kpts, weights,
                                    obj_ref_rot, obj_hull, hand_mode).items():
            parts[k] = v.detach()
            if k.startswith("_"):     # a reported diagnostic, not a term of the objective
                continue
            loss = loss + weights[f"w_{k.split('_')[0] if k.startswith('pose') else k}"] * v
        return loss, parts

    def aux_losses(self, x0, x_start, mask, ds, obj_kpts, w, obj_ref_rot=None,
                   obj_hull=None, hand_mode=None):
        """The geometric terms CHOIS trains with and this port did not have.

        The diffusion L1 already covers every channel, so none of these adds information
        the network could not in principle extract. What they add is *weight*, aimed at
        the four quantities that measurement said were wrong, in the units they are wrong
        in -- metres of end-effector error, not normalised-vector L1 spread evenly over
        361 channels where the object holds 2.5% and a hand holds 0.8%.
        """
        out = {}
        if ds is None or not any(w.get(f"w_{k}", 0) > 0
                                 for k in ("ee", "obj_pts", "obj_pts_in_hand",
                                           "feet", "pose", "pen", "hands")):
            return out
        # An `object` term lived here and was removed: an extra L1 on the nine object
        # channels, which is literally the object slice of the diffusion loss with a
        # different denominator. It carried no information the main loss did not already
        # have -- only reweighting. `obj_pts` reaches the same goal through geometry
        # instead, where a rotation error is measured in metres at the object's extremities
        # and so scales with the object: 0.1 of rot6d error moves a floorlamp's end 20 cm
        # and a smallbox's 2, which channel-space L1 cannot distinguish.
        raw, gt = ds.denormalize(x0), ds.denormalize(x_start)
        m = mask[:, :, None]
        n = m.sum().clamp_min(1)

        import pytorch3d.transforms as transforms
        need_fk = (w.get("w_ee", 0) > 0 or w.get("w_obj_pts_in_hand", 0) > 0
                   or w.get("w_feet", 0) > 0 or w.get("w_pose", 0) > 0
                   or ((w.get("w_pen", 0) > 0 or w.get("w_hands", 0) > 0)
                       and obj_hull is not None))
        need_gt_fk = (w.get("w_ee", 0) > 0 or w.get("w_pose", 0) > 0
                      or w.get("w_obj_pts_in_hand", 0) > 0)
        if need_fk:
            fk_pos, fk_rot = self._fk_from_repr(raw)

        if need_gt_fk:
            gt_pos, gt_rot = self._fk_from_repr(gt)

        if w.get("w_ee", 0) > 0:
            # FK of the *predicted* joint angles against *ground-truth* positions, hands
            # and feet only -- CHOIS's `fk_hand_loss + fk_foot_loss`. This is a different
            # Subsumed by `pose`, which does the same thing over all 32 bodies and their
            # orientations. Kept only to be able to reproduce the earlier runs.
            idx = HAND_BODIES + FOOT_BODIES
            d = F.l1_loss(fk_pos[..., idx, :], gt_pos[..., idx, :], reduction="none")
            out["ee"] = (d * m[..., None]).sum() / n / (len(idx) * 3)

        if w.get("w_pose", 0) > 0:
            # Every body's position AND orientation, against ground truth, through FK.
            #
            # `ee` pins four bodies out of thirty-two and only their positions. The leg
            # chain has six degrees of freedom reaching a three-dimensional target, so
            # three dimensions of null space are free, and measurement finds exactly the
            # gradient that predicts: ankle error 0.21 rad where it is pinned, hip 1.33 rad
            # (76 deg) where it is not. Orientation is unconstrained even at the pinned
            # bodies -- the sole tilts 9.9 deg against ground truth's 1.85, because an
            # ankle at the right point may rotate freely about it, and `feet` (a velocity
            # term) is satisfied by a foot that spins in place.
            #
            # FK already returns rotations; the earlier version computed and discarded
            # them. Rotation error is measured on the matrices rather than on 6D or an
            # angle: the geodesic needs an arccos that is numerically sharp near identity,
            # which is where most of these live.
            dp = F.l1_loss(fk_pos, gt_pos, reduction="none")
            out["pose_p"] = (dp * m[..., None]).sum() / n / (fk_pos.shape[-2] * 3)
            dr = F.l1_loss(fk_rot, gt_rot, reduction="none")
            out["pose_r"] = (dr * m[..., None, None]).sum() / n / (fk_rot.shape[-3] * 9)

        if w.get("w_feet", 0) > 0:
            # A planted foot must not move: foot velocity, zeroed wherever ground truth
            # says that sole is not bearing weight, pushed towards zero everywhere else.
            # CHOIS's `loss_feet`, and the only one of its five terms that defends the
            # feet -- which is why it carries the highest weight upstream (1.0, against
            # 0.5 for fk).
            #
            # Note upstream *sets* --loss_w_feet=1 for CoarseNet and never computes it:
            # `use_feet_contact=False` there, so `loss_dict.get("loss_feet", 0)` is 0 and
            # only RefineNet gets the term. We compute it from the start because
            # measurement puts the feet at the top of the defect list -- sliding is
            # 480-908 cm against ground truth's 140 in every configuration measured,
            # geometric losses or not.
            #
            # Gated on the model's OWN predicted labels, not ground truth's.
            #
            # This is the opposite choice from `obj_pts_in_hand` above, and the difference
            # is that stance is a *phase* -- it has to line up in time. Measured, the
            # generated gait agrees with ground truth's stance/swing pattern on only 45% of
            # frames, so a ground-truth gate spends more than half its effort holding still
            # a foot that is mid-swing and letting the actually-planted one slide. It
            # scrambles the gait rather than cleaning it.
            #
            # The obvious worry -- that the model can switch the constraint off by
            # predicting "not planted" everywhere -- does not apply: those four channels are
            # simultaneously supervised against ground truth by the diffusion L1. Checked
            # on the v8 run rather than assumed: ground truth in hu_d04_v7 is planted 48.6%
            # of the time (3.2M foot-frames) and the model predicts 45.2%, so the gate is
            # not being shrunk to dodge the term.
            #
            # An earlier version of this comment said 73.4%, from a dataset two revisions
            # back, and that number is what made the dodge look like the explanation for
            # v8's sliding. It is not -- see `w_feet`'s own docstring for what is.
            fv = fk_pos[:, 1:] - fk_pos[:, :-1]                      # [B,T-1,32,3]
            fv = fv[..., FOOT_FRAME_BODIES, :]                       # [B,T-1,4,3]
            # Clamped: the predicted labels are a continuous regression, not a sigmoid,
            # so they can land outside [0, 1]. Used raw as a multiplicative gate, a
            # negative label would make this term negative and the model could drive the
            # total loss down by predicting ever more negative "not planted" -- a reward
            # for nonsense. Clamping removes that gradient path entirely.
            if w.get("feet_gt_gate"):
                # The other half of the C-vs-D comparison, which was made before the
                # representation dropped to 86 channels and before the object rotation
                # went relative. Both sides of it changed since, so the conclusion it
                # produced -- self-gating wins -- is worth re-deriving rather than
                # inheriting. Costs one GPU and settles it.
                g = gt[:, 1:, R.CONTACT_FEET][..., None]
            else:
                g = raw[:, 1:, R.CONTACT_FEET].clamp(0.0, 1.0)[..., None]   # [B,T-1,4,1]
            mm = m[:, 1:][..., None]
            out["feet"] = (fv.abs() * g * mm).sum() / (g * mm).sum().clamp_min(1) / 3
            out["_stance_frac"] = (raw[:, 1:, R.CONTACT_FEET].clamp(0, 1) * m[:, 1:]).sum() \
                / (m[:, 1:].sum() * 4).clamp_min(1)


        if (w.get("w_pen", 0) > 0 or w.get("w_hands", 0) > 0) and obj_hull is not None:
            # Hand mesh inside the object. Signed distance to the object's convex hull,
            # one-sided, so a hand already outside contributes nothing and only the buried
            # ones are pushed -- the term never drives the hand OFF the surface, which is
            # what the sampling-time version of this traded away when pushed hard.
            #
            # The hull normals arrive with the frame-0 reference rotation folded in
            # (dataset.py), so the predicted relative rotation is all that is needed here.
            #
            # Its ceiling is the data: ground truth is inside on 34.3% of frames and
            # reaches -12.9 cm, because retargeting maps L_Wrist 17.5 cm short of the
            # fingertips. This can stop the model ADDING penetration -- v9d is inside on
            # 62.7% -- it cannot subtract the demonstrations'.
            hl = self.hand_local.to(raw.dtype)
            hw = torch.cat([fk_pos[:, :, b, None, :]
                            + torch.einsum("btij,pj->btpi", fk_rot[:, :, b], hl[k])
                            for k, b in enumerate(HAND_BODIES)], dim=2)      # [B,T,2P,3]
            rel = transforms.rotation_6d_to_matrix(raw[..., R.OBJ_ROT6D])
            loc = torch.einsum("btji,btpj->btpi", rel, hw - raw[..., None, R.OBJ_TRANS])
            n_, d_ = obj_hull[..., :3], obj_hull[..., 3]
            sd = (torch.einsum("btpi,bfi->btpf", loc, n_) + d_[:, None, None, :]).amax(-1)
            # Per-frame DEEPEST point, not the mean over all of them. 96% of the hand's
            # points are outside on a normal grasp, and averaging over them dilutes the
            # term by that factor -- on ground truth the mean reads 4e-4 m against a
            # `pose_r` of 0.29, which no weight rescues without also amplifying its noise.
            # The deepest point is also the quantity the metric reports, so the loss and
            # the measurement are finally the same thing.
            out["pen"] = (torch.relu(-sd).amax(-1, keepdim=True) * m).sum() / m.sum().clamp_min(1)

            if w.get("w_hands", 0) > 0 and hand_mode is not None:
                # Give the switch teeth. Conditioning on a LABEL cannot control behaviour:
                # the model is free to emit "two-handed" while the left hand sits 44.5 cm
                # away, and it did. This is the same trick `pen` uses -- constrain the
                # geometry the label is supposed to describe, not the label.
                #
                # Per hand, the closest its points get to the object; then the nearer and
                # the further of the two. Scored only on frames the nearer hand is
                # actually holding, so it says nothing about the approach or the release.
                P = sd.shape[-1] // 2
                dl, dr = sd[..., :P].amin(-1), sd[..., P:].amin(-1)          # [B,T]
                near = torch.minimum(dl, dr)
                far = torch.maximum(dl, dr)
                hold = (near < 0.02).float() * m[..., 0]
                # one-handed: the far hand must stay clear. two-handed: it must join.
                one_t = torch.relu(0.10 - far)
                two_t = torch.relu(far - 0.02)
                sw = hand_mode[:, None, :]                                    # [B,1,2]
                pen_sw = sw[..., 0] * one_t + sw[..., 1] * two_t
                out["hands"] = (pen_sw * hold).sum() / hold.sum().clamp_min(1)

        if obj_kpts is not None and (w.get("w_obj_pts", 0) > 0
                                     or w.get("w_obj_pts_in_hand", 0) > 0):
            pk = self._object_points(raw, obj_kpts, obj_ref_rot)
            gk = self._object_points(gt, obj_kpts, obj_ref_rot)

            if w.get("w_obj_pts", 0) > 0:
                # Object keypoints in world, predicted vs ground truth. This is what makes
                # rotation error mean something geometric: the same 0.1 of rot6d L1 moves
                # a floorlamp's far end by 20 cm and a smallbox's by 2, and the raw
                # channel loss cannot tell those apart.
                d = F.l1_loss(pk, gk, reduction="none")
                out["obj_pts"] = (d * m[..., None]).sum() / n / (pk.shape[-2] * 3)

            if w.get("w_obj_pts_in_hand", 0) > 0:
                # The same keypoints expressed in each wrist's frame. Once a hand is on
                # the object this is what must stay constant through the carry, so it
                # penalises the grip sliding -- CHOIS's `add_object_in_wrist_loss`, and
                # the same relationship the plan asserts as an assumption
                # ("抓取后物体相对手的姿态固定") rather than something the model is told.
                #
                # Gated by contact, per hand, exactly as upstream does it
                # (`loss_obj_pts_in_hand *= data_dict["contact_labels"][:, :, :2]`).
                # Leaving the gate out is not a small omission: on frames where the object
                # is already on the floor and the hand has left, its in-wrist coordinates
                # are a metre or more, those large values dominate an L1, and the cheapest
                # way to shrink them is to bring the object back towards the hand. Measured
                # on the ungated run, the object sits 24.3 cm closer to the wrist than
                # ground truth over the last third of a clip against 15.9 cm without this
                # loss at all -- it visibly snaps back onto the hand after being put down.
                # Which of the two may this term move? It is a *relative* quantity --
                # `R_wrist^T (p_obj - t_wrist)` -- so its gradient is equal and opposite on
                # the object and on the hand, and by symmetry it is as willing to bring the
                # object to a misplaced hand as the hand to the object. The two are not
                # equally easy, though: the object's pose is three channels the network
                # writes directly, while a wrist moves only through six arm joints and the
                # root, spread by the FK Jacobian and already spoken for by `pose`. The
                # direct path is cheaper, so left free this term drifts towards moving the
                # object -- the same complaint that produced the gate, arriving by a
                # different route.
                #
                # Detaching the object leaves only one direction open: put the hand where
                # the object is. Absolute object placement then belongs entirely to
                # `obj_pts` and the diffusion L1, which is where it was already supervised.
                # Under `full_object` the whole argument above is moot and the term gets
                # simpler than any of its variants: the object is an input, so there is
                # no "which of the two may this term move" to decide -- only the hand can
                # move. Use the GIVEN points on both sides.
                #
                # This is not optional there. Once the diffusion L1 stops scoring the
                # object channels the model's `pk` has no supervision at all, and feeding
                # an unsupervised channel into a geometric loss would train the hand to
                # chase noise.
                if w.get("full_object"):
                    pk_h = gk
                else:
                    pk_h = pk.detach() if w.get("in_hand_detach_object") else pk
                ph = self._in_wrist(pk_h, fk_pos, fk_rot)
                gh = self._in_wrist(gk, gt_pos, gt_rot)
                # Ground truth's own contact labels, not the predicted ones: the target is
                # "hold the grip where the demonstration held it", and gating on a channel
                # the model also produces would let it switch the constraint off.
                if w.get("in_hand_self_gate"):
                    # Gate on what the model believes instead, so the term never pulls on
                    # a hand that has not arrived -- 17% of the gated frames, where the
                    # wrist is 16 cm further from the object than the demonstration's.
                    #
                    # This was unavailable until `grasp` existed. Self-gating a term whose
                    # gate the model also writes is the feet failure, and the way out is
                    # always the same: predict "not holding" and the term is free. `grasp`
                    # is what charges for that now, so the escape costs something for the
                    # first time.
                    #
                    # One leak is left and worth naming rather than discovering later. The
                    # denominator becomes the gate's own mass, so this is a weighted mean
                    # and the model can lower it by claiming contact only where its grip is
                    # already good. Dropping the claim on a bad frame is charged by `grasp`
                    # only while the wrist is inside 15 cm of the object -- and a bad grip usually
                    # means a wrist outside it, so the two failures line up rather than
                    # cancelling. Whether that costs more than the 17% it fixes is what
                    # this run is for.
                    gate = raw[..., R.CONTACT].clamp(0.0, 1.0)[..., None, None]
                else:
                    gate = gt[..., R.CONTACT][..., None, None]      # [B,T,2,1,1]
                d = F.l1_loss(ph, gh, reduction="none") * gate
                out["obj_pts_in_hand"] = (
                    (d * m[..., None, None]).sum()
                    / (gate * m[..., None, None]).sum().clamp_min(1) / (ph.shape[-2] * 3))

                # Diagnostic, not a loss: the share of frames the model claims a hand is
                # holding, against ground truth's ~50%. It read `g` before, which after
                # `grasp` was removed no longer names the hand gate here -- `g` is the
                # FEET gate four blocks up, four channels against this one's two, so the
                # broadcast failed on the first step. Read the hand channels directly.
                out["_contact_frac"] = (raw[..., R.CONTACT].clamp(0, 1) * m).sum() \
                    / (m.sum() * 2).clamp_min(1)
        return out

    def _add_obj_ref(self, cond, ref6d):
        """Append the object's frame-0 orientation to the condition, constant in time.

        Not a prediction: `OBJ_ROT6D` is relative to this, so without it the network would
        be asked to produce a turn with no idea what it is turning from -- and the initial
        orientation is given anyway, both in training and in a task spec at generation
        time. Same placement as the BPS descriptor, beside the waypoints rather than in
        the timestep embedding.
        """
        if ref6d is None:
            return cond
        return torch.cat([cond, ref6d[:, None, :].repeat(1, cond.shape[1], 1)], dim=-1)

    def _add_bps(self, cond, bps):
        """Append the object shape descriptor to the condition channels, constant in time."""
        if self.bps_encoder is None or bps is None:
            return cond
        f = self.bps_encoder(bps)[:, None, :].repeat(1, cond.shape[1], 1)
        return torch.cat([cond, f], dim=-1)

    def _add_hand_mode(self, cond, hm):
        """Append the which-hands switch, constant in time.

        Two channels, one-hot over {one-handed, two-handed}. All-zero is unspecified,
        which needs no extra flag once left/right is gone: with a one-hot there is no
        other meaning for [0, 0], and it is exactly what the dropout produces and what
        the CFG unconditional branch consumes.
        """
        if self.hand_mode_dim == 0 or hm is None:
            return cond
        return torch.cat([cond, hm[:, None, :].repeat(1, cond.shape[1], 1)], dim=-1)

    def _fk_from_repr(self, raw):
        """Every body's world position and rotation, from the root pose and joint angles.

        The representation stores only the root; the other 31 bodies are FK of `q`, exact
        and cheap, so they are computed here rather than carried as 279 channels that
        could never reach the output. Used for both the prediction and the target -- the
        geometric losses compare FK against FK, which is what makes them geometric.
        """
        import pytorch3d.transforms as transforms
        q = torch.atan2(raw[..., R.JOINT_SIN], raw[..., R.JOINT_COS])
        root_rot = transforms.rotation_6d_to_matrix(raw[..., R.ROOT_ROT6D])
        root_quat = transforms.matrix_to_quaternion(root_rot)
        return self.fk(raw[..., R.ROOT_POS], root_quat, q)

    @staticmethod
    def _object_points(raw, kpts, ref_rot=None):
        """Object keypoints carried into world by the object's predicted pose. [B,T,K,3]

        `ref_rot` composes the stored relative rotation back to absolute. Both sides of a
        loss use the same reference, so omitting it would still compare like with like --
        but every one of these points would then sit at the wrong place in the world, and
        anything absolute built on top later (a floor term, a hand-object distance) would
        be silently wrong. Cheaper to be correct here than to remember the caveat.
        """
        import pytorch3d.transforms as transforms
        rot = transforms.rotation_6d_to_matrix(raw[..., R.OBJ_ROT6D])       # [B,T,3,3]
        if ref_rot is not None:
            rot = rot @ ref_rot[:, None]
        return (torch.einsum("btij,bkj->btki", rot, kpts)
                + raw[..., R.OBJ_TRANS][:, :, None, :])

    @staticmethod
    def _in_wrist(kpts_world, body_pos, body_rot):
        """Object keypoints in each wrist frame. [B,T,2,K,3]

        (p - t) @ R, i.e. R^T (p - t), matching manip/utils/model_utils.py's
        `calculate_obj_kpts_in_wrist`.
        """
        wp = body_pos[..., HAND_BODIES, :]                    # [B,T,2,3]
        wr = body_rot[..., HAND_BODIES, :, :]                 # [B,T,2,3,3]
        rel = kpts_world[:, :, None] - wp[..., None, :]       # [B,T,2,K,3]
        return torch.einsum("bthkj,bthjm->bthkm", rel, wr)

    @torch.no_grad()
    def evaluate(self, loader, device, ds, max_batches=20, seed=0,
                 waypoint_every=30, weights=None):
        """Mean loss on a held-out split, with the diffusion draw pinned.

        `forward` samples its own `t` and `noise`, so an unseeded evaluation asks a
        different question every time it runs and the resulting curve is mostly draw
        noise -- which is exactly the curve that has to be read carefully here, since the
        whole point of the held-out split is to tell generalisation from memorisation.
        Seeding makes every evaluation ask the same question; saving and restoring the
        RNG state around it keeps that from perturbing the training stream.
        """
        was_training = self.training
        self.eval()
        cpu_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        torch.manual_seed(seed)

        total, n = 0.0, 0
        for i, batch in enumerate(loader):
            if i >= max_batches:
                break
            x = batch["motion"].to(device)
            m = batch["mask"].to(device)
            # Conditioned exactly as training is, minus the text dropout: an evaluation
            # that quietly ran unconditional would be measuring a different model.
            st = batch["static"].to(device) if "static" in batch else None
            w_ = weights or {}
            # Drop rates are deliberately left at 0 here: with a nonzero rate the mask
            # would depend on the RNG, and the seeding above pins `t` and `noise` but the
            # comparison across checkpoints wants the CONDITIONING fixed too. Evaluation
            # therefore always measures the fully-conditioned case.
            cm = (build_cond_mask(x, m, waypoint_every, st,
                                  w_.get("full_object", False),
                                  w_.get("start_pose", False), 0.0,
                                  w_.get("end_pose", False), 0.0,
                                  w_.get("root_waypoint_every", 0))
                  if self.conditional else None)
            te = batch["text_emb"].to(device) if "text_emb" in batch else None
            bp = batch["bps"].to(device) if "bps" in batch else None
            kp = batch["obj_kpts"].to(device) if "obj_kpts" in batch else None
            rr = batch["obj_ref_rot"].to(device)
            r6 = batch["obj_ref_rot6d"].to(device)
            loss, _ = self(x, m, ds=ds,
                           cond_mask=cm, text_emb=te, text_drop=0.0,
                           obj_kpts=kp, bps=bp, weights=weights,
                           obj_ref_rot=rr, obj_ref_rot6d=r6,
                           hand_mode=(batch["hand_mode"].to(device)
                                      if (weights or {}).get("hand_mode") else None),
                           obj_hull=(batch["obj_hull"].to(device)
                                     if "obj_hull" in batch else None))
            total += loss.item()
            n += 1

        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
        if was_training:
            self.train()
        return total / max(n, 1)

    def sample(self, shape, device, x_known=None, cond_mask=None, text_emb=None,
               guidance=1.0, replace_known=True, bps=None, obj_ref_rot6d=None,
               guide_ds=None, guide_scale=0.0,
               guide_steps=10, guide_weights=None, guide_clip=1.0,
               hand_mode=None, hand_guidance=1.0, replace_mask=None):
        x = torch.randn(shape, device=device)
        mask = torch.ones(shape[0], shape[1], device=device)
        padding_mask = torch.cat([torch.ones(shape[0], 1, device=device), mask], dim=1)[:, None, :]

        if self.conditional and cond_mask is not None:
            if x_known is None:
                raise ValueError("cond_mask given without x_known: there is nothing to "
                                 "condition on. Pass the waypoints/goal as x_known.")
            cond = x_known * (1.0 - cond_mask)
        else:
            cond = x.new_zeros(shape[0], shape[1], 0)
        cond = self._add_bps(cond, bps)
        cond = self._add_obj_ref(cond, obj_ref_rot6d)
        cond = self._add_hand_mode(cond, hand_mode)
        # The unconditional branch for the switch: the same condition with the three
        # hand-mode channels zeroed, which is exactly what 20% of training samples saw.
        # Built once outside the loop -- it does not change with t.
        cond_nh = None
        if hand_guidance != 1.0 and self.hand_mode_dim and hand_mode is not None:
            cond_nh = self._add_hand_mode(
                cond[..., :cond.shape[-1] - self.hand_mode_dim],
                torch.zeros_like(hand_mode))
        lang = (self.clip_encoder(text_emb)
                if self.clip_encoder is not None and text_emb is not None else None)

        guiding = guide_scale > 0 and guide_ds is not None and cond_mask is not None
        last = {}
        for i in reversed(range(self.num_timesteps)):
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)

            # Guidance needs a gradient through the denoiser, so the no_grad that wraps
            # ordinary sampling is applied per-branch rather than to the whole method.
            with torch.enable_grad() if (guiding and i < guide_steps) else torch.no_grad():
                if guiding and i < guide_steps:
                    x = x.detach().requires_grad_(True)
                x_in = (x[..., self.obj_ch:self.gen_hi]
                        if (self.obj_ch or self.ct_ch) else x)
                x0 = self.denoise_fn(x_in, t, cond, language_embedding=lang,
                                     padding_mask=padding_mask)
                if lang is not None and guidance != 1.0:
                    x0_uncond = self.denoise_fn(x_in, t, cond, language_embedding=None,
                                                padding_mask=padding_mask)
                    x0 = x0_uncond + guidance * (x0 - x0_uncond)
                if cond_nh is not None:
                    # Classifier-free guidance on the which-hands switch. Costs one extra
                    # forward per step, so roughly 2x sampling; nothing at training time,
                    # because the dropout that makes the unconditional branch exist was
                    # already there for `--hands auto`.
                    x0_nh = self.denoise_fn(x_in, t, cond_nh, language_embedding=lang,
                                            padding_mask=padding_mask)
                    x0 = x0_nh + hand_guidance * (x0 - x0_nh)
                if self.obj_ch or self.ct_ch:
                    # CFG 的混合在裁剪空间里做完，这里拼回全维：物体拼 x_known 真值
                    # （给定项）；接触拼 0——没有预测可拼，passthrough 语义下 0 =
                    # 未接触，且当前管线没有任何环节读它。x 保持全维让替换/后验
                    # 算术原样工作。
                    if self.obj_ch and x_known is None:
                        raise ValueError("slim_object sampling needs x_known: the object "
                                         "channels have no other source")
                    front = (x_known[..., :self.obj_ch] if self.obj_ch
                             else x0.new_zeros(x0.shape[0], x0.shape[1], 0))
                    x0 = torch.cat(
                        [front, x0,
                         x0.new_zeros(x0.shape[0], x0.shape[1], self.ct_ch)], dim=-1)

                if guiding and i < guide_steps:
                    # Only the last `guide_steps` denoising steps are guided. Early on the
                    # prediction is still mostly noise, so its gradient points nowhere
                    # useful and pulling on it distorts the whole trajectory; CHOIS gates
                    # its own guidance the same way (`i > 0 and i < 10`).
                    _, last = guidance_loss(x0, guide_ds, self.fk, x_known, cond_mask,
                                            **(guide_weights or {}))
                    # Per-term gradients, each normalised to unit norm before weighting.
                    #
                    # A single weighted-sum backward cannot work here: measured on one
                    # clip, `static` produces a gradient of 1.8e-1 on the object channels
                    # while `floor` produces 3.3e-3 on the body channels -- a factor of 55.
                    # Any step large enough to lift the feet out of the ground drives the
                    # object meters off its waypoints, and any step small enough to leave
                    # the object alone does nothing to the feet. Normalising each term
                    # separately makes `guide_scale` mean the same thing for all of them
                    # and makes the weights actually express priority.
                    w = {"floor": 1.0, "way": 0.3, "static": 0.3}
                    w.update({k[2:]: v for k, v in (guide_weights or {}).items()})
                    g = torch.zeros_like(x)
                    for name, term in last.items():
                        if w.get(name, 0.0) == 0.0 or not term.requires_grad:
                            continue
                        gi = torch.autograd.grad(term, x, retain_graph=True,
                                                 allow_unused=True)[0]
                        if gi is None:
                            continue
                        # KNOWN DEAD, left as-is deliberately. `gi.norm()` is the L2 norm
                        # over the whole [B,T,86] tensor, so each entry moves
                        # guide_scale/sqrt(numel) -- 0.0025*guide_scale at B=16, i.e. the
                        # documented 0.02 shifts normalised data by 5e-5 per step. It is
                        # also batch-size dependent: the same value means different things
                        # at --num 4 and --num 16. Measured: sweeping guide_scale 0.003 to
                        # 0.1 with a working constraint term changed nothing until this
                        # line was switched to a per-element rms, after which the same
                        # sweep moved median hand-object penetration from -1.58 to +0.41 cm.
                        #
                        # Not fixed here because guidance is off by default (guide_scale
                        # 0.0) and the one term built on the fix was reverted -- the
                        # penetration guidance in 93ed158, which shaved median penetration
                        # for free but never improved the deepest frames and was judged no
                        # good on the renders. Anyone turning guidance on should switch
                        # this to `gi.pow(2).mean().sqrt()` first, or the knob does nothing.
                        n = gi.norm()
                        if n > 1e-12:
                            g = g - w[name] * gi / n
                    x0 = (x0 + guide_scale * g).detach()
                    x = x.detach()
            x0 = x0.detach()
            if cond_mask is not None and replace_known:
                # Known entries are re-imposed every step rather than only at the end --
                # this is CHOIS's line 782. Letting them drift and fixing them once at the
                # end produces a trajectory whose ending does not match its own goal.
                #
                # This is also what makes the object teleport: the pinned frames are held
                # at their true values while their neighbours are generated freely, so any
                # disagreement between the two shows up as a single-frame jump. Turning it
                # off with replace_known=False measures that disagreement directly -- the
                # distance from the free-running trajectory to the waypoints it was told
                # to pass through.
                #
                # `replace_mask` decouples what is IMPOSED from what was CONDITIONED on.
                # The conditioning pattern must match training (sparse waypoints, or the
                # model is out of distribution), but the imposition may be denser wherever
                # the caller genuinely knows the value on every frame -- nav_walk knows the
                # whole route, not just every 30th sample of it. Densely imposing root xy
                # kills the waypoint snap at its mechanism: the drift a sparse anchor would
                # correct in ONE frame (measured 7-12 cm) never accumulates, because every
                # denoising step corrects every frame by a hair instead.
                rm = cond_mask if replace_mask is None else replace_mask
                x0 = (1.0 - rm) * x_known + rm * x0
            a_t = extract(self.alphas_cumprod, t, x.shape)
            if i > 0:
                a_prev = extract(self.alphas_cumprod, t - 1, x.shape)
                eps = (x - a_t.sqrt() * x0) / (1 - a_t).sqrt()
                x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
            else:
                x = x0
        if last:
            print("  guidance at the final step:  "
                  + "  ".join(f"{k} {v.item() * 100:.2f} cm" for k, v in last.items()))
        return x


WEIGHTS = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-folder", default="./data/g1_omomo")
    ap.add_argument("--exp-name", default="g1_cnet_debug")
    ap.add_argument("--project", default="./experiments")
    ap.add_argument("--window", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--overfit", type=int, default=0,
                    help="train on this many windows only, to check the loss can fall")
    ap.add_argument("--min-lift", type=float, default=0.0,
                    help="keep only windows where the object rises at least this far (m). "
                         "Most OMOMO largebox windows never leave the floor, so an "
                         "overfit run without this learns approaching, not carrying.")
    ap.add_argument("--min-disp", type=float, default=0.0,
                    help="keep only windows where the ROOT travels at least this far in xy "
                         "(m). The navigation counterpart of --min-lift, and needed for the "
                         "same reason: measured over this corpus a window's median net root "
                         "displacement is 0.29 m and only 13%% exceed 1 m, so a navigation "
                         "model trained on all of it spends most of its gradient on standing "
                         "still. 0.5 keeps ~32%% of windows.")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=10000)
    ap.add_argument("--val-every", type=int, default=1000,
                    help="held-out loss every N steps; 0 disables. The held-out subjects "
                         "are chosen in preprocess_omomo.py, and this is the only number "
                         "that separates generalising from memorising -- train loss falls "
                         "either way.")
    ap.add_argument("--conditional", action="store_true",
                    help="condition on object waypoints, the final target pose and CLIP "
                         "text -- the three modifications in section 2.3 of the plan. "
                         "Without it the model is the unconditional baseline.")
    ap.add_argument("--waypoint-every", type=int, default=30,
                    help="give the object's xyz every N frames (50 Hz, so 30 = 0.6 s). "
                         "CHOIS uses fixed frames 29/59/89/119 over its window.")
    ap.add_argument("--use-bps", action="store_true",
                    help="feed the object's BPS shape descriptor into the condition "
                         "channels. Needs a dataset preprocessed with object_geo.p.")
    ap.add_argument("--hand-mode", action="store_true",
                    help="condition on a which-hands switch (left_used, right_used, "
                         "specified), derived from each window's own contact labels. At "
                         "sampling time --hands picks it. Where the corpus shows both "
                         "modes for an object the switch should hold; where it does not "
                         "-- largebox is two-handed in 391 of 391 clips -- it is arguing "
                         "with the prior and probably loses. Measure, do not assume.")
    ap.add_argument("--hand-mode-drop", type=float, default=0.2,
                    help="fraction of samples trained with the switch zeroed, so one "
                         "checkpoint serves both --hands both/left/right and --hands auto")
    ap.add_argument("--loss-w-pen", type=float, default=0.0,
                    help="hand-into-object penetration, one-sided, against the object's "
                         "convex hull. Ceiling is the data: ground truth is inside on "
                         "34.3%% of frames, so this can stop the model adding penetration "
                         "(62.7%%), not remove the demonstrations'.")
    ap.add_argument("--start-pose", action="store_true",
                    help="give frame 0's robot pose (root + joints) instead of generating "
                         "it, so a task can say what the robot is standing in. Must be "
                         "trained in -- imposing it only at sampling makes frames 0 and 1 "
                         "differ by 46-61 degrees.")
    ap.add_argument("--start-pose-drop", type=float, default=0.2,
                    help="fraction of samples trained without the start pose, so one "
                         "checkpoint serves both modes")
    ap.add_argument("--end-pose", action="store_true",
                    help="give the LAST valid frame's robot pose -- the keyframe the "
                         "motion has to arrive in. With --start-pose this pins both ends, "
                         "which is what makes chained windows seamless: window N's end "
                         "pose is window N+1's start pose, identical by construction "
                         "rather than smoothed. Must be trained in for the same reason "
                         "--start-pose must be; see that flag.")
    ap.add_argument("--end-pose-drop", type=float, default=0.2,
                    help="fraction of samples trained without the end pose. Not optional "
                         "in practice: the final window of a route has no keyframe to hit, "
                         "and a checkpoint that never saw the endpoint missing cannot "
                         "produce one.")
    ap.add_argument("--root-waypoint-every", type=int, default=None,
                    help="give the ROBOT root's position and heading every N frames "
                         "(0 = off). This is the navigation route, as against "
                         "--waypoint-every which is the object's. Heading is included "
                         "deliberately: hitting every position while facing the wrong way "
                         "satisfies the coordinates and fails the route. Default is None "
                         "so --nav can tell 'not given' (-> 30) from an explicit 0: an "
                         "endpoints-only model deliberately has NO route anchors, which "
                         "removes the mid-window snap those anchors cause -- every hard "
                         "replacement corrects the drift since the last anchor, measured "
                         "12 cm in one frame on nav_v3's walk samples.")
    ap.add_argument("--nav", action="store_true",
                    help="navigation preset: --conditional --full-object --start-pose "
                         "--end-pose --root-waypoint-every 30, and the object/hand "
                         "geometric terms off. Trains the model to walk from a given pose "
                         "to a given pose along a given route.")
    ap.add_argument("--loss-w-hands", type=float, default=0.0,
                    help="tie the which-hands switch to the actual hand geometry: with "
                         "the switch on one-handed the far hand must stay 10 cm clear, "
                         "with it on two-handed the far hand must come within 2 cm, both "
                         "scored only while the near hand is holding. Conditioning on the "
                         "label alone does not control behaviour -- the model will emit "
                         "\"two-handed\" with one hand half a metre away.")
    ap.add_argument("--slim-object", action="store_true",
                    help="去噪器不再进出物体 9 通道（86->77），出口拼回给定真值；"
                         "只配 --full-object：物体逐帧给定时那 9 维才是死输出。")
    ap.add_argument("--no-contact", action="store_true",
                    help="接触 6 通道消融：去噪器不读不写腕/脚接触，训练拼回 GT、"
                         "采样拼 0。feet/in-hand 损失不受影响（门控读 GT 标签）。")
    ap.add_argument("--full-object", action="store_true",
                    help="give the object's pose on every valid frame and predict the "
                         "robot alone, instead of conditioning on sparse waypoints. Use "
                         "when the object trajectory is an input -- a planner or a "
                         "demonstration supplies it -- rather than something to invent. "
                         "Frees the fifth of the objective that was supervising channels "
                         "inference overwrites, and removes the anchor seam that shows up "
                         "as the object flickering. Implies --loss-w-obj-pts 0.")
    ap.add_argument("--object-static", action="store_true",
                    help="give the object's position on frames where neither hand touches "
                         "it and it is not moving, instead of generating them "
                         "(CHOIS --add_object_static). Covers ~20% of frames.")
    ap.add_argument("--loss-w-ee", type=float, default=0.0,
                    help="FK of the predicted joint angles vs GROUND-TRUTH hand and foot "
                         "positions. A strict subset of --loss-w-pose; kept only to "
                         "predicted positions and the predicted angles to agree with each "
                         "other; both can be self-consistent and both wrong.")
    ap.add_argument("--loss-w-pose", type=float, default=0.0,
                    help="every body's FK position and orientation against ground truth. "
                         "Subsumes --loss-w-ee (4 bodies, position only) and "
                         "the four-body position-only --loss-w-ee, which it implies. "
                         "ground truth everywhere. Aimed at the hip's 1.33 rad error and "
                         "the sole's 9.9 deg tilt, neither of which any position-only term "
                         "on four bodies can see.")
    ap.add_argument("--loss-w-feet", type=float, default=0.0,
                    help="foot velocity where ground truth says the sole is planted. The "
                         "only term that defends the feet; upstream weights it 1.0, the "
                         "highest of the five, and then never computes it for CoarseNet.")
    ap.add_argument("--loss-w-obj-pts", type=float, default=0.0,
                    help="object keypoints in world, predicted pose vs ground truth. Turns "
                         "rotation error into a geometric quantity: the same rot6d error "
                         "moves a floorlamp's end 10x further than a smallbox's.")
    ap.add_argument("--loss-w-obj-pts-in-hand", type=float, default=0.0,
                    help="the same keypoints in each wrist frame -- penalises the grip "
                         "sliding once a hand is on the object")
    ap.add_argument("--feet-gt-gate", action="store_true",
                    help="gate the feet term on ground truth's stance labels instead of "
                         "the model's own -- the C-vs-D question, re-asked at 86 dims")
    ap.add_argument("--in-hand-self-gate", action="store_true",
                    help="gate obj_pts_in_hand on the model's own contact prediction "
                         "rather than ground truth's. NOTE: this was only safe while "
                         "--loss-w-grasp existed. Self-gating a term whose gate the model "
                         "also writes has one escape -- predict 'not holding' and the term "
                         "is free -- and grasp was what charged for it. With grasp removed "
                         "the escape is free again.")
    ap.add_argument("--in-hand-detach-object", action="store_true",
                    help="let the in-wrist term move only the hand, never the object: "
                         "block its gradient into the object channels")
    ap.add_argument("--text-drop", type=float, default=0.1,
                    help="probability of dropping the text embedding during training, so "
                         "classifier-free guidance has an unconditional branch to use")
    ap.add_argument("--val-batches", type=int, default=20,
                    help="batches per evaluation (pinned draw, so this bounds cost "
                         "rather than accuracy)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if args.nav:
        # A preset rather than a separate script. The representation, the dataset, the
        # statistics and the network are the same object -- what makes this "navigation"
        # is entirely which entries the mask hands over. Sharing them is not tidiness:
        # it means the walk's last frame is already in exactly the format the grasp
        # model's --start-pose condition consumes, so the handoff needs no conversion
        # and cannot drift between the two.
        args.conditional = True
        args.full_object = True
        args.start_pose = True
        args.end_pose = True
        if args.root_waypoint_every is None:
            args.root_waypoint_every = 30
        # Every remaining geometric term is about an object in a hand. Navigation is the
        # part of the task where there is no object in a hand.
        args.loss_w_obj_pts = 0.0
        args.loss_w_obj_pts_in_hand = 0.0
        args.loss_w_pen = 0.0
        args.loss_w_hands = 0.0
        args.hand_mode = False

    # None was only there so --nav could tell "unset" from an explicit 0; past this
    # point everything downstream wants an int.
    args.root_waypoint_every = args.root_waypoint_every or 0

    if args.end_pose and not args.conditional:
        raise SystemExit("--end-pose without --conditional: the mask is only built for a "
                         "conditional model, so the keyframe would be silently ignored.")
    if args.root_waypoint_every and not args.conditional:
        raise SystemExit("--root-waypoint-every without --conditional: same as above.")

    ds = G1ObjectTrajDataset(True, args.data_folder, window=args.window)

    if args.min_lift > 0:
        keep = []
        for idx, start, end in ds.windows:
            z = ds.data_dict[idx]["qpos"][start:end, 38]  # object height
            if z.max() - z.min() >= args.min_lift:
                keep.append((idx, start, end))
        print(f"lift filter >= {args.min_lift} m: {len(keep)}/{len(ds.windows)} windows kept")
        ds.windows = keep

    if args.min_disp > 0:
        keep = []
        for idx, start, end in ds.windows:
            xy = ds.data_dict[idx]["qpos"][start:end, :2]
            if float(np.linalg.norm(xy[-1] - xy[0])) >= args.min_disp:
                keep.append((idx, start, end))
        print(f"displacement filter >= {args.min_disp} m: "
              f"{len(keep)}/{len(ds.windows)} windows kept")
        if not keep:
            raise SystemExit(f"--min-disp {args.min_disp} kept nothing; the 90th percentile "
                             "of this corpus is about 1.1 m")
        ds.windows = keep

    if args.overfit:
        ds_train = Subset(ds, list(range(min(args.overfit, len(ds)))))
        print(f"OVERFIT MODE: {len(ds_train)} windows")
    else:
        ds_train = ds
        print(f"{len(ds_train)} windows over {len(ds.data_dict)} sequences")

    loader = DataLoader(
        ds_train,
        batch_size=min(args.batch_size, len(ds_train)),
        shuffle=True,
        num_workers=0 if args.overfit else 4,
        drop_last=len(ds_train) >= args.batch_size,
        persistent_workers=not args.overfit,
    )

    # Held-out split. It reads the same statistics file, which is computed over the
    # training windows only -- normalising the test split by its own statistics would
    # leak it. `--overfit` deliberately skips this: the point of that mode is to watch a
    # handful of windows be memorised, so a held-out number is meaningless there.
    val_loader = None
    if args.val_every > 0 and not args.overfit:
        ds_val = G1ObjectTrajDataset(False, args.data_folder, window=args.window,
                                     stats=ds.stats)
        if args.min_disp > 0:
            # The same filter as training. Leaving it off would make the held-out number
            # mostly a measurement of standing-still windows the model no longer trains
            # on -- and it would not be comparable to a run WITH the filter either way,
            # so the honest thing is to state that the two are different sets rather than
            # to pretend one number spans both. Compare runs on the glide ratio instead.
            ds_val.windows = [
                w for w in ds_val.windows
                if float(np.linalg.norm(ds_val.data_dict[w[0]]["qpos"][w[1]:w[2], :2][-1]
                                        - ds_val.data_dict[w[0]]["qpos"][w[1]:w[2], :2][0]))
                >= args.min_disp]
        val_loader = DataLoader(ds_val, batch_size=args.batch_size, shuffle=False,
                                num_workers=2, drop_last=False, persistent_workers=True)
        print(f"held-out: {len(ds_val)} windows over {len(ds_val.data_dict)} sequences"
              + (f"   (displacement >= {args.min_disp} m)" if args.min_disp > 0 else ""))

    WEIGHTS.update(w_ee=args.loss_w_ee,
                   w_feet=args.loss_w_feet, w_pose=args.loss_w_pose,
                   w_obj_pts=args.loss_w_obj_pts,
                   w_obj_pts_in_hand=args.loss_w_obj_pts_in_hand,
                   in_hand_self_gate=args.in_hand_self_gate,
                   feet_gt_gate=args.feet_gt_gate,
                   in_hand_detach_object=args.in_hand_detach_object,
                   full_object=args.full_object,
                   start_pose=args.start_pose,
                   end_pose=args.end_pose,
                   root_waypoint_every=args.root_waypoint_every,
                   w_pen=args.loss_w_pen,
                   w_hands=args.loss_w_hands,
                   hand_mode=args.hand_mode)
    bps_dim = ds.bps_dim if (args.use_bps and ds.has_geo) else 0
    if args.use_bps and not ds.has_geo:
        raise SystemExit(
            f"--use-bps but {args.data_folder} has no object_geo.p. Re-run "
            "preprocess_omomo.py to build the shape descriptors.")
    if args.slim_object and not args.full_object:
        raise SystemExit(
            "--slim-object without --full-object. Under the waypoint mask the object "
            "IS the model's job between anchors; cutting those channels would amputate "
            "the task, not dead weight. Pass --full-object, or drop --slim-object.")
    if args.full_object and args.loss_w_obj_pts > 0:
        raise SystemExit(
            "--full-object with --loss-w-obj-pts > 0. That term compares the predicted "
            "object keypoints against ground truth's, and under --full-object the object "
            "is handed to the model on every frame and overwritten at every denoising "
            "step -- so the term supervises a channel nothing reads. Pass 0.")
    if args.full_object and args.object_static:
        raise SystemExit(
            "--full-object already gives the object's pose on every frame; "
            "--object-static is a subset of that and would do nothing.")
    if args.object_static and not ds.has_static:
        raise SystemExit(
            f"--object-static but {args.data_folder} records have no `static` field. "
            "Re-run preprocess_omomo.py.")
    model = G1CoarseNet(max_timesteps=args.window + 1,
                        conditional=args.conditional, bps_dim=bps_dim,
                        hand_mode_dim=2 if args.hand_mode else 0,
                        slim_object=args.slim_object,
                        no_contact=args.no_contact).to(args.device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model {n_params / 1e6:.1f}M params   repr_dim {R.REPR_DIM}   window {args.window}"
          f"   {'CONDITIONAL' if args.conditional else 'unconditional'}")
    if args.conditional:
        has_text = ds.has_text if hasattr(ds, "has_text") else False
        if args.nav or args.end_pose or args.root_waypoint_every:
            print(f"  NAV: root pos+heading every {args.root_waypoint_every or 'never'} "
                  f"frames; start pose {'given' if args.start_pose else 'free'} "
                  f"(drop {args.start_pose_drop}); end pose "
                  f"{'given' if args.end_pose else 'free'} (drop {args.end_pose_drop})")
        else:
            print(f"  waypoints every {args.waypoint_every} frames (object xyz), "
                  f"initial + final object pose (xyz + rot6d)")
        print(f"  text: {'CLIP 512-D, drop ' + str(args.text_drop) if has_text else 'NONE'}")
        print(f"  bps: {bps_dim or 'off'}   object_static: {args.object_static}")
        act = {k: v for k, v in WEIGHTS.items() if v}
        print(f"  extra losses: {act or 'none'}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    out_dir = os.path.join(args.project, args.exp_name)
    os.makedirs(os.path.join(out_dir, "weights"), exist_ok=True)

    step, t0, run = 0, time.time(), []
    it = iter(loader)
    while step < args.steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)

        x = batch["motion"].to(args.device)
        mask = batch["mask"].to(args.device)
        static = batch["static"].to(args.device) if (
            "static" in batch and args.object_static) else None
        cond_mask = (build_cond_mask(x, mask, args.waypoint_every, static,
                                     args.full_object, args.start_pose,
                                     args.start_pose_drop, args.end_pose,
                                     args.end_pose_drop, args.root_waypoint_every)
                     if args.conditional else None)
        text_emb = batch["text_emb"].to(args.device) if "text_emb" in batch else None
        bps = batch["bps"].to(args.device) if ("bps" in batch and args.use_bps) else None
        obj_kpts = batch["obj_kpts"].to(args.device) if "obj_kpts" in batch else None
        obj_ref = batch["obj_ref_rot"].to(args.device)
        obj_ref6 = batch["obj_ref_rot6d"].to(args.device)

        loss, parts = model(x, mask, ds=ds,
                            cond_mask=cond_mask, text_emb=text_emb,
                            text_drop=args.text_drop, obj_kpts=obj_kpts, bps=bps,
                            weights=WEIGHTS, obj_ref_rot=obj_ref, obj_ref_rot6d=obj_ref6,
                            hand_mode=(batch["hand_mode"].to(args.device)
                                       if args.hand_mode else None),
                            hand_mode_drop=args.hand_mode_drop,
                            obj_hull=(batch["obj_hull"].to(args.device)
                                      if args.loss_w_pen > 0 and "obj_hull" in batch else None))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        run.append(loss.item())
        step += 1
        if step % args.log_every == 0:
            # `grasp` reaching zero is ambiguous: either the claims became true, or the
            # model stopped claiming. Only the second is a failure, and it is the exact
            # escape the feet term took, so print the thing that tells them apart rather
            # than reading it off a sample half an hour later.
            sf = parts.pop("_stance_frac", None)
            cf = parts.pop("_contact_frac", None)
            extra = "  ".join(f"{k} {v.item():.4f}" for k, v in parts.items())
            if cf is not None:
                extra += f"  [contact {cf.item():.2f}]"
            if sf is not None:
                extra += f"  [stance {sf.item():.2f}]"
            # flush: stdout is block-buffered when redirected to a file, so without this a
            # backgrounded run looks silent for its whole duration even though it is fine.
            print(f"step {step:7d}   loss {sum(run) / len(run):.5f}   {extra}   "
                  f"{(time.time() - t0) / step * 1000:.0f} ms/step", flush=True)
            run = []
        if val_loader is not None and step % args.val_every == 0:
            v = model.evaluate(val_loader, args.device, ds,
                               max_batches=args.val_batches,
                               waypoint_every=args.waypoint_every, weights=WEIGHTS)
            print(f"step {step:7d}   HELD-OUT {v:.5f}", flush=True)
        if step % args.save_every == 0 or step == args.steps:
            p = os.path.join(out_dir, "weights", f"model-{step}.pt")
            torch.save({"step": step, "model": model.state_dict(), "args": vars(args)}, p)
            print(f"  saved {p}", flush=True)

    print(f"\ndone in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
