"""原地单手 pick-and-place，纯 IK，不用扩散模型。

用户的问题原话：原地、单手、小长方体、A→B，只要两件事——手掌抓握朝向正确、
手跟着物体走。这两件都是硬约束，是 IK 的主场：diffusion 挣的是分布（多样性、
文本、跨物体泛化），这里全用不上。脚本驱动替换掉演示驱动之后，问题只剩
每帧一个带正则的最小二乘。

"抓握朝向正确"在这套数据里有经验定义，不用猜：在 t1 语料 2594 个最近接近帧上
量得，物体中心位于 right_hand_contact 局部系的 [0, +0.26, -0.96] 方向、12.5 cm 处
——手指轴(-z)指向物体、物心略偏掌侧(+y)。手的接触判定本来就是围绕这个 frame 的
10 cm 球面（robots.py），所以复现这个几何 = 复现语料里"在抓"的样子。左手样本少
（415 帧）且方向就是右手的 y 镜像，直接镜像使用。

hand_contact 不在 FK 的 BODY_NAMES 里（它是固定体）：它等于 wrist_roll_link 沿
自身 -z 平移 5.8 cm，从 MJCF 里量出（body_pos [0,0,-0.058]、单位四元数），
作为常量补在 FK 之后。

每帧的目标位形靠 Adam 解，前一帧热启动。脚被钉住是【约束】不是希望——两个
ankle_roll 的位置和朝向直接罚到站立标称值上，所以滑行比按构造为 0。

    python pipeline/ik_pnp.py --out /tmp/ik_pnp.npz
    python scripts/render_traj.py --npz /tmp/ik_pnp.npz --object cubemedium \
        --view body --foot-markers --out ik_pnp.mp4
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "hoifhli_release"))

from manip.coarsenet import repr as R                       # noqa: E402
from manip.coarsenet.fk import BODY_NAMES, NUM_JOINTS, ForwardKinematics  # noqa: E402
from manip.coarsenet.paths import URDF                      # noqa: E402
from manip.coarsenet.repr import fold_to_joint_range        # noqa: E402
from manip.coarsenet.robots import SPEC                     # noqa: E402

# 物心在手局部系的方向（见文件头的测量）。左手 = 右手 y 镜像。
V_LOCAL = {"right": np.array([0.0, 0.26, -0.96]),
           "left": np.array([0.0, -0.26, -0.96])}
# frame 到物体【表面】的间隙：12.5 cm 物心距 - GRAB 物体 ~4 cm 半径。
CLEARANCE = 0.085
HAND_CONTACT_OFF = torch.tensor([0.0, 0.0, -0.058])   # wrist_roll -> hand_contact
SOLE_BELOW_ANKLE = 0.065      # 脚底在 ankle_roll 原点下方多少（train_coarsenet 同一数）


def minjerk(t):
    return 10 * t**3 - 15 * t**4 + 6 * t**5


def slerp_R(Ra, Rb, w):
    """两旋转矩阵间插值，走四元数。w: 标量或 [T]。"""
    import pytorch3d.transforms as tf
    qa = tf.matrix_to_quaternion(torch.as_tensor(Ra)[None].float())
    qb = tf.matrix_to_quaternion(torch.as_tensor(Rb)[None].float())
    if float(torch.sum(qa * qb)) < 0:
        qb = -qb
    w = torch.as_tensor(w).reshape(-1, 1).float()
    q = torch.nn.functional.normalize(qa * (1 - w) + qb * w, dim=-1)   # nlerp 足够，角差 < 90°
    return tf.quaternion_to_matrix(q).numpy()


def grasp_frame(obj_c, robot_xy, side, grip_pitch=0.0):
    """手在抓握时刻的目标位姿：从侧面握住竖直的握把。

    手局部系的解剖学（从零位姿和抓握数据反推）：-z = 指轴，+y = 右手掌心法线
    （左手是 -y，网格镜像）。第一版把 y 轴取成了世界上方 —— 掌心朝天，兜底捞。

    接近方向【不】取机器人到物体的连线，固定取机器人正前方(+x)。第二版取了
    连线，物体在右前方 45° 时掌心就得斜 45° 朝前左，右肩 roll 得内滚越过它
    +5° 的限位、腕 roll 顶死 -90°，B 点误差 68 mm —— 那是硬件工作空间说不行。
    这台机器人零 roll 时右掌天然朝左(+y)：让手臂从握把右侧向前伸、掌心朝左
    环住它，肩 roll 全程 ~0，这才是它的"从侧面握住"。代价是物体必须放在
    同侧手臂前方的走廊里，A/B 的缺省值就是按这条走廊给的。
    """
    up = np.array([0.0, 0.0, 1.0])
    a = np.array([1.0, 0.0, 0.0])                     # 机器人正前方，与物体方位无关
    z_h = -a                                          # -z（指轴）指向前方的握把
    y_h = np.cross(up, a) if side == "right" else np.cross(a, up)   # 掌心朝对侧
    x_h = np.cross(y_h, z_h)                          # 右手拇指侧朝上
    Rh = np.stack([x_h, y_h, z_h], axis=1)
    # 绕掌心法线下倾：手臂前伸时前臂本来就是斜向下的，逼手指水平就得用肩 roll
    # 去凑，而右肩 roll 只有 5° 内收余量 —— 上一版它全程贴死在限位上，B 点残差
    # 36 mm 就是这么来的。人抓低处握把手指也是斜下搭的。掌心仍然水平朝侧面，
    # "侧握"不受影响。
    th = np.deg2rad(grip_pitch)
    Ry = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    return Rh @ Ry


def hand_pos_for(obj_c, Rh, half_along, side):
    """物心应落在手局部系 V_LOCAL 方向、(半宽+间隙) 距离处 => 反解手的位置。"""
    v = V_LOCAL[side] / np.linalg.norm(V_LOCAL[side])
    d = half_along + CLEARANCE
    return obj_c - Rh @ (v * d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", default="handlebar",
                    help="handlebar 是为这个任务造的 4x4x16 cm 竖直握把长方体；"
                         "cubesmall/cubemedium/smallbox 也能用，半宽自动读")
    ap.add_argument("--half-extents", default=None,
                    help="逗号分隔的半宽 hx,hy,hz（米）。缺省从 MJCF 的 mesh 读")
    ap.add_argument("--a", default="0.35,-0.30,0.95", help="A 点，物体中心，世界系。"
                    "只动手臂时可达域就是臂展球面，缺省贴着舒适区中部")
    ap.add_argument("--b", default="0.35,-0.05,0.95", help="B 点")
    ap.add_argument("--hand", default="right", choices=("left", "right"))
    ap.add_argument("--lift", type=float, default=0.12)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--durations", default="0.4,1.2,0.3,0.5,1.2,0.5,1.0",
                    help="settle,reach,dwell,lift,move,lower,retract 秒")
    ap.add_argument("--grip-pitch", type=float, default=25.0,
                    help="抓握帧绕掌心法线的下倾角（度）。0 = 手指水平")
    ap.add_argument("--yaw-deg", type=float, default=25.0,
                    help="移动段物体绕竖直轴的转动幅度（度），sin^2 鼓包：转过去再转回来")
    ap.add_argument("--tilt-deg", type=float, default=30.0,
                    help="移动段物体绕接近轴(+x)的侧倾幅度（度），同样是鼓包")
    ap.add_argument("--iters0", type=int, default=400)
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    A = np.array([float(v) for v in args.a.split(",")])
    B = np.array([float(v) for v in args.b.split(",")])
    if args.half_extents:
        he = np.array([float(v) for v in args.half_extents.split(",")])
    else:
        import mujoco
        pkg = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "holosoma/src/holosoma_retargeting/holosoma_retargeting")
        m = mujoco.MjModel.from_xml_path(
            os.path.join(pkg, f"models/hu_d04/hu_d04_31dof_w_{args.object}.xml"))
        mid = m.nmesh - 1                      # 物体的 mesh 排在机器人之后
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        he = (v.max(0) - v.min(0)) / 2.0
        print(f"{args.object} 半宽 {np.round(he, 3)} m（从 mesh 读出）")

    fk = ForwardKinematics(URDF, body_names=BODY_NAMES)
    i_wrist = BODY_NAMES.index(f"{args.hand}_wrist_roll_link")
    i_ankles = [BODY_NAMES.index("left_ankle_roll_link"),
                BODY_NAMES.index("right_ankle_roll_link")]

    # ---- 时间轴与物体轨迹 ----
    durs = [float(v) for v in args.durations.split(",")]
    Ts = [max(int(round(d * args.fps)), 2) for d in durs]
    T = sum(Ts)
    t0 = np.cumsum([0] + Ts)   # 每段起点
    obj = np.repeat(A[None], T, 0)
    s_lift, e_lift = t0[3], t0[4]
    s_move, e_move = t0[4], t0[5]
    s_low, e_low = t0[5], t0[6]
    w = minjerk(np.linspace(0, 1, e_lift - s_lift))
    obj[s_lift:e_lift, 2] = A[2] + w * args.lift
    w = minjerk(np.linspace(0, 1, e_move - s_move))[:, None]
    obj[s_move:e_move, :2] = A[None, :2] * (1 - w) + B[None, :2] * w
    obj[s_move:e_move, 2] = A[2] + args.lift
    w = minjerk(np.linspace(0, 1, e_low - s_low))
    obj[s_low:e_low, :2] = B[:2]
    obj[s_low:e_low, 2] = (A[2] + args.lift) * (1 - w) + B[2] * w
    obj[e_low:] = B

    # 物体姿态：静止段单位阵；移动段绕 z（偏航）和绕 x（侧倾）各一个 sin^2 鼓包
    # ——峰值在半程，进出都是零角零角速度，所以起吊和放下时姿态回到原样，
    # 转动只发生在空中。手随它刚性走，这正是要验证的"规律"。
    Robj = np.repeat(np.eye(3)[None], T, 0)
    prof = np.sin(np.pi * np.linspace(0, 1, e_move - s_move)) ** 2
    yaw = np.deg2rad(args.yaw_deg) * prof
    tilt = np.deg2rad(args.tilt_deg) * prof
    cz, sz = np.cos(yaw), np.sin(yaw)
    cx, sx = np.cos(tilt), np.sin(tilt)
    for k, t in enumerate(range(s_move, e_move)):
        Rz = np.array([[cz[k], -sz[k], 0], [sz[k], cz[k], 0], [0, 0, 1]])
        Rx = np.array([[1, 0, 0], [0, cx[k], -sx[k]], [0, sx[k], cx[k]]])
        Robj[t] = Rz @ Rx

    # ---- 关节限位（标定和逐帧都要用）----
    lim = torch.tensor(SPEC["joint_range_deg"], dtype=torch.float32).deg2rad()
    lo, hi = lim[:, 0], lim[:, 1]

    # ---- 第 0 步：解一个站立标称位形，不猜任何高度 ----
    # 第一版把标称取成 FK 零位姿（直腿），而这台机器人直腿比屈膝站立高 17 cm，
    # 于是脚的钉点沉到地下 17 cm，IK 忠实地把脚按在了那里（sole_z_min -17.13）。
    # 教训与 traj_metrics 的 SOLE_BELOW_ANKLE 注释同源：frame 不是表面，零位姿
    # 不是站姿。这里改成让 IK 自己解：脚底贴地、root 直立在 0.86 附近、姿态尽量
    # 小 —— 解出来的就是屈膝站姿，之后一切钉点、正则中心都从它来。
    import pytorch3d.transforms as tf
    with torch.no_grad():
        pos_z, _ = fk(torch.zeros(1, 3), torch.tensor([[1.0, 0, 0, 0]]),
                      torch.zeros(1, NUM_JOINTS))
        stance_xy = pos_z[0, i_ankles, :2]          # 零位姿的左右脚间距是对的，高度不对
    feet_p_pin = torch.cat([stance_xy, torch.full((2, 1), SOLE_BELOW_ANKLE)], dim=1)
    feet_R_pin = torch.eye(3).expand(2, 3, 3)

    q = torch.zeros(NUM_JOINTS, requires_grad=True)
    rp = torch.tensor([0.0, 0.0, 0.86], requires_grad=True)
    r6 = tf.matrix_to_rotation_6d(torch.eye(3)[None])[0].clone().requires_grad_(True)
    opt = torch.optim.Adam([q, rp, r6], lr=0.05)
    for _ in range(600):
        opt.zero_grad()
        Rr = tf.rotation_6d_to_matrix(r6[None])[0]
        pos, rot = fk(rp[None], tf.matrix_to_quaternion(Rr[None]), q[None])
        loss = (400 * (pos[0, i_ankles] - feet_p_pin).pow(2).sum()
                + 8 * (rot[0, i_ankles] - feet_R_pin).pow(2).sum()
                + 3 * rp[:2].pow(2).sum() + 0.5 * (rp[2] - 0.86).pow(2)
                + 3 * (Rr - torch.eye(3)).pow(2).sum()
                + 0.05 * q.pow(2).sum()
                + 200 * (torch.relu(q - hi) + torch.relu(lo - q)).pow(2).sum())
        loss.backward()
        opt.step()
    with torch.no_grad():
        q_nom = fold_to_joint_range(q.detach().clone())
        root_R_nom = tf.rotation_6d_to_matrix(r6[None])[0].detach()
        root_p_nom = rp.detach().clone()
        pos_n, rot_n = fk(root_p_nom[None], tf.matrix_to_quaternion(root_R_nom[None]),
                          q_nom[None])
        feet_p_nom = pos_n[0, i_ankles].clone()      # 标定后的真实钉点（脚底在地上）
        feet_R_nom = rot_n[0, i_ankles].clone()
        hand_p_nom = (pos_n[0, i_wrist] + rot_n[0, i_wrist] @ HAND_CONTACT_OFF)
        hand_R_nom = rot_n[0, i_wrist]
        sole = float(feet_p_nom[:, 2].min()) - SOLE_BELOW_ANKLE
        print(f"站立标定: root z {float(root_p_nom[2]):.3f} m, 膝 "
              f"{float(torch.rad2deg(q_nom[3])):.1f}/{float(torch.rad2deg(q_nom[9])):.1f}°, "
              f"脚底 z {sole*100:+.2f} cm")

    # ---- 手的目标轨迹 ----
    Rg = grasp_frame(A, np.zeros(2), args.hand, args.grip_pitch)
    half_along = float(np.abs(he @ np.abs(Rg[:, 2])))   # 沿指向的半宽
    tgt_R = np.repeat(Rg[None], T, 0)
    tgt_p = np.zeros((T, 3))
    hold = np.zeros(T, bool)
    pg_A = hand_pos_for(A, Rg, half_along, args.hand)          # A 处抓握
    pre_A = pg_A + Rg[:, 2] * 0.08                             # 沿 +z（背离物体）退 8 cm
    s, e = t0[1], t0[2]                                        # reach
    k = e - s
    k1 = int(k * 0.6)
    w = minjerk(np.linspace(0, 1, k1))[:, None]
    tgt_p[s:s + k1] = hand_p_nom.numpy()[None] * (1 - w) + pre_A[None] * w
    tgt_R[s:s + k1] = slerp_R(hand_R_nom.numpy(), Rg, minjerk(np.linspace(0, 1, k1)))
    w = minjerk(np.linspace(0, 1, k - k1))[:, None]
    tgt_p[s + k1:e] = pre_A[None] * (1 - w) + pg_A[None] * w
    hold[t0[2]:t0[6]] = True                                   # dwell..lower 结束
    # 抓住后与物体刚性 —— 位置【和姿态】都跟。物体在 A 处姿态是单位阵，所以
    # 物体系下的手偏移就是世界系差；此后 T_hand(t) = T_obj(t) ∘ T_off。
    p_off = pg_A - A
    for t in range(t0[2], t0[6]):
        tgt_p[t] = obj[t] + Robj[t] @ p_off
        tgt_R[t] = Robj[t] @ Rg
    s, e = t0[6], T                                            # retract
    # t0[6]-1 而不是 t0[6]：hold 循环写到 t0[6]-1 为止，t0[6] 这一格还是 np.zeros
    # ——第一版从这里读起点，把撤手目标插向了世界原点，机器人被拉进地里 4.7 cm。
    pg_B = tgt_p[t0[6] - 1].copy()
    pre_B = pg_B + Rg[:, 2] * 0.10
    k = e - s
    k1 = int(k * 0.4)
    w = minjerk(np.linspace(0, 1, k1))[:, None]
    tgt_p[s:s + k1] = pg_B[None] * (1 - w) + pre_B[None] * w
    tgt_R[s:s + k1] = Rg
    w = minjerk(np.linspace(0, 1, k - k1))[:, None]
    tgt_p[s + k1:e] = pre_B[None] * (1 - w) + hand_p_nom.numpy()[None] * w
    tgt_R[s + k1:e] = slerp_R(Rg, hand_R_nom.numpy(), minjerk(np.linspace(0, 1, k - k1)))
    tgt_p[:t0[1]] = hand_p_nom.numpy()
    tgt_R[:t0[1]] = hand_R_nom.numpy()

    # ---- 逐帧求解：只有这只手臂的 7 个关节是变量 ----
    # 其余一切 —— root、双腿、腰、头、另一只手臂 —— 冻结在标定站姿上。这不是
    # 简化而是任务定义：原地操作就该只动手臂。副产品是整类失效不复存在：脚
    # 不可能滑（它根本不是变量），root 不可能倾，也就不再需要脚/root 的罚项。
    ja = SPEC["joint_names"].index(f"{args.hand}_shoulder_pitch_joint")
    arm = slice(ja, ja + 7)                     # shoulder 3 + elbow + wrist 3，连续段
    root_quat = tf.matrix_to_quaternion(root_R_nom[None]).detach()
    i_shoulder = BODY_NAMES.index(f"{args.hand}_shoulder_pitch_link")
    with torch.no_grad():
        sh = fk(root_p_nom[None], root_quat, q_nom[None])[0][0, i_shoulder]
        reach = float((hand_p_nom - sh).norm()) + CLEARANCE + half_along
        for nm, c in (("A", A), ("B", B)):
            d = float(np.linalg.norm(c - sh.numpy()))
            print(f"  {nm} 距肩 {d:.3f} m / 臂展+间隙 {reach:.3f} m"
                  + ("   [超出，IK 会尽力但会有残差]" if d > reach else ""))

    qa = q_nom[arm].clone().requires_grad_(True)
    qs, err_p, err_R = [], [], []
    for t in range(T):
        tp = torch.tensor(tgt_p[t], dtype=torch.float32)
        tR = torch.tensor(tgt_R[t], dtype=torch.float32)
        n_it = args.iters0 if t == 0 else args.iters
        opt = torch.optim.Adam([qa], lr=0.08 if t == 0 else 0.02)
        prev = qa.detach().clone()
        for _ in range(n_it):
            opt.zero_grad()
            qf = torch.cat([q_nom[:arm.start], qa, q_nom[arm.stop:]])
            pos, rot = fk(root_p_nom[None], root_quat, qf[None])
            hp = pos[0, i_wrist] + rot[0, i_wrist] @ HAND_CONTACT_OFF
            hR = rot[0, i_wrist]
            loss = (400 * (hp - tp).pow(2).sum()
                    + 8 * (hR - tR).pow(2).sum()
                    + 0.2 * (qa - q_nom[arm]).pow(2).sum()
                    + 200 * (torch.relu(qa - hi[arm])
                             + torch.relu(lo[arm] - qa)).pow(2).sum())
            if t > 0:
                loss = loss + 15 * (qa - prev).pow(2).sum()
            loss.backward()
            opt.step()
        # 救援：热启动会把解锁在前一帧的盆里，个别帧残差 30-90 mm。抛开惯性
        # 从悬垂姿重解一次（不罚平滑），哪个好用哪个——平滑损失一帧，精度赢回来。
        with torch.no_grad():
            qf = torch.cat([q_nom[:arm.start], qa, q_nom[arm.stop:]])
            pos, rot = fk(root_p_nom[None], root_quat, qf[None])
            hp = pos[0, i_wrist] + rot[0, i_wrist] @ HAND_CONTACT_OFF
            bad = float((hp - tp).norm()) > 0.025
        if bad:
            qb = q_nom[arm].clone().requires_grad_(True)
            ob = torch.optim.Adam([qb], lr=0.06)
            for _ in range(250):
                ob.zero_grad()
                qf = torch.cat([q_nom[:arm.start], qb, q_nom[arm.stop:]])
                pos, rot = fk(root_p_nom[None], root_quat, qf[None])
                hp = pos[0, i_wrist] + rot[0, i_wrist] @ HAND_CONTACT_OFF
                l = (400 * (hp - tp).pow(2).sum()
                     + 8 * (rot[0, i_wrist] - tR).pow(2).sum()
                     + 0.2 * (qb - q_nom[arm]).pow(2).sum()
                     + 200 * (torch.relu(qb - hi[arm])
                              + torch.relu(lo[arm] - qb)).pow(2).sum())
                l.backward()
                ob.step()
            # 比较两个解，取误差小的
            with torch.no_grad():
                qf_a = torch.cat([q_nom[:arm.start], qa, q_nom[arm.stop:]])
                pos_a, rot_a = fk(root_p_nom[None], root_quat, qf_a[None])
                hp_a = pos_a[0, i_wrist] + rot_a[0, i_wrist] @ HAND_CONTACT_OFF
                qf_b = torch.cat([q_nom[:arm.start], qb, q_nom[arm.stop:]])
                pos_b, rot_b = fk(root_p_nom[None], root_quat, qf_b[None])
                hp_b = pos_b[0, i_wrist] + rot_b[0, i_wrist] @ HAND_CONTACT_OFF
                if float((hp_b - tp).norm()) < float((hp_a - tp).norm()):
                    qa.data.copy_(qb.data)
        with torch.no_grad():
            qf = torch.cat([q_nom[:arm.start], qa, q_nom[arm.stop:]])
            pos, rot = fk(root_p_nom[None], root_quat, qf[None])
            hp = pos[0, i_wrist] + rot[0, i_wrist] @ HAND_CONTACT_OFF
            err_p.append(float((hp - tp).norm()) * 1000)
            cosang = ((rot[0, i_wrist].T @ tR).diagonal().sum() - 1) / 2
            err_R.append(float(torch.rad2deg(torch.arccos(cosang.clamp(-1, 1)))))
            qs.append(fold_to_joint_range(qf.detach().clone()))
        if t % 30 == 0:
            print(f"  帧 {t:3d}/{T}   手位置误差 {err_p[-1]:6.1f} mm   朝向 {err_R[-1]:5.1f}°")

    # ---- 组装 qpos 并落盘 ----
    qpos = np.zeros((T, R.QPOS_OBJ.stop), np.float32)
    qpos[:, 0:3] = root_p_nom.numpy()
    qpos[:, 3:7] = root_quat[0].numpy()
    qpos[:, 7:7 + NUM_JOINTS] = torch.stack(qs).numpy()
    qpos[:, R.QPOS_OBJ.start:R.QPOS_OBJ.start + 3] = obj
    quat_obj = tf.matrix_to_quaternion(torch.as_tensor(Robj).float())
    qpos[:, R.QPOS_OBJ.start + 3:R.QPOS_OBJ.stop] = quat_obj.numpy()
    contact = np.zeros((T, 2), np.float32)
    contact[hold, 0 if args.hand == "left" else 1] = 1.0
    # 相对漂移：把每帧解出的手位姿变换进物体系，和抓握时刻那一帧比。
    # 目标误差说"跟没跟上我画的轨迹"，相对漂移说"抓握关系保持没保持"——
    # 后者才是这次要验证的规律。
    hold_t = np.where(hold)[0]
    rel_p, rel_R = [], []
    with torch.no_grad():
        for t in hold_t:
            qf = torch.as_tensor(qpos[t, 7:7 + NUM_JOINTS])[None].float()
            pos, rot = fk(torch.as_tensor(qpos[t, :3])[None].float(),
                          torch.as_tensor(qpos[t, 3:7])[None].float(), qf)
            hp = (pos[0, i_wrist] + rot[0, i_wrist] @ HAND_CONTACT_OFF).numpy()
            hR = rot[0, i_wrist].numpy()
            Ro = Robj[t]
            rel_p.append(Ro.T @ (hp - obj[t]))
            rel_R.append(Ro.T @ hR)
    rel_p = np.array(rel_p)
    dp = np.linalg.norm(rel_p - rel_p[0], axis=1) * 1000
    dR = np.array([np.degrees(np.arccos(np.clip(((rel_R[0].T @ Rk).trace() - 1) / 2, -1, 1)))
                   for Rk in rel_R])
    print(f"\n手-物相对漂移（对抓握时刻）位置 中位 {np.median(dp):.1f} mm  最大 {dp.max():.1f} mm")
    print(f"                          姿态 中位 {np.median(dR):.1f}°   最大 {dR.max():.1f}°")
    ep, eR = np.array(err_p), np.array(err_R)
    print(f"\n抓握期间   手位置误差 中位 {np.median(ep[hold]):.1f} mm  最大 {ep[hold].max():.1f} mm")
    print(f"           手朝向误差 中位 {np.median(eR[hold]):.1f}°   最大 {eR[hold].max():.1f}°")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    np.savez(args.out, qpos=qpos, fps=np.float32(args.fps), object=args.object,
             seq_len=np.int32(T), contact=contact,
             feet_contact=np.ones((T, 4), np.float32),
             text=f"pick up the {args.object} and move it", seq_name="ik_pnp")
    print(f"{T} 帧 -> {args.out}")


if __name__ == "__main__":
    main()
