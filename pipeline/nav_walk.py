"""用导航模型走一条任意长的路线：给起手姿势、路线、以及（可选的）末端关键帧。

窗口是 120 帧（4 s）。更长的路线靠**链式采样**，而这里的链接是精确的，不是平滑的：

    第 N 窗采完 -> 取它的最后一帧 -> 原样作为第 N+1 窗的 start_pose 条件

两边是同一组数，不是两组数被混在一起。上游做不到这件事，所以它只能在接缝上跑
inertialize；我们上一版弯行走的尾巴去够抓取的起手姿势，代价是那一秒的滑行比从
0.09 涨到 0.54。两端都能钉住之后，这两种补救都不需要了。

中间窗口【不给】末端姿势 —— 只有整条路线的最后一窗才有关键帧要命中。这正是
`--end-pose-drop 0.2` 存在的原因：训练时 20% 的样本没有末端姿势，模型因此保留了
"你自己决定走到哪停"的分支。没有那个 dropout，中间窗口就只能编一个末端姿势出来。

坐标系：数据集把每个窗口按自己的第 0 帧做 yaw 对齐 + xy 归零（dataset.canonicalize_qpos）。
所以每一窗都要先把世界坐标下的路线换算到该窗自己的规范系，采完再换回去。世界变换
沿链累积，这也是为什么起手帧必须用【上一窗在世界系下的真实末帧】，而不是它的规范系版本。

    python scripts/nav_walk.py \
        --ckpt experiments/nav_v1/weights/model-20000.pt \
        --data-folder ./data/hu_d04_v7 \
        --route 0,0 1.0,0 2.0,0.5 2.5,1.5 \
        --object largebox --object-xy 3.0,2.0 \
        --out /tmp/walk.npz
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "hoifhli_release"))

import pytorch3d.transforms as tf                                         # noqa: E402

from manip.coarsenet import repr as R                                     # noqa: E402
from manip.coarsenet.dataset import (G1ObjectTrajDataset, canonicalize_qpos,   # noqa: E402
                                     uncanonicalize_qpos, world_to_canonical)
from manip.coarsenet.train_coarsenet import G1CoarseNet, build_cond_mask  # noqa: E402


def yaw_to_quat(yaw):
    """z 轴旋转 -> MuJoCo 的 wxyz 四元数。"""
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], dtype=np.float64)


def upright_qpos(njoint, xy=(0.0, 0.0), yaw=0.0, height=0.90, obj=None):
    """一个直立站姿的 qpos，用作缺省起手帧。

    关节全零，骨盆 0.90 m。注意这对模型是【外推】：训练里的起手姿势来自真实片段，
    膝盖普遍在 24° 左右而不是 0。sample_coarsenet 的 --start-from upright 分支写了
    同一件事，这里重复一次是因为两条路径会被分别使用。
    """
    q = np.zeros(7 + njoint + 7)
    q[0:2] = xy
    q[2] = height
    q[3:7] = yaw_to_quat(yaw)
    q[7 + njoint:7 + njoint + 3] = obj if obj is not None else (10.0, 10.0, 0.0)
    q[7 + njoint + 3] = 1.0
    return q


def resample_route(pts, n_frames):
    """把折线路点按弧长重采样成每帧一个位置，并从切线方向导出朝向。

    朝向从路线本身求，不额外要一组输入：走路的时候人朝着走的方向，这是数据里的
    常态。真要在某个路点上转身面对别的方向，那属于关键帧的事，不是路点的事。
    """
    pts = np.asarray(pts, dtype=np.float64)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-9:
        xy = np.repeat(pts[0:1], n_frames, axis=0)
        return xy, np.zeros(n_frames)
    t = np.linspace(0.0, s[-1], n_frames)
    xy = np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], axis=1)
    d = np.gradient(xy, axis=0)
    yaw = np.arctan2(d[:, 1], d[:, 0])
    return xy, np.unwrap(yaw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-folder", required=True,
                    help="只为读归一化统计量和 BPS；和训练时必须是同一个")
    ap.add_argument("--route", nargs="+", required=True,
                    help="世界系下的路点，x,y 形式，至少两个")
    ap.add_argument("--speed", type=float, default=0.5,
                    help="m/s。语料里 4 s 窗口的净位移 90 分位是 1.14 m，也就是 "
                         "0.29 m/s；要到 0.5 以上就在分布边缘，中间那段会开始滑。")
    ap.add_argument("--object", default="largebox")
    ap.add_argument("--object-xy", default=None,
                    help="目标物体的世界 xy。缺省放在路线终点前方 0.5 m。")
    ap.add_argument("--object-z", type=float, default=0.20)
    ap.add_argument("--start-npz", default=None,
                    help="起手姿势来自这个 npz 的最后一帧（例如上一段动作的结尾）。"
                         "不给就用直立站姿。")
    ap.add_argument("--end-npz", default=None,
                    help="末端关键帧来自这个 npz 的第一帧 —— 抓取段的起手姿势。"
                         "不给则最后一窗也走 end-pose-dropout 分支，自己决定停在哪。")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dense-route", action="store_true",
                    help="去噪时对 root xy 逐帧按路线扶正（条件输入仍是稀疏路点）。"
                         "消掉每 30 帧一次的矫正 snap；只对带路点的 checkpoint 有意义。")
    ap.add_argument("--text", default=None,
                    help='文本提示，如 "walk forward"。不给则喂零向量 —— 对 v3/v8 及更早'
                         "的模型这反而是对的：那时行走片段没有 caption，零文本就是行走"
                         "的信号。行走补了 caption 之后（nav_v5 起）才值得给。")
    ap.add_argument("--guidance", type=float, default=1.0,
                    help="文本的 CFG 强度，1.0 = 关。放大有文本和零文本两分支的差。")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    # 两种写法都收：空格分隔的多参数，或分号连写的单参数。后者是给负坐标用的：
    # argparse 会把 "-2.2,-0.6" 当成选项吃掉，而 --route="-2.2,-0.6;0,0" 的 =
    # 形式对负号免疫。
    toks = []
    for t in args.route:
        toks += [p for p in t.split(";") if p]
    pts = [tuple(float(v) for v in p.split(",")) for p in toks]
    if len(pts) < 2:
        raise SystemExit("--route 至少要两个点")

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ck = ckpt["args"]
    window = ck["window"]
    root_wp = int(ck.get("root_waypoint_every", 0) or 0)
    if not ck.get("end_pose"):
        raise SystemExit(
            f"{args.ckpt} 不是导航 checkpoint（end_pose={ck.get('end_pose')}, "
            f"root_waypoint_every={ck.get('root_waypoint_every')}）。"
            "用 --nav 训出来的才有端点条件；拿抓取 checkpoint 跑这个脚本，"
            "路线会被静默忽略，出来的东西看着像样但和你给的路线无关。")
    if not root_wp:
        # 仅端点的 checkpoint（nav_v4 起）：合法。--route 在这里只决定窗口数和
        # 物体摆放，中间各帧不被钉住 —— 模型自己定路径，这正是这种模型的语义。
        print("  endpoints-only checkpoint：中间路点不生效，两端整身姿势精确钉住")

    ds = G1ObjectTrajDataset(True, args.data_folder, window=window)
    use_bps = bool(ck.get("use_bps", False))
    model = G1CoarseNet(max_timesteps=window + 1,
                        conditional=bool(ck.get("conditional", False)),
                        bps_dim=ds.bps_dim if use_bps else 0,
                        hand_mode_dim=2 if ck.get("hand_mode", False) else 0,
                        slim_object=bool(ck.get("slim_object", False)),
                        no_contact=bool(ck.get("no_contact", False)))
    model.load_state_dict(ckpt["model"])
    model = model.to(args.device).eval()
    print(f"loaded step {ckpt['step']} from {args.ckpt}   root waypoints every {root_wp}")

    text_emb = None
    if args.text:
        if not ds.has_text:
            raise SystemExit("--text 但数据集没有文本通道")
        from manip.coarsenet.preprocess_omomo import encode_texts
        text_emb = torch.as_tensor(encode_texts([args.text], args.device),
                                   dtype=torch.float32).to(args.device)
        print(f'text: "{args.text}"   CFG {args.guidance}')

    njoint = R.QPOS_OBJ.start - 7
    total_len = float(np.sum(np.linalg.norm(np.diff(np.asarray(pts), axis=0), axis=1)))
    n_frames = max(int(round(total_len / max(args.speed, 1e-6) * args.fps)), window)
    xy_all, yaw_all = resample_route(pts, n_frames)
    n_win = int(np.ceil(n_frames / window))
    print(f"路线 {total_len:.2f} m，{args.speed} m/s -> {n_frames} 帧 = {n_win} 个窗口 "
          f"({n_frames / args.fps:.1f} s)")

    obj_xy = (tuple(float(v) for v in args.object_xy.split(","))
              if args.object_xy else tuple(xy_all[-1] + np.array([np.cos(yaw_all[-1]),
                                                                  np.sin(yaw_all[-1])]) * 0.5))
    obj_world = np.array([obj_xy[0], obj_xy[1], args.object_z])

    # 起手帧，世界系
    if args.start_npz:
        d = np.load(args.start_npz, allow_pickle=True)
        n = int(d["seq_len"]) if "seq_len" in d else len(d["qpos"])
        cur = d["qpos"][n - 1].astype(np.float64).copy()
    else:
        cur = upright_qpos(njoint, xy=xy_all[0], yaw=yaw_all[0], obj=obj_world)
    cur[7 + njoint:7 + njoint + 3] = obj_world

    end_pose_q = None
    if args.end_npz:
        d = np.load(args.end_npz, allow_pickle=True)
        end_pose_q = d["qpos"][0].astype(np.float64).copy()

    bps = obj_ref6 = None
    if use_bps:
        if args.object not in ds.obj_geo:
            raise SystemExit(f"{args.object} 不在 object_geo.p 里；有的是 "
                             f"{sorted(ds.obj_geo)[:8]}...")
        bps = torch.as_tensor(ds.obj_geo[args.object]["bps"],
                              dtype=torch.float32)[None].to(args.device)

    out_frames = []
    for w in range(n_win):
        s, e = w * window, min((w + 1) * window, n_frames)
        T = e - s
        is_last = (w == n_win - 1)

        # 这一窗的规范系由它自己的起手帧定义。路线、物体、末端关键帧都要换算过去。
        cano_start, yaw0, off0 = canonicalize_qpos(torch.as_tensor(cur)[None].float())
        cs = np.asarray(cano_start[0])
        c, sn = np.cos(-float(yaw0)), np.sin(-float(yaw0))
        Rz2 = np.array([[c, -sn], [sn, c]])
        route_xy = (xy_all[s:e] - np.asarray(off0)[:2]) @ Rz2.T
        route_yaw = yaw_all[s:e] - float(yaw0)

        # 这一窗送进模型的 qpos：路线填进 root，其余摆成起手帧。关节角在这里只是
        # 占位 —— mask 除了第 0 帧（和最后一窗的末帧）之外都不给关节，模型会重写它们。
        q = np.repeat(cs[None], T, axis=0)
        q[:, 0:2] = route_xy
        for t in range(T):
            q[t, 3:7] = yaw_to_quat(route_yaw[t])
        q[0] = cs                                  # 第 0 帧原样，这是起手姿势条件
        q[:, R.QPOS_OBJ] = cs[R.QPOS_OBJ]          # 物体静止：起手帧里已经换算好了

        if is_last and end_pose_q is not None:
            q[-1] = np.asarray(world_to_canonical(
                torch.as_tensor(end_pose_q)[None].float(), yaw0, off0))[0]

        qt = torch.as_tensor(q).float()
        ref = R.object_ref_rot(qt)
        x = R.encode(qt, ds.fk)[None]
        if T < window:
            x = torch.cat([x, torch.zeros(1, window - T, R.REPR_DIM)], dim=1)
        x_known = ds.normalize(x).to(args.device)
        valid = torch.zeros(1, window, device=args.device)
        valid[0, :T] = 1.0

        cond_mask = build_cond_mask(
            x_known, valid, ck.get("waypoint_every", 30), None,
            bool(ck.get("full_object", False)), True, 0.0,
            bool(is_last and end_pose_q is not None), 0.0, root_wp)
        obj_ref6 = tf.matrix_to_rotation_6d(ref[None]).to(args.device)

        # 稠密替换：条件输入保持训练时的稀疏路点样子（分布内），但去噪时对 root
        # 的 xy 每一帧都用路线值扶正。稀疏锚点把两点间积累的漂移压进一帧矫正
        # （实测 7-12 cm 的 snap），稠密扶正让漂移根本无从积累。
        #
        # z 和朝向反着来——中间路点上【也不】强加：路线能给的只有常数站姿高度和
        # 切线朝向，而自然步态的骨盆有起伏、躯干有前倾。第一版只把 xy 改稠密、
        # 留着路点帧的 z/朝向照钉，结果每逢路点骨盆被按下 2 cm 再弹回——Δz 在
        # 路点帧中位 19.1 mm、自由帧 1.4 mm，13 倍尖峰，看起来就是"还在抖"。
        # 端点两帧不受此免除：那是任务要求的整身姿势，钉死。
        replace_mask = None
        if args.dense_route and root_wp:
            replace_mask = cond_mask.clone()
            xy_ch = slice(R.ROOT_POS.start, R.ROOT_POS.start + 2)
            zr_ch = slice(R.ROOT_POS.start + 2, R.ROOT_ROT6D.stop)   # z + rot6d
            replace_mask[0, :T, xy_ch] = 0.0                # xy：每帧扶正
            replace_mask[0, 1:T - 1, zr_ch] = 1.0           # z/朝向：中间全交还模型

        te = (text_emb if text_emb is not None
              else torch.zeros(1, ds.text_dim, device=args.device) if ds.has_text
              else None)
        with torch.no_grad():
            y = model.sample((1, window, R.REPR_DIM), args.device,
                             x_known=x_known, cond_mask=cond_mask,
                             text_emb=te, guidance=args.guidance,
                             bps=bps, obj_ref_rot6d=obj_ref6, replace_known=True,
                             replace_mask=replace_mask).cpu()
        dec = R.decode(ds.denormalize(y)[0, :T], ref)
        world = np.asarray(uncanonicalize_qpos(dec["qpos"], yaw0, off0))

        out_frames.append(world if w == 0 else world[1:])   # 接缝那一帧只留一份
        cur = world[-1].astype(np.float64).copy()
        print(f"  窗口 {w + 1}/{n_win}: {T} 帧, 走到 "
              f"({cur[0]:.2f}, {cur[1]:.2f})，请求 ({xy_all[e-1][0]:.2f}, {xy_all[e-1][1]:.2f})")

    qpos = np.concatenate(out_frames, axis=0).astype(np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    np.savez(args.out, qpos=qpos, fps=np.float32(args.fps), object=args.object,
             seq_len=np.int32(len(qpos)),
             contact=np.zeros((len(qpos), 2), np.float32),
             feet_contact=np.zeros((len(qpos), 4), np.float32),
             text=f"walk to the {args.object}", seq_name="nav_walk")
    print(f"\n{len(qpos)} 帧 -> {args.out}")
    print(f"render with:\n  python scripts/render_traj.py --npz {args.out} "
          f"--object {args.object} --view body --out walk.mp4")


if __name__ == "__main__":
    main()
