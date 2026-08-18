"""AMASS SMPL-X 行走片段 -> HU_D04 重定向轨迹（导航训练数据）。

链路和"官方行走 -> glide 0.07"那次完全相同（retarget_walk.py 验证过），只是
输入从导航模型的输出换成 AMASS + SMPL-X 前向，并批量化：

    manifest（select_amass_walk.py 挑好的行走片段）
      -> 按 30 fps 取子采样帧，SMPL-X 前向取前 22 个关节（z-up 世界系）
      -> interaction-mesh 逐帧 SQP，物体是 8 m 外的占位盒（纯行走没有物体，
         但求解管线的 object_interaction 任务需要一个）
      -> data/hu_d04_tasks/t5_walk/<name>.npz，字段和 retarget_tasks.py 一致
         （qpos / human_joints / fps / cost），preprocess_omomo.py 直接吃

用法（先小批验证，再上服务器全量）：
    python scripts/retarget_amass_walk.py --manifest data/subsets/amass_walk/manifest.jsonl \
        --limit 6 --workers 1
    bash scripts/remote.sh run t5 'python scripts/retarget_amass_walk.py --workers 48'
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "holosoma/src/holosoma_retargeting")
_W = {}


def _init_worker():
    """每个进程一套求解器。CVXPY 的 Problem 不能跨进程，SMPL-X 模型加载一次复用。"""
    os.environ.setdefault("MUJOCO_GL", "egl")
    for v in ("OMP", "MKL", "OPENBLAS", "NUMEXPR"):
        os.environ.setdefault(f"{v}_NUM_THREADS", "1")
    sys.path.insert(0, PKG)
    os.chdir(os.path.join(PKG, "holosoma_retargeting"))
    sys.path.insert(0, ".")
    import torch
    import smplx
    from types import SimpleNamespace
    from examples.robot_retarget import (build_retargeter_kwargs_from_config,
                                         create_task_constants, setup_object_data)
    from holosoma_retargeting.config_types.data_type import MotionDataConfig
    from holosoma_retargeting.config_types.retargeter import RetargeterConfig
    from holosoma_retargeting.config_types.robot import RobotConfig
    from holosoma_retargeting.src.interaction_mesh_retargeter import InteractionMeshRetargeter

    rc = RobotConfig(robot_type="hu_d04")
    mc = MotionDataConfig(data_format="smplx", robot_type="hu_d04")
    tc = SimpleNamespace(object_name="largebox", object_dir=None, object_sample_count=300,
                         ground_range=(-3.0, 3.0), ground_size=8)
    constants = create_task_constants(rc, mc, tc, "object_interaction")
    body = smplx.create(os.path.join(ROOT, "data/raw/smplx_models"), model_type="smplx",
                        gender="neutral", num_betas=16, use_pca=False)
    _W.update(constants=constants, mc=mc, tc=tc, body=body, torch=torch,
              setup_object_data=setup_object_data,
              build_kwargs=build_retargeter_kwargs_from_config,
              RetargeterConfig=RetargeterConfig,
              Retargeter=InteractionMeshRetargeter)


def smplx_joints_30fps(npz_path, fps_out=30.0):
    """AMASS npz -> [T, 22, 3] 关节位置，重采样到 30 fps。

    直接按最近帧取姿态再前向，而不是前向后再插值 —— 关节位置插值会把脚的
    触地相抹圆。AMASS stageii 的 trans/root_orient 已经在 z-up 世界系。
    """
    torch = _W["torch"]
    d = np.load(npz_path, allow_pickle=True)
    fps_in = float(d["mocap_frame_rate"])
    T_in = len(d["trans"])
    idx = np.round(np.arange(0, T_in - 1, fps_in / fps_out)).astype(int)
    body = _W["body"]
    out = []
    with torch.no_grad():
        for s in range(0, len(idx), 256):
            sel = idx[s:s + 256]
            B = len(sel)
            f32 = lambda a: torch.as_tensor(a).float()          # noqa: E731
            # 每个分量都按批量给。漏一个，smplx 就用它内部 batch_size=1 的零缓冲，
            # 和 B 帧的其余分量在 cat 处对不上 —— 首跑 6/6 全败在这。
            r = body(
                betas=f32(d["betas"][None, :16]).expand(B, 16),
                global_orient=f32(d["root_orient"][sel]),
                body_pose=f32(d["pose_body"][sel]),
                transl=f32(d["trans"][sel]),
                left_hand_pose=f32(d["pose_hand"][sel, :45]),
                right_hand_pose=f32(d["pose_hand"][sel, 45:]),
                jaw_pose=f32(d["pose_jaw"][sel]),
                leye_pose=f32(d["pose_eye"][sel, :3]),
                reye_pose=f32(d["pose_eye"][sel, 3:]),
                expression=torch.zeros(B, 10),
            )
            out.append(r.joints[:, :22].cpu().numpy().astype(np.float64))
    return np.concatenate(out, 0)


def one(job):
    rel, out_path = job
    try:
        if os.path.exists(out_path):
            return ("skip", rel, 0.0)
        t0 = time.time()
        from examples.robot_retarget import (_compute_q_init_base,
                                             extract_foot_sticking_sequence_velocity)
        from holosoma_retargeting.src.utils import preprocess_motion_data
        c, mc, tc = _W["constants"], _W["mc"], _W["tc"]
        J = smplx_joints_30fps(os.path.join(ROOT, "data/raw/humanml3d/amass_smplx", rel))
        h = float(J[:, 15, 2].max() - min(0.0, J[:, [10, 11], 2].min()))
        scale = float(c.ROBOT_HEIGHT) / h
        lp, lpd, ourdf = _W["setup_object_data"]("object_interaction", c, None, scale,
                                                 tc, augmentation=False)
        kw = _W["build_kwargs"](_W["RetargeterConfig"](), c, ourdf, "object_interaction")
        rt = _W["Retargeter"](**kw)
        # 占位物体的布局按 retarget_motion 的【代码】而不是它的文档串：
        # 第 558 行 trans=op[:,:3]、quat=op[:,3:]（xyzw）。q_locked 的物体槽
        # 直接从 augmented 灌入 qpos[-7:]，传 None 会被 numpy 广播成 NaN，
        # scipy 报 "zero norm quaternions" —— 首跑就是这么死的。占位盒放 8 m
        # 外，(0,0,0,1) 在 qpos 里读成绕 z 180°，对一个远处的对称盒无所谓。
        op = np.tile(np.array([8., 8., 0.5, 0., 0., 0., 1.]), (len(J), 1))
        hj, op = preprocess_motion_data(J, rt, mc.toe_names, scale=scale,
                                        object_poses=op)[:2]
        hj = np.asarray(hj[0] if isinstance(hj, tuple) else hj)
        op = np.asarray(op)
        stick = extract_foot_sticking_sequence_velocity(hj, rt.demo_joints, mc.toe_names)
        qi = _compute_q_init_base("object_interaction", "smplx", hj, op, c, rt)
        rt.retarget_motion(human_joint_motions=hj, object_poses=op,
                           object_poses_augmented=op,
                           object_points_local_demo=lpd, object_points_local=lp,
                           foot_sticking_sequences=stick, q_a_init=qi,
                           q_nominal_list=None, original=True,
                           dest_res_path=out_path)
        return ("ok", rel, time.time() - t0)
    except Exception as e:
        return ("fail", f"{rel}: {type(e).__name__} {e}", 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/subsets/amass_walk/manifest.jsonl")
    ap.add_argument("--out-dir", default="data/hu_d04_tasks/t5_walk")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(os.path.join(ROOT, args.manifest))]
    if args.limit:
        # 均匀抽而不是取前 N：manifest 按路径排序，前 N 会全是同一个子目录
        step = max(len(rows) // args.limit, 1)
        rows = rows[::step][:args.limit]
    out_dir = os.path.join(ROOT, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(r["file"],
             os.path.join(out_dir, r["file"].replace("/", "__").replace("_stageii.npz", "") + ".npz"))
            for r in rows]
    print(f"{len(jobs)} 条，写入 {out_dir}")

    n = {"ok": 0, "skip": 0, "fail": 0}
    t00 = time.time()
    if args.workers <= 1:
        _init_worker()
        it = map(one, jobs)
    else:
        ex = ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker)
        it = ex.map(one, jobs, chunksize=1)
    for i, (st, msg, dt) in enumerate(it, 1):
        n[st] += 1
        if st == "fail":
            print(f"  FAIL {msg}", flush=True)
        elif i % 5 == 0 or args.workers <= 1:
            el = time.time() - t00
            print(f"  {i}/{len(jobs)}  ok {n['ok']}  fail {n['fail']}  "
                  f"最近 {dt:.0f}s  平均 {el/max(i,1):.0f}s/条", flush=True)
    print(f"== ok {n['ok']}  skip {n['skip']}  fail {n['fail']}   {(time.time()-t00)/60:.1f} 分钟")


if __name__ == "__main__":
    main()
