#!/bin/bash
# Real teleop (LIMX bag) trajectory through a waypoint_pos checkpoint: the clip's own object PATH
# (position only, sparse every-30 anchors) + its own frame-0 pose; the body is generated, in-loop opt.
#   bash run_pos_teleop.sh <ckpt> <pack> <tag> <gpu>      (env TAKE=<take substring>)
cd ~/projects/HOID; export MUJOCO_GL=egl OMP_NUM_THREADS=8; PY=~/miniforge3/envs/hoi3090/bin/python
CK=$1; PACK=$2; TAG=$3; export CUDA_VISIBLE_DEVICES=$4
export SM_REPLACE=1 SM_DENSE=0 TASK_COND_DENSE=0 TASK_IMPOSE_ANCHORS=1 TASK_WP_ROT=0 TASK_OBJS=fakebox_cube TASK_HAND=left TASK_TAKE=${TAKE:-pink_cube_to_box-2026_03_26_session_105359_155} TASK_OBJ_Z=${OBJZ:-0.6,1.3} TASK_BATCH=64 TASK_GT=1 TASK_LEVEL=0 GRIP_IK=0 TASK_HEAD_ZERO=1 TASK_DDIM=ddim20
export TASK_GUIDE_MODE=opt TASK_GUIDE_STEPS=20 TASK_GUIDE_ITERS=100 TASK_GUIDE_WARM=1 TASK_GUIDE_LR=0.05 TASK_W_LOCK=5 TASK_W_FEET=1 TASK_W_SMOOTH=20 TASK_W_ROOT=0 TASK_W_POSTURE=0 TASK_W_HOLD=0 TASK_W_HAND=0 TASK_W_WAY=0; unset TASK_GUIDE_CHANNELS TASK_START_QPOS
for cfg in "limx_g0 0" "limx_opt 1"; do set -- $cfg; OUT=draft_scripts/anchor_eval/$TAG/$1; mkdir -p $OUT
  TASK_OUT=$OUT TASK_GUIDE=$2 $PY draft_scripts/task_pass.py $CK $PACK 0 0 0 4.0 2>&1 | grep -v Warning > $OUT.log
  $PY draft_scripts/task_vis_waypoints.py $OUT/task_pass_fakebox_cube.npz $OUT/waypoints 2>&1 | grep -v Warning | tail -1 >> $OUT.log
  echo "== $1"; grep -E "start pose|skip|frame-0|guidance at|\[diag\]|Traceback|Error|SystemExit|no such" $OUT.log | cut -c1-200; done
# reference panel: the real teleop motion (gt_q) rendered with the same tool
$PY - "$TAG" <<'EOF' 2>&1 | grep -v Warning
import sys, os, numpy as np
tag = sys.argv[1]; src = f"draft_scripts/anchor_eval/{tag}/limx_g0/task_pass_fakebox_cube.npz"; z = dict(np.load(src, allow_pickle=True))
z["q"] = z["gt_q"]; z["q_raw"] = z["gt_q"]; os.makedirs(f"draft_scripts/anchor_eval/{tag}/limx_ref", exist_ok=True)
np.savez(f"draft_scripts/anchor_eval/{tag}/limx_ref/task_pass_fakebox_cube.npz", **z); print("[ref] wrote limx_ref npz")
EOF
$PY draft_scripts/task_vis_waypoints.py draft_scripts/anchor_eval/$TAG/limx_ref/task_pass_fakebox_cube.npz draft_scripts/anchor_eval/$TAG/limx_ref/waypoints 2>&1 | grep -v Warning | tail -1
$PY - "$TAG" <<'EOF' 2>&1 | grep -v Warning
import sys, numpy as np, torch
from HOI.utils.fk import ForwardKinematics, HAND_BODIES
from HOI.utils.paths import URDF
from retargeting.utils.fakebox import PALM_OFF
from scipy.spatial.transform import Rotation as Rt
tag = sys.argv[1]; fk = ForwardKinematics(URDF)
for g in ("limx_ref", "limx_g0", "limx_opt"):
    z = np.load(f"draft_scripts/anchor_eval/{tag}/{g}/task_pass_fakebox_cube.npz", allow_pickle=True); qn = z["q_raw"]; w = qn[:, 19:22]
    q = torch.as_tensor(qn, dtype=torch.float32)
    with torch.no_grad(): pos, rot = fk(q[:, :3], q[:, 3:7], q[:, 7:38])
    d = ((pos[:, HAND_BODIES[0]] + torch.einsum("tij,j->ti", rot[:, HAND_BODIES[0]], PALM_OFF)) - q[:, 38:41]).norm(dim=-1).numpy() * 100 - 4.5
    dq = np.abs(np.diff(qn[:, 7:38], axis=0)) * 30; fr = dq.max(1); acc = np.abs(np.diff(dq, axis=0)).max(1) * 30
    wr = rot[:, HAND_BODIES[0]].numpy(); palm = (pos[:, HAND_BODIES[0]] + torch.einsum("tij,j->ti", rot[:, HAND_BODIES[0]], PALM_OFF)).numpy()
    Rb = Rt.from_quat(qn[:, [42, 43, 44, 41]]).as_matrix(); rrel = np.einsum("tji,tjk->tik", wr, Rb)
    drot = Rt.from_matrix(np.einsum("ji,tjk->tik", rrel[0], rrel)).magnitude() * 57.3; xl = np.einsum("tj,tjm->tm", qn[:, 38:41] - palm, wr); dpos = np.linalg.norm(xl - xl[0], axis=1) * 100
    tilt = np.degrees(np.arccos(np.abs(Rb[:, 2, :]).max(1)))
    Rp = Rt.from_quat(qn[:, [4, 5, 6, 3]]); pv = (Rp[:-1].inv() * Rp[1:]).magnitude() * 30 * 57.3
    print(f"{g:9s} palm off-face p50 {np.median(d):4.1f} max {d.max():5.1f} | box-in-palm drift pos {dpos.max():4.1f} cm rot {drot.max():4.1f} deg | box tilt p50 {np.median(tilt):3.0f} max {tilt.max():3.0f} | waist {np.round(np.abs(w).mean(0)*57.3,0)} root drift {np.linalg.norm(qn[:, :2]-qn[0, :2], axis=1).max()*100:4.1f} cm | vel max {fr.max():4.1f} mean {fr.mean():3.1f} | acc max {acc.max():4.0f} mean {acc.mean():3.0f} | pelvis rot vel p50 {np.median(pv):3.0f} max {pv.max():4.0f}")
EOF
