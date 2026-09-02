#!/bin/bash
# In-loop designed tasks (lift then translate) for a waypoint_pos checkpoint (position-only waypoints, rotation generated).
#   bash run_pos_inloop.sh <ckpt> <pack> <tag> <gpu>
#   env DENSE=1 : object POSITION given/imposed on every frame (waypoint_dense_pos models)
#   env CFGS    : "name guide dx dy dz|name guide dx dy dz|..."  (default: the three 2026-09-03 configs)
cd ~/projects/HOID; export MUJOCO_GL=egl OMP_NUM_THREADS=8; PY=~/miniforge3/envs/hoi3090/bin/python
CK=$1; PACK=$2; TAG=$3; export CUDA_VISIBLE_DEVICES=$4; DENSE=${DENSE:-0}
CFGS=${CFGS:-"pos_f20r25_g0 0 0.20 -0.25 0.25|pos_f20r25_opt 1 0.20 -0.25 0.25|pos_r40_opt 1 0 -0.40 0.25"}
export SM_REPLACE=1 SM_DENSE=$DENSE TASK_COND_DENSE=$DENSE TASK_IMPOSE_ANCHORS=$([ "$DENSE" = 1 ] && echo 2 || echo 1) TASK_WP_ROT=0 TASK_OBJS=fakebox_cube TASK_HAND=left TASK_OBJ_Z=0.85,1.10 TASK_BATCH=256 TASK_PROFILE=liftmove TASK_LIFT_S=0.7 TASK_LEVEL=1 GRIP_IK=0 TASK_START_QPOS=draft_scripts/start_pose/pick2_open0.15_qpos.npz TASK_DDIM=ddim20
export TASK_GUIDE_MODE=opt TASK_GUIDE_STEPS=20 TASK_GUIDE_ITERS=100 TASK_GUIDE_WARM=1 TASK_GUIDE_LR=0.05 TASK_W_LOCK=5 TASK_W_FEET=1 TASK_W_SMOOTH=20 TASK_W_ROOT=0 TASK_W_POSTURE=${W_POSTURE:-0} TASK_POSTURE_JOINTS=${POSTURE_JOINTS:-waist} TASK_W_HOLD=0 TASK_W_HAND=0 TASK_W_WAY=0; unset TASK_GUIDE_CHANNELS TASK_TAKE
NAMES=""
IFS='|' read -ra LIST <<< "$CFGS"
for cfg in "${LIST[@]}"; do set -- $cfg; OUT=draft_scripts/anchor_eval/$TAG/$1; mkdir -p $OUT; NAMES="$NAMES $1"
  TASK_OUT=$OUT TASK_GUIDE=$2 $PY draft_scripts/task_pass.py $CK $PACK $3 $4 $5 4.0 2>&1 | grep -v Warning > $OUT.log
  $PY draft_scripts/task_vis_waypoints.py $OUT/task_pass_fakebox_cube.npz $OUT/waypoints 2>&1 | grep -v Warning | tail -1 >> $OUT.log
  echo "== $1 (guide $2, dx $3 dy $4 dz $5)"; grep -E "start pose|guidance at|\[diag\]|\[task\] raw|Traceback|Error" $OUT.log | cut -c1-200; done
$PY - "$TAG" $NAMES <<'EOF' 2>&1 | grep -v Warning
import sys, numpy as np, torch
from HOI.utils.fk import ForwardKinematics, HAND_BODIES
from HOI.utils.paths import URDF
from retargeting.utils.fakebox import PALM_OFF
from scipy.spatial.transform import Rotation as Rt
tag = sys.argv[1]
fk = ForwardKinematics(URDF)
for g in sys.argv[2:]:
    z = np.load(f"draft_scripts/anchor_eval/{tag}/{g}/task_pass_fakebox_cube.npz", allow_pickle=True); qn = z["q_raw"]; w = qn[:, 19:22]
    q = torch.as_tensor(qn, dtype=torch.float32)
    with torch.no_grad(): pos, rot = fk(q[:, :3], q[:, 3:7], q[:, 7:38])
    d = ((pos[:, HAND_BODIES[0]] + torch.einsum("tij,j->ti", rot[:, HAND_BODIES[0]], PALM_OFF)) - q[:, 38:41]).norm(dim=-1).numpy() * 100 - 4.5
    anchors = [0, 29, 59, 89, 119]; miss = np.linalg.norm(qn[anchors, 38:41] - z["task_obj"][anchors], axis=1) * 100
    dq = np.abs(np.diff(qn[:, 7:38], axis=0)) * 30; fr = dq.max(1); acc = np.abs(np.diff(dq, axis=0)).max(1) * 30
    print(f"{g:15s} own-obj miss@anchors {np.round(miss,1)} | palm off-face p50 {np.median(d):4.1f} max {d.max():5.1f} (f{int(d.argmax())}) | waist {np.round(np.abs(w).mean(0)*57.3,1)} root drift {np.linalg.norm(qn[:, :2]-qn[0, :2], axis=1).max()*100:5.1f} | vel max {fr.max():4.1f} mean {fr.mean():3.1f} | acc max {acc.max():4.0f} mean {acc.mean():3.0f}")
    # in-hand rigidity (box pose in the palm frame vs frame 0), box attitude in the world, pelvis rotation rate -- from the rendered q
    wr = rot[:, HAND_BODIES[0]].numpy(); palm = (pos[:, HAND_BODIES[0]] + torch.einsum("tij,j->ti", rot[:, HAND_BODIES[0]], PALM_OFF)).numpy()
    Rb = Rt.from_quat(qn[:, [42, 43, 44, 41]]).as_matrix()
    xl = np.einsum("tj,tjm->tm", qn[:, 38:41] - palm, wr); rrel = np.einsum("tji,tjk->tik", wr, Rb)
    dpos = np.linalg.norm(xl - xl[0], axis=1) * 100; drot = Rt.from_matrix(np.einsum("ji,tjk->tik", rrel[0], rrel)).magnitude() * 57.3
    tilt = np.degrees(np.arccos(np.abs(Rb[:, 2, :]).max(1))); rot0 = Rt.from_matrix(np.einsum("ji,tjk->tik", Rb[0], Rb)).magnitude() * 57.3
    Rp = Rt.from_quat(qn[:, [4, 5, 6, 3]]); pv = (Rp[:-1].inv() * Rp[1:]).magnitude() * 30 * 57.3
    print(f"{'':15s} box-in-palm drift: pos max {dpos.max():4.1f} cm  rot max {drot.max():5.1f} deg | box in world: rot vs f0 max {rot0.max():5.1f} deg  tilt-from-level p50 {np.median(tilt):4.1f} max {tilt.max():4.1f} deg | pelvis rot vel p50 {np.median(pv):3.0f} max {pv.max():4.0f} deg/s")
EOF
