"""Sampling, evaluation and post-processing for the adopted sparse position-waypoint
model (HOI/configs.py `waypoint_pos`). Scripts, not a library: run from HOID/ with
MUJOCO_GL=egl. Outputs go to data/anchor_eval/<tag>/ (gitignored, kept on py_limx).

  task_pass.py         designed task -> in-loop guided sample (TASK_* env; defaults = adopted recipe)
  task_vis_waypoints.py  render a task_pass npz with the waypoints drawn
  traj_metrics.py      the standard number sheet (waypoint miss, lock, tilt, waist, root, smoothness)
  filter_traj.py       4 Hz zero-phase post-filter + rigid re-weld of the box
  palm_ik_finish.py    arm-IK ramp for a demanded end palm attitude (preferred over imposing end rotation)
  level_start_pose.py / find_start_pose.py / grip_ik_render.py   start-pose construction (data/start_pose/)
  anchor_response.py / sample_merged.py   waypoint response and held-out rollouts of a checkpoint
  run_pos_inloop.sh / run_pos_teleop.sh / run_pos_irregular.sh / eval_anchor_ckpt.sh   batch drivers
  hoid_common.py       shared: XML_DIR, build(), stamp(), render_pair(), add_sphere()
"""
