"""Play a retargeted trajectory in MuJoCo's interactive viewer instead of rendering an mp4.

Same inputs as render_retarget.py -- an npz with `qpos`/`fps` plus the matching MJCF --
but you get to orbit, zoom and pause. Works for any robot whose scene qpos matches the
model (g1 at nq=43, hu_d04 at nq=45).

  python scripts/play_traj.py --npz <file>.npz --model <scene>.xml
  python scripts/play_traj.py --npz <hf_dataset_file>.npz --model ... --published

Keys: space pauses, left/right step one frame while paused, r restarts, esc quits.
Playback is kinematic replay -- no physics is stepped, exactly like render_retarget.py.
"""

import argparse
import os
import time

os.environ.setdefault("MUJOCO_GL", "glfw")  # windowed, not the offscreen EGL path

import mujoco
import mujoco.viewer
import numpy as np


def reorder_published_to_mujoco(q: np.ndarray) -> np.ndarray:
    """[qw,qx,qy,qz,x,y,z | joints | obj] -> MuJoCo [x,y,z,qw..qz | joints | obj]."""
    out = q.copy()
    out[:, 0:3] = q[:, 4:7]
    out[:, 3:7] = q[:, 0:4]
    if q.shape[1] >= 43:
        out[:, 36:39] = q[:, 40:43]
        out[:, 39:43] = q[:, 36:40]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--published", action="store_true",
                    help="input is from the HF dataset (needs field reordering)")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--no-loop", action="store_true")
    args = ap.parse_args()

    data = np.load(args.npz)
    qpos, fps = data["qpos"], float(data["fps"])
    if args.published:
        qpos = reorder_published_to_mujoco(qpos)

    model = mujoco.MjModel.from_xml_path(args.model)
    if model.nq != qpos.shape[1]:
        raise SystemExit(f"model nq={model.nq} but qpos has {qpos.shape[1]} dims")
    d = mujoco.MjData(model)

    state = {"frame": 0, "paused": False}

    def on_key(keycode):
        if keycode == 32:            # space
            state["paused"] = not state["paused"]
        elif keycode == 262:         # right
            state["frame"] = (state["frame"] + 1) % len(qpos)
        elif keycode == 263:         # left
            state["frame"] = (state["frame"] - 1) % len(qpos)
        elif keycode in (82, 114):   # r
            state["frame"] = 0

    dt = 1.0 / (fps * max(args.speed, 1e-6))
    print(f"{len(qpos)} frames @ {fps:g}fps  ({args.speed:g}x)  --  space=pause  <-/->=step  r=restart")

    with mujoco.viewer.launch_passive(model, d, key_callback=on_key) as viewer:
        # Follow the robot's base rather than sitting at the world origin.
        viewer.cam.distance = 4.0
        viewer.cam.elevation = -15.0
        viewer.cam.azimuth = 135.0
        while viewer.is_running():
            tick = time.time()
            d.qpos[:] = qpos[state["frame"]]
            mujoco.mj_forward(model, d)
            viewer.cam.lookat[:] = d.qpos[:3]
            viewer.sync()

            if not state["paused"]:
                nxt = state["frame"] + 1
                if nxt >= len(qpos):
                    if args.no_loop:
                        state["paused"] = True
                    else:
                        nxt = 0
                state["frame"] = nxt % len(qpos)

            slack = dt - (time.time() - tick)
            if slack > 0:
                time.sleep(slack)


if __name__ == "__main__":
    main()
