"""OMOMO demo render (glfw, local display). One-shot."""
import os, sys
import mujoco, numpy as np, imageio

HOID = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{HOID}/experiments/drafts/omomo_retarget"
m = mujoco.MjModel.from_xml_path(f"{HOID}/retargeting/models/hu_d04/hu_d04_31dof_w_largebox.xml")
d = mujoco.MjData(m)
r = mujoco.Renderer(m, 480, 640)

def render(tag_npz, mp4, azim, elev):
    q = np.load(f"{OUT}/{tag_npz}.npz")["qpos"]
    cam = mujoco.MjvCamera()
    w = imageio.get_writer(f"{OUT}/{mp4}.mp4", fps=30, codec="libx264",
                           output_params=["-crf", "26", "-pix_fmt", "yuv420p"])
    look = q[0, 0:2].copy()
    for t in range(len(q)):
        d.qpos[:] = q[t]; mujoco.mj_forward(m, d)
        look += 0.06 * (q[t, 0:2] - look)              # smooth track, no shake
        cam.lookat[:] = [look[0], look[1], 0.75]
        cam.distance, cam.azimuth, cam.elevation = 2.9, azim, elev
        r.update_scene(d, camera=cam)
        w.append_data(r.render())
    w.close()
    print(mp4, "ok", len(q), "frames")

render("sub3_largebox_017__noext", "render_017_noext", 140, -12)
render("sub10_largebox_100__base",  "render_100_base",  200, -8)   # low rear view for the toes
render("sub10_largebox_100__noext", "render_100_noext", 200, -8)
