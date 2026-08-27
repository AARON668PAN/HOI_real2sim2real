"""BONES SOMA-Uniform BVH -> unified human joints [T, 22, 3] (metres, z-up, 30 fps).

Measured BVH layout: 120 fps, centimetres, Y-up, channel order
Xpos Ypos Zpos Zrot Yrot Xrot (intrinsic Euler ZYX). This module only parses,
runs FK, maps to the SMPL-X 22 joints, and applies the BONES-specific
pelvis/foot calibration. The solver is called from retargeting.run.
"""
import os

import numpy as np
from scipy.spatial.transform import Rotation

SOMA2SMPLX = [  # SMPL-X demo_joints order -> SOMA joint name
    ("Pelvis", "Hips"), ("L_Hip", "LeftLeg"), ("R_Hip", "RightLeg"),
    ("Spine1", "Spine1"), ("L_Knee", "LeftShin"), ("R_Knee", "RightShin"),
    ("Spine2", "Spine2"), ("L_Ankle", "LeftFoot"), ("R_Ankle", "RightFoot"),
    ("Spine3", "Chest"), ("L_Foot", "LeftToeBase"), ("R_Foot", "RightToeBase"),
    ("Neck", "Neck1"), ("L_Collar", "LeftShoulder"), ("R_Collar", "RightShoulder"),
    ("Head", "Head"), ("L_Shoulder", "LeftArm"), ("R_Shoulder", "RightArm"),
    ("L_Elbow", "LeftForeArm"), ("R_Elbow", "RightForeArm"),
    ("L_Wrist", "LeftHand"), ("R_Wrist", "RightHand"),
]


def parse_bvh(path):
    toks = open(path).read().split()
    i = 0
    names, parents, offsets, chans = [], [], [], []
    stack = []
    while toks[i] != "MOTION":
        t = toks[i]
        if t in ("ROOT", "JOINT"):
            names.append(toks[i + 1])
            parents.append(stack[-1] if stack else -1)
            offsets.append(None)
            chans.append([])
            stack.append(len(names) - 1)
            i += 2
        elif t == "End":
            stack.append(-2)          # End Site placeholder
            i += 2
        elif t == "OFFSET":
            if stack[-1] >= 0:
                offsets[stack[-1]] = [float(x) for x in toks[i + 1:i + 4]]
            i += 4
        elif t == "CHANNELS":
            n = int(toks[i + 1])
            chans[stack[-1]] = toks[i + 2:i + 2 + n]
            i += 2 + n
        elif t == "}":
            stack.pop()
            i += 1
        else:
            i += 1
    assert toks[i + 1] == "Frames:"
    T = int(toks[i + 2])
    ft = float(toks[i + 5])
    vals = np.array([float(x) for x in toks[i + 6:]], np.float64)
    width = sum(len(c) for c in chans)
    frames = vals[:T * width].reshape(T, width)
    return names, parents, np.array(offsets), chans, frames, ft


def fk_positions(names, parents, offsets, chans, frames):
    T = len(frames)
    J = len(names)
    pos = np.zeros((T, J, 3))
    rot = np.zeros((T, J, 3, 3))
    col = np.cumsum([0] + [len(c) for c in chans])
    for j in range(J):
        ch = chans[j]
        v = frames[:, col[j]:col[j + 1]]
        tr = offsets[j][None].repeat(T, 0).copy()
        Rl = np.tile(np.eye(3), (T, 1, 1))
        rk = [c for c in ch if c.endswith("rotation")]
        if rk:
            order = "".join(c[0].upper() for c in rk)      # e.g. ZYX
            idx = [ch.index(c) for c in rk]
            Rl = Rotation.from_euler(order, v[:, idx], degrees=True).as_matrix()
        pk = [c for c in ch if c.endswith("position")]
        if len(pk) == 3:
            # Position channels are the full local translation and REPLACE the
            # OFFSET rather than adding to it — adding twice lifted the pelvis
            # to 1.9 m on the first run. The assert below exists to catch that.
            axm = {"X": 0, "Y": 1, "Z": 2}
            tr = np.zeros((T, 3))
            for c in pk:
                tr[:, axm[c[0]]] = v[:, ch.index(c)]
        p = parents[j]
        if p == -1:
            pos[:, j] = tr
            rot[:, j] = Rl
        else:
            pos[:, j] = pos[:, p] + np.einsum("tij,tj->ti", rot[:, p], tr)
            rot[:, j] = rot[:, p] @ Rl
    return pos


def bvh_to_j22(path, fps_out=30.0):
    names, parents, offsets, chans, frames, ft = parse_bvh(path)
    fps_in = 1.0 / ft
    step = int(round(fps_in / fps_out))
    frames = frames[::step]
    pos = fk_positions(names, parents, offsets, chans, frames) / 100.0   # cm->m
    pos = pos[:, :, [0, 2, 1]] * np.array([1.0, -1.0, 1.0])             # y-up -> z-up
    ni = {n: k for k, n in enumerate(names)}
    J = np.stack([pos[:, ni[s]] for _, s in SOMA2SMPLX], 1)
    print(f"  {os.path.basename(path)}: {len(J)}f@30 pelvis-z mean {J[:,0,2].mean():.2f} "
          f"head-z peak {J[:,15,2].max():.2f} foot-z min {J[:,[10,11],2].min():.2f}")
    assert 0.6 < J[:, 0, 2].mean() < 1.3, "wrong up-axis or units"
    return J


def calibrate(J):
    """Pelvis self-scale plus toe/ankle pressed to the AMASS envelope. Returns (J, scale).

    Do not estimate height from the head: SOMA Head sits lower than SMPL-X
    (a 169 cm actor was measured as 151 cm, and the robot tiptoed 17 cm).
    Use the pelvis instead: robot stance pelvis 0.90 m / actor stance pelvis (p90).

    Ankle target is lowered: AMASS healthy stance ankle z is 2.2 cm, SOMA
    anatomical ankle is ~6 cm; feeding that raw makes the robot lift the heel
    to chase the ankle (measured 7 cm tiptoe). Stance toe z -> 1.8 cm, ankle z
    -> toe + 0.4 cm (pre-scale values, divided by scale).
    """
    pelv = float(np.percentile(J[:, 0, 2], 90))
    scale = 0.90 / pelv
    toe = np.minimum(J[:, 10, 2], J[:, 11, 2])
    st = toe < np.percentile(toe, 30) + 0.01
    toe_med = float(np.median(toe[st]))
    d_toe = 0.018 / scale - toe_med
    J = J.copy()
    J[:, [10, 11], 2] += d_toe
    ank_med = float(np.median(np.minimum(J[st, 7, 2], J[st, 8, 2])))
    d_ank = (toe_med + d_toe + 0.004 / scale) - ank_med
    J[:, [7, 8], 2] += d_ank
    print(f"  calibrate: pelvis->scale {scale:.3f}; toe {d_toe*100:+.1f}cm ankle {d_ank*100:+.1f}cm")
    return J, scale


def stance_windows(toe):
    """Stance = toe low and slow. Returns [(t0, t1), ...]; printed only, not fed to the solver."""
    zt = toe[:, 2]
    v = np.zeros(len(toe))
    v[1:] = np.linalg.norm(np.diff(toe[:, :2], axis=0), axis=1) * 30
    low = (zt < np.percentile(zt, 30) + 0.015) & (v < 0.35)
    wins, t = [], 0
    while t < len(low):
        if not low[t]:
            t += 1
            continue
        u = t
        while u < len(low) and low[u]:
            u += 1
        if u - t >= 12:
            wins.append((t + 3, u - 4))
        t = u
    return wins


def load(path):
    """One BVH -> calibrated [T, 22, 3] and human scale."""
    J = bvh_to_j22(os.path.abspath(path))
    J, scale = calibrate(J)
    wl = stance_windows(J[:, 10])
    wr = stance_windows(J[:, 11])
    print(f"  stance windows: L {len(wl)} / R {len(wr)}")
    return J, scale
