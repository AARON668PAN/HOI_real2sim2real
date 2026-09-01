"""Acceptance criteria measured independently with MuJoCo scene kinematics."""

import pytest

from grail_ik_independent import measure


NPZ = "/home/limx/HOID/data/processed/v1/grail_ik/pickup_table__alcohol_0__000.npz"
META = "/home/limx/HOID/data/processed/v1/grail_ik/pickup_table__alcohol_0__000_meta.json"
CLAIMS = {
    "palm_surf_med_cm": 7.85,
    "palm_angle_med_deg": 139.8,
    "hand_pen_min_cm": -6.99,
    "joint_speed_max_rad_s": 5.8,
    "sole_z_min_cm": -0.5,
}
CRITERIA = {
    "palm_surf_med_cm": ("<=", 2.0, 0.10),
    "palm_angle_med_deg": ("<=", 20.0, 0.5),
    "hand_pen_min_cm": (">=", -0.5, 0.10),
    "joint_speed_max_rad_s": ("<=", 6.0, 0.05),
    "sole_z_min_cm": (">=", -1.0, 0.05),
}


@pytest.fixture(scope="module")
def independent():
    return measure(NPZ, META, include_series=True)


def _record_and_assert(results, independent, key):
    op, target, tol = CRITERIA[key]
    measured = float(independent[key])
    ok = measured <= target if op == "<=" else measured >= target
    match = abs(measured - CLAIMS[key]) <= tol
    state = "pass" if ok else "fail"
    if not match:
        state = "mismatch"
    results[key] = {
        "claimed": CLAIMS[key],
        "measured": measured,
        "tol": tol,
        "match": match,
        "op": op,
        "target": target,
        "state": state,
        "method": independent["method"],
    }
    results["segments"] = {
        "early": independent["early_segment"],
        "late": independent["late_segment"],
    }
    results["series_every_4_frames"] = independent["series_every_4_frames"]
    assert match, f"claim mismatch: {CLAIMS[key]} vs independent {measured}"
    assert ok, f"{key}: independent {measured} does not satisfy {op} {target}"


def test_palm_surf_med_cm(results, independent):
    _record_and_assert(results, independent, "palm_surf_med_cm")


def test_palm_angle_med_deg(results, independent):
    _record_and_assert(results, independent, "palm_angle_med_deg")


def test_hand_pen_min_cm(results, independent):
    _record_and_assert(results, independent, "hand_pen_min_cm")


def test_joint_speed_max_rad_s(results, independent):
    _record_and_assert(results, independent, "joint_speed_max_rad_s")


def test_sole_z_min_cm(results, independent):
    _record_and_assert(results, independent, "sole_z_min_cm")

