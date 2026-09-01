"""Reproduce every submitted metric from the worker's measurement entry point."""

import json
import os
import subprocess

import pytest


ROOT = "/home/limx/HOID"
META = "data/processed/v1/grail_ik/pickup_table__alcohol_0__000_meta.json"
V2 = "data/processed/v1/grail_ik/pickup_table__alcohol_0__000.npz"
CASES = {
    "A robot-only": [
        "data/processed/v1/grail/pickup_table__alcohol_0__000.npz",
        "--box-from",
        V2,
    ],
    "IK v1": ["data/processed/v1/grail_ik_v1/pickup_table__alcohol_0__000.npz"],
    "IK v2": [V2],
}


def _claim(submission, subject_prefix, key):
    for item in submission["claims"]:
        if item["subject"].startswith(subject_prefix) and item["key"] == key:
            return float(item["value"])
    raise KeyError((subject_prefix, key))


@pytest.fixture(scope="module")
def reproduced():
    env_python = "/home/limx/miniforge3/envs/hoi/bin/python"
    out = {}
    for subject, args in CASES.items():
        command = [
            env_python,
            "draft_scripts/grail_ik_metrics.py",
            "--npz",
            args[0],
            "--meta",
            META,
            *args[1:],
            "--json",
        ]
        proc = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=True)
        out[subject] = json.loads(proc.stdout.strip().splitlines()[-1])
    return out


def test_all_claims_reproduce(submission, results, reproduced):
    tolerances = {
        "palm_surf_med_cm": 0.05,
        "palm_surf_p90_cm": 0.05,
        "palm_surf_min_cm": 0.05,
        "palm_angle_med_deg": 0.1,
        "hand_pen_min_cm": 0.05,
        "joint_speed_max_rad_s": 0.05,
        "sole_z_min_cm": 0.05,
    }
    mismatches = []
    recorded = {}
    for subject, measured in reproduced.items():
        recorded[subject] = {}
        for key, tol in tolerances.items():
            claimed = _claim(submission, subject, key)
            value = float(measured[key])
            match = abs(value - claimed) <= tol
            recorded[subject][key] = {
                "claimed": claimed,
                "measured": value,
                "tol": tol,
                "match": match,
            }
            if not match:
                mismatches.append(f"{subject}/{key}: {claimed} vs {value}")
    results["reproduction"] = {
        "state": "pass" if not mismatches else "mismatch",
        "method": "worker metric CLI rerun on submitted artifacts",
        "subjects": recorded,
    }
    assert not mismatches, "; ".join(mismatches)

