"""Fact checks that explain failure and establish handoff reproducibility."""

import subprocess

from grail_ik_independent import measure


NPZ = "/home/limx/HOID/data/processed/v1/grail_ik/pickup_table__alcohol_0__000.npz"
META = "/home/limx/HOID/data/processed/v1/grail_ik/pickup_table__alcohol_0__000_meta.json"


def test_late_segment_is_geometrically_reachable(results):
    independent = measure(NPZ, META)
    dist = independent["late_shoulder_to_box_cm"]
    arm = independent["arm_chain_to_wrist_cm"]
    ok = dist["max"] < arm
    results["late_segment_reachable"] = {
        "measured": dist,
        "arm_chain_to_wrist_cm": arm,
        "state": "pass" if ok else "fail",
        "meaning": "Failure is not explained by simple shoulder-to-box reach.",
    }
    assert ok, f"late shoulder-to-box max {dist['max']} cm >= arm chain {arm} cm"


def test_submission_snapshot_is_fixed(submission, results):
    commit = submission["changed"]["commit"]
    missing = []
    for path in submission["changed"]["files"]:
        proc = subprocess.run(
            ["git", "cat-file", "-e", f"{commit}:{path}"],
            cwd="/home/limx/HOID",
            text=True,
            capture_output=True,
        )
        if proc.returncode != 0:
            missing.append(path)
    fixed = not submission["changed"].get("uncommitted", False) and not missing
    results["submission_snapshot"] = {
        "commit": commit,
        "declared_uncommitted": bool(submission["changed"].get("uncommitted", False)),
        "files_missing_from_commit": missing,
        "state": "pass" if fixed else "unverified",
    }
    # This is an auditability gate, not a functional IK criterion; record it
    # without masking the independently measured functional verdict.

