"""模板：一个 criterion 一个 test。复制到 acceptance/stages/<stage>/tests/test_*.py 后启用。
（本文件在 _template/ 下，不在任何 stage 的 tests/ 里，pytest 不会当测试跑。）"""
import json
import subprocess
import sys

import pytest

from conftest import claim   # conftest.py 由 pytest 自动加载；claim() 是里面的辅助函数


def _record(results, key, claimed, measured, tol, op, target):
    ok = {"<=": measured <= target, ">=": measured >= target}[op]
    results[key] = {"claimed": claimed, "measured": measured, "tol": tol,
                    "match": abs(measured - claimed) <= tol, "state": "pass" if ok else "fail"}
    return results[key]


def test_palm_surf_med_cm(submission, results):
    """复现性：重跑 Claude 的测量命令，和 claim 对上，再按 Codex 定的阈值判定。"""
    cmd = submission["verify"]["commands"][-1]            # 例：metrics 脚本 --json
    out = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=submission.get("repo", "/home/limx/HOID"))
    measured = json.loads(out.stdout.strip().splitlines()[-1])["palm_surf_med_cm"]
    r = _record(results, "palm_surf_med_cm", claim(submission, "palm_surf_med_cm", subject="IK v2"),
                measured, tol=0.05, op="<=", target=2.0)
    assert r["match"], f"claimed {r['claimed']} vs measured {measured}: mismatch"
    assert r["state"] == "pass", f"{measured} cm > 2.0 cm"


@pytest.mark.slow
def test_resolve_is_deterministic(submission):
    """重解算一条，qpos 应逐位相等（解算是确定性的）。"""
    ...
