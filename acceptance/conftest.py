"""Shared fixtures for Codex's acceptance tests (acceptance/stages/<stage>/tests/). Read-only access to the repo."""
import json
import os
import sys

import pytest

ACCEPT = os.path.dirname(os.path.abspath(__file__))
HOID = os.path.dirname(ACCEPT)
LIB = os.path.join(ACCEPT, "lib")            # Codex's own metric implementations
for _p in (HOID, LIB):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: re-solves or renders; skipped unless -m slow")


def pytest_collection_modifyitems(config, items):
    if config.getoption("-m"):
        return
    skip = pytest.mark.skip(reason="slow: run with -m slow")
    for it in items:
        if "slow" in it.keywords:
            it.add_marker(skip)


@pytest.fixture(scope="session")
def hoid():
    return HOID


@pytest.fixture
def submission(request):
    """submission.json of the stage named by the test's parent directory."""
    stage_dir = os.path.dirname(os.path.dirname(str(request.fspath)))     # …/stages/<stage>/tests/x.py
    with open(os.path.join(stage_dir, "submission.json"), encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def results(request):
    """Dict that gets written to acceptance/<stage>/verify/results.json at teardown."""
    stage_dir = os.path.dirname(os.path.dirname(str(request.fspath)))
    out_dir = os.path.join(stage_dir, "verify")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "results.json")
    if os.path.isfile(path) and os.path.getsize(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = {}
    yield data
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
        f.write("\n")


def claim(sub, key, subject=None):
    """Look up a claimed value; `subject` narrows when several subjects share a key."""
    for c in sub["claims"]:
        if c["key"] == key and (subject is None or subject in c.get("subject", "")):
            return c["value"]
    raise KeyError(f"no claim {key!r} for subject {subject!r}")
