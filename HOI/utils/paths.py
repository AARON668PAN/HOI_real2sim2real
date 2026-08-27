"""Asset and data paths for HOID, all resolved relative to this package.

Robot models live inside the repo under retargeting/models/ (they travel with
the repo); legacy data (hu_d04_retargeted etc.) is looked up one level above
HOID. Environment overrides:
  R2SR_ROBOT       robot selection (default hu_d04; see robots.py)
  R2SR_MODELS      robot URDF/MJCF directory
  R2SR_CHECK_NPZ   retargeted sequence used by the self-checks
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # HOID/
LEGACY = os.path.dirname(ROOT)                              # old repo root (transition-era data)

from .robots import SPEC  # noqa: E402

MODELS = os.environ.get(
    "R2SR_MODELS", os.path.join(ROOT, "retargeting/models", SPEC["model_dir"]))
URDF = os.path.join(MODELS, SPEC["urdf"])
MJCF = os.path.join(MODELS, SPEC["mjcf"])
MJCF_WITH_BOX = os.path.join(MODELS, SPEC["mjcf_with_object"].format(object="largebox"))
RESULTS = os.path.join(ROOT, "experiments/results")


def mjcf_with(object_name):
    """Scene file for the robot holding a given object."""
    return os.path.join(MODELS, SPEC["mjcf_with_object"].format(object=object_name))


def default_sequence():
    """One retargeted sequence for the self-checks. Returns (path, needs_reorder)."""
    env = os.environ.get("R2SR_CHECK_NPZ")
    if env:
        return env, False
    fixture = os.path.join(ROOT, "tests/fixtures/sub10_largebox_000_original.npz")
    if os.path.exists(fixture):
        return fixture, False
    local = os.path.join(LEGACY, "data/hu_d04_retargeted/largebox")
    if os.path.isdir(local):
        found = sorted(f for f in os.listdir(local) if f.endswith("_original.npz"))
        if found:
            return os.path.join(local, found[0]), False
    raise SystemExit("no check sequence: set R2SR_CHECK_NPZ or provide data/hu_d04_retargeted")


def require(path, hint):
    if not os.path.exists(path):
        raise SystemExit(f"missing: {path}\n{hint}")
    return path


LARGEBOX_MESH = os.path.join(ROOT, "retargeting/models/largebox/largebox.obj")


def check_models():
    return require(URDF, "robot models should live under HOID/retargeting/models/ (they travel with the repo)")
