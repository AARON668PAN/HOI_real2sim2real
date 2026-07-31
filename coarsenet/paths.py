"""Where the robot assets and the OmniRetarget data live.

Everything resolves relative to the project root --- the directory holding
`hoifhli_release/`, `holosoma/` and `data/` --- so a clone works with no editing as
long as the layout in the README is followed. Each path can be overridden with an
environment variable when it is not.

  R2SR_ROBOT             which robot (default: hu_d04; see robots.py)
  R2SR_ROOT              project root (default: three levels above this file)
  R2SR_MODELS            robot URDF/MJCF/meshes
  R2SR_OMNIRETARGET      OmniRetarget_Dataset checkout
  R2SR_RESULTS           where generated trajectories and videos go
  R2SR_RETARGETED        where scripts/batch_retarget.py writes trajectories
"""

import os

_THIS = os.path.dirname(os.path.abspath(__file__))
# .../hoifhli_release/manip/coarsenet/paths.py -> project root is three levels up.
_DEFAULT_ROOT = os.path.abspath(os.path.join(_THIS, "..", "..", ".."))

ROOT = os.environ.get("R2SR_ROOT", _DEFAULT_ROOT)

from manip.coarsenet.robots import SPEC  # noqa: E402  (ROOT must be resolved first)

# The model directory follows whichever robot R2SR_ROBOT selects. R2SR_G1_MODELS is the
# name this knob had while the port was G1-only; still honoured so old shells keep working.
MODELS = os.environ.get(
    "R2SR_MODELS",
    os.environ.get(
        "R2SR_G1_MODELS",
        os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting/models",
                     SPEC["model_dir"]),
    ),
)
OMNIRETARGET = os.environ.get("R2SR_OMNIRETARGET", os.path.join(ROOT, "data/OmniRetarget_Dataset"))
RESULTS = os.environ.get("R2SR_RESULTS", os.path.join(ROOT, "results"))

URDF = os.path.join(MODELS, SPEC["urdf"])
MJCF = os.path.join(MODELS, SPEC["mjcf"])
MJCF_WITH_BOX = os.path.join(MODELS, SPEC["mjcf_with_object"].format(object="largebox"))
ASSETS = os.path.join(MODELS, "assets")


def mjcf_with(object_name):
    """Scene file for the robot holding a given object."""
    return os.path.join(MODELS, SPEC["mjcf_with_object"].format(object=object_name))


ROBOT_OBJECT_DIR = os.path.join(OMNIRETARGET, "robot-object")
# Where scripts/batch_retarget.py writes this robot's own trajectories.
RETARGETED = os.environ.get(
    "R2SR_RETARGETED", os.path.join(ROOT, f"data/{SPEC['model_dir']}_retargeted")
)
LARGEBOX_MESH = os.path.join(OMNIRETARGET, "models/largebox/largebox.obj")


def default_sequence():
    """One retargeted sequence for the checkers, plus whether it needs reordering.

    The published OmniRetarget_Dataset only covers the G1, and its base pose is laid
    out [qw,qx,qy,qz,x,y,z] -- the reverse of MuJoCo's. Anything we retarget ourselves
    is already in MuJoCo order, so the flag travels with the path instead of being
    assumed. Override with R2SR_CHECK_NPZ (treated as already MuJoCo-ordered).
    """
    env = os.environ.get("R2SR_CHECK_NPZ")
    if env:
        return env, False
    local = os.path.join(RETARGETED, "largebox")
    if os.path.isdir(local):
        found = sorted(f for f in os.listdir(local) if f.endswith("_original.npz"))
        if found:
            return os.path.join(local, found[0]), False
    return os.path.join(ROBOT_OBJECT_DIR, "sub3_largebox_003_original.npz"), True


def require(path, hint):
    """Fail with something actionable rather than a bare FileNotFoundError."""
    if not os.path.exists(path):
        raise SystemExit(
            f"missing: {path}\n{hint}\n"
            "Paths resolve from R2SR_ROOT (currently "
            f"{ROOT}); see manip/coarsenet/paths.py to override."
        )
    return path


def check_models():
    return require(
        URDF,
        "Robot models live under holosoma. For HU_D04 run\n"
        "scripts/make_hu_d04_models.py to generate them; the G1's ship with holosoma.",
    )


def check_dataset():
    return require(
        ROBOT_OBJECT_DIR,
        "Download the trajectories (~773 MB):\n"
        "  git lfs install\n"
        "  git clone https://huggingface.co/datasets/omniretarget/OmniRetarget_Dataset "
        f"{OMNIRETARGET}",
    )
