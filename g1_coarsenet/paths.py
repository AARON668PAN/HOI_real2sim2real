"""Where the G1 assets and the OmniRetarget data live.

Everything resolves relative to the project root --- the directory holding
`hoifhli_release/`, `holosoma/` and `data/` --- so a clone works with no editing as
long as the layout in the README is followed. Each path can be overridden with an
environment variable when it is not.

  R2SR_ROOT              project root (default: two levels above hoifhli_release)
  R2SR_G1_MODELS         G1 URDF/MJCF/meshes
  R2SR_OMNIRETARGET      OmniRetarget_Dataset checkout
  R2SR_RESULTS           where generated trajectories and videos go
"""

import os

_THIS = os.path.dirname(os.path.abspath(__file__))
# .../hoifhli_release/manip/g1/paths.py -> project root is four levels up.
_DEFAULT_ROOT = os.path.abspath(os.path.join(_THIS, "..", "..", ".."))

ROOT = os.environ.get("R2SR_ROOT", _DEFAULT_ROOT)

from manip.g1.robots import SPEC  # noqa: E402  (ROOT must be resolved first)

# The model directory follows whichever robot R2SR_ROBOT selects. R2SR_G1_MODELS still
# overrides it, so the original knob keeps working.
G1_MODELS = os.environ.get(
    "R2SR_G1_MODELS",
    os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting/models",
                 SPEC["model_dir"]),
)
MODELS = G1_MODELS
OMNIRETARGET = os.environ.get("R2SR_OMNIRETARGET", os.path.join(ROOT, "data/OmniRetarget_Dataset"))
RESULTS = os.environ.get("R2SR_RESULTS", os.path.join(ROOT, "results"))

G1_URDF = os.path.join(G1_MODELS, SPEC["urdf"])
G1_MJCF = os.path.join(G1_MODELS, SPEC["mjcf"])
G1_MJCF_WITH_BOX = os.path.join(G1_MODELS, SPEC["mjcf_with_object"].format(object="largebox"))
URDF, MJCF = G1_URDF, G1_MJCF


def mjcf_with(object_name):
    """Scene file for the robot holding a given object."""
    return os.path.join(G1_MODELS, SPEC["mjcf_with_object"].format(object=object_name))
G1_ASSETS = os.path.join(G1_MODELS, "assets")

ROBOT_OBJECT_DIR = os.path.join(OMNIRETARGET, "robot-object")
# Where scripts/batch_retarget.py writes this robot's own trajectories.
RETARGETED = os.environ.get(
    "R2SR_RETARGETED", os.path.join(ROOT, f"data/{SPEC['model_dir']}_retargeted")
)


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
LARGEBOX_MESH = os.path.join(OMNIRETARGET, "models/largebox/largebox.obj")


def require(path, hint):
    """Fail with something actionable rather than a bare FileNotFoundError."""
    if not os.path.exists(path):
        raise SystemExit(
            f"missing: {path}\n{hint}\n"
            "Paths resolve from R2SR_ROOT (currently "
            f"{ROOT}); see manip/g1/paths.py to override."
        )
    return path


def check_models():
    return require(
        G1_URDF,
        "Robot models live under holosoma. For the G1 they ship with the repo; for\n"
        "HU_D04 run scripts/make_hu_d04_models.py to generate them.",
    )


def check_dataset():
    return require(
        ROBOT_OBJECT_DIR,
        "Download the trajectories (~773 MB):\n"
        "  git lfs install\n"
        "  git clone https://huggingface.co/datasets/omniretarget/OmniRetarget_Dataset "
        f"{OMNIRETARGET}",
    )
