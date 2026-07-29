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

G1_MODELS = os.environ.get(
    "R2SR_G1_MODELS",
    os.path.join(ROOT, "holosoma/src/holosoma_retargeting/holosoma_retargeting/models/g1"),
)
OMNIRETARGET = os.environ.get("R2SR_OMNIRETARGET", os.path.join(ROOT, "data/OmniRetarget_Dataset"))
RESULTS = os.environ.get("R2SR_RESULTS", os.path.join(ROOT, "results"))

G1_URDF = os.path.join(G1_MODELS, "g1_29dof.urdf")
G1_MJCF = os.path.join(G1_MODELS, "g1_29dof.xml")
G1_MJCF_WITH_BOX = os.path.join(G1_MODELS, "g1_29dof_w_largebox.xml")
G1_ASSETS = os.path.join(G1_MODELS, "assets")

ROBOT_OBJECT_DIR = os.path.join(OMNIRETARGET, "robot-object")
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
        "The G1 models ship with holosoma. Clone it next to hoifhli_release:\n"
        "  git clone https://github.com/amazon-far/holosoma.git",
    )


def check_dataset():
    return require(
        ROBOT_OBJECT_DIR,
        "Download the trajectories (~773 MB):\n"
        "  git lfs install\n"
        "  git clone https://huggingface.co/datasets/omniretarget/OmniRetarget_Dataset "
        f"{OMNIRETARGET}",
    )
