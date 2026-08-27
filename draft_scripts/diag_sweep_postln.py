"""diag_lr_sweep with one change: flip the encoder layers back to post-LN at
runtime (norm_first=False; identical weights, different computation order).
If this stays clean on omomo_carry where pre-LN explodes at ~190, the pre-LN
switch is pinned as the trigger."""
import runpy, sys, types
import torch

sys.argv = ["diag_sweep_postln.py"] + sys.argv[1:]

import os
_HOID = os.path.expanduser("~/projects/HOID")
sys.path.insert(0, _HOID)
from HOI.model import coarsenet

_orig = coarsenet.OliCoarseNet

class PostLNCoarseNet(_orig):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        for l in self.denoise_fn.encoder.layers:
            l.norm_first = False

coarsenet.OliCoarseNet = PostLNCoarseNet
runpy.run_path(os.path.join(_HOID, "draft_scripts/diag_lr_sweep.py"),
               run_name="__main__")
