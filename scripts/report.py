"""Compatibility shim. The real builder now lives in the openResult kit:

    /home/limx/Weekly_report/openResult/kit/report.py

It moved out of this repo because it was never project-specific -- the weekly report and
any future project need the same renderer, and keeping a second copy here would have
guaranteed the two drift. This file re-exports it so the existing `report_*.py` scripts
in this directory keep working unchanged.

New pages should not import this. Acceptance pages go through
`openResult/kit/acceptance.py`; see `openResult/README.md` for the standard.
"""

import importlib.util
import os
import sys

KIT = "/home/limx/Weekly_report/openResult/kit"
if not os.path.isdir(KIT):
    raise SystemExit(f"openResult kit not found at {KIT}\n"
                     "  report.py moved there; clone or mount it before building reports.")
if KIT not in sys.path:
    sys.path.insert(0, KIT)

_spec = importlib.util.spec_from_file_location("_openresult_report",
                                               os.path.join(KIT, "report.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

CSS = _mod.CSS
Report = _mod.Report
page_title = _mod.page_title
mtime = _mod.mtime


def write_index(out_dir):
    """Old single-level API, kept for the historical scripts that call it.

    They pass `<repo>/openResults/reports`; the index is now built one level up, over the
    whole project directory, so it can also pick up the json verdict sidecars.
    """
    import index as _index  # noqa: PLC0415 -- resolved via KIT on sys.path

    project = os.path.dirname(os.path.abspath(out_dir.rstrip("/")))
    return _index.project_index(project)
