"""Shelved retargeting code (2026-08-27): everything GRAB/ParaHome-specific.

Shelved with the corpora themselves (see data/pending/README.md): hand
placement inaccurate, clips too short, motion too fast. Kept importable so
the pending data remains processable; nothing in the production chain
(select_omomo -> solve_corpus -> carve_corpus -> dataset.build) imports this
package.

    loaders/grab.py, loaders/parahome.py        source-dataset decoders
    scripts/select_grab.py, select_parahome.py  window selection policies
    scripts/export_windows.py                   windows/ materialiser (a QA
                                                layer only grab/parahome used)
    scripts/after_solve_train.py                mixed-pack orchestration from
                                                the carry3 era, superseded

To resume a corpus: `git mv` its files back, restore the loaders/__init__
entry and the carve_corpus POLICY row, and move its data out of data/pending/.
"""
