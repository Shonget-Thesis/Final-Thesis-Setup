# Rhenel's modular prototype merged into main, code only (2026-12-10)

Task: `PROTO-004` (`review`, owner: Rhenel Jhon R. Sajol). Requested by Mark Vincent D. Limpahan.

## What changed

- The whole `code/` tree was taken from `rhnl-3` at `2831920` (PR #30, "Split the prototype by Chapter 3 architecture
  component"). Main had not changed anything under `code/` since the branch point `531a26a`, so no code was
  overwritten. This brings in:
  - the modular prototype at [code/scheduling/prototype/](../../../code/scheduling/prototype/README.md)
    (`backbone/`, `router/`, `calibration/`, `schedule.py`, `pipeline.py`, `MATH_GUIDE.md`), replacing
    `code/prototype/`;
  - the new prototype tests (`test_prototype_router.py`, `test_prototype_calibration.py`,
    `test_prototype_pipeline.py`) in place of `test_prototype_snr_invariant.py` and `test_prototype_snr_drift.py`;
  - the import fixes in the 14 `code/analysis/` screens and the updated `ltt_sim.py`.
- Rhenel's work log for the split ([2026-12-05 log](2026-12-05-prototype-modular-architecture.md)) was brought over.
- `tasks.json`: `PROTO-001`, `PROTO-002` and `PAPER-016` take `rhnl-3`'s prototype-path updates; `PROTO-004` added.

## What was not merged

- PR #30's rewrite of `paper/chapters/appendices.tex` and its `paper/revision-matrix.tex` edits (`PAPER-022`) were
  left out at the requester's request, so main keeps the appendices and revision matrix used at the December 7 proposal
  defense. The Appendix A and C updates named in `PROTO-004`'s acceptance criterion are therefore not on main. The
  Appendix A value Rhenel corrected ($0.0264$) is already correct on main.
- The requester's end-design prototype (PR #29, `prototype/end-design`) and the earlier copy of Rhenel's relocation
  (PR #28, `code/rhnl-3-prototype-move`) were closed without merging. Both branches are kept.

## Checks run

- `python -m unittest discover -s code/tests` (system Python, no PyTorch): 465 tests OK, 14 skipped, the same counts
  as Rhenel's log.
- `python -m unittest discover -s code/tests -p "test_prototype_*.py"`: 36 tests OK, 9 skipped (PyTorch tests).
- `python scripts/check_workspace.py`: see the pull request.
- Not run here: generation on the real DMOSpeech 2 weights (no checkpoints in this environment); Rhenel's log reports
  it bitwise equal to the previous engine. The paper was not rebuilt because no manuscript file changed.

## Remaining

- Decide whether any of PR #30's appendix edits should go into the manuscript for the final defense.
