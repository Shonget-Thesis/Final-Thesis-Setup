# Prototype checked against Chapter 3 and split by architecture component (2026-12-05)

Task: `PROTO-004` (`review`, owner: Rhenel Jhon R. Sajol).

## Context

The local CPU prototype in [code/scheduling/prototype/](../../../code/scheduling/prototype/README.md) was two large
files (`engine.py` for the networks and the generation loop, `snr_invariant.py` for the router and the threshold
test). The question was whether it implements the Chapter 3 method, and whether the code could be organized like the
architecture figure so that a panel member reading it can find each component.

## Correctness review against Chapter 3

- **Generation path (correct).** Prompt SNR estimate, one-pass student draft $s_0=\varepsilon_0+g(\varepsilon_0,0)$,
  guided Euler teacher steps on the 8-interval sway grid to $t_4=0.2929$ with the endpoint estimate $\hat x_1$,
  quantile projection $Q(\hat x_1,s_0)$ with the draft's prompt frames, invariant residual $r$, the routing rule
  ($Q$ if $\hat S<20$ dB or $r>\lambda_r$, else $\hat x_1$), and the student restarted at $j=2$: all matched the
  chapter and the T4 runner code (`code/colab/run_invariant_residual.py`, `run_method_comparison.py`). Only the
  four-step path could be run.
- **Calibrator (did not match; now does).** The prototype's "Learn-Then-Test" was the feasibility pilot's test: it
  bounds unnecessary projections of clean prompts ($n=30$, $\alpha=0.15$ or $0.10$, $\lambda$ tested from $\infty$
  downward), and the page called its thresholds "LTT certified". Chapter 3's calibrator bounds excess quality failures
  against the released system over all conditions, tests $\Lambda=\{0.00,\dots,1.00\}$ in ascending order per path at
  $\delta/|\mathcal K|$, selects the least costly path, and falls back to the released system. That calibrator was not
  implemented.
- **Analysis screens (broken).** 14 scripts in `code/analysis/` still imported from the pre-relocation path
  `code/prototype` and the old module names.
- **Appendix A (wrong number).** $P(\mathrm{Bin}(200,0.05)\le 4)$ was printed as $0.0287$; the exact value is
  $0.026446800009$ (now $0.0264$; the accept/stop decision at $\delta/3=0.0333$ is unchanged).

## What changed

- **One folder per component group, one file per component** (README has the architecture-to-code map and the
  component table):
  - `schedule.py`: sway grids, candidate paths $\mathcal K=\{2,4,6\}$, restart index, student finishing times, cost
    $C(k)=10,13,16$; released system 21, paper configuration 30.
  - `backbone/` (frozen networks, PyTorch): `loader.py`, `duration_predictor.py`, `conditioning.py`, `teacher.py`
    (any path $k$, with a per-step callback), `student.py` (`draft`, `finish`), `vocoder.py`.
  - `router/` (NumPy only, never imports the model): `prompt_snr.py`, `quantile_projection.py`,
    `invariant_residual.py`, `routing_rule.py`. Arguments now follow the chapter's order, $Q(\hat x_1,s_0)$ and
    $r(\hat x_1,s_0)$.
  - `calibration/` (NumPy only): `failure_rule.py` (WER > 12.5 % or SIM < $s_{\min}$ or UTMOS < $u_{\min}$, floors
    at the 5th percentile, excess-failure indicator), `learn_then_test.py` (Chapter 3's algorithm: exact binomial
    p-values, fixed-sequence test per path, least-cost selection, `None` = released system, minimum size 67),
    `development_presets.py` (the pilot's thresholds 0.3416/0.3816/0.3400/10.0, now labelled development presets,
    and the pilot test that produced them).
  - `pipeline.py` (renamed from `engine.py`): joins backbone and router in the order of the chapter's generation
    algorithm; the teacher path is now a parameter (`cli.py --path 2|4|6`).
  - `examples.py`: development speakers, prompt degradations, WAV encoding (no PyTorch).
  - `snr_invariant.py` removed (its contents are in `router/` and `calibration/development_presets.py`).
  - `snr_drift.py` (the concept-defense SNR + drift stopping rule of Appendix D) removed at the requester's request:
    the payload router does not use it, and the same rule remains in maintained code in `code/scheduling/sampler.py`
    (`estimate_prompt_snr`, `compute_stabilization_drift`, `evaluate_handover_policy`). Recover the prototype copy
    from git history at `adbd47a` (`code/scheduling/prototype/snr_drift.py`).
  - The leftover `code/prototype/` folder (only git-ignored `__pycache__` files from before the move to
    `code/scheduling/prototype/`) was deleted.
  - `MATH_GUIDE.md` (renamed from `SNR_INVARIANT_MATH_GUIDE.md`) maps each function to its formula, with Appendix A's
    worked band.
- **Interfaces:** `server.py` and `cli.py` use the new modules; the JSON contract of `web/index.html` is unchanged
  (the page was not edited). The status reports the path and the candidate paths. The README's suggested demo
  pointed at example `#38`, but the speaker and recorded numbers in its table are example `#45`
  (`common_voice_en_203357-common_voice_en_203358`); corrected in the README and `cli.py`.
- **Tests:** `test_prototype_snr_invariant.py` → [test_prototype_router.py](../../../code/tests/test_prototype_router.py);
  new [test_prototype_calibration.py](../../../code/tests/test_prototype_calibration.py) and
  [test_prototype_pipeline.py](../../../code/tests/test_prototype_pipeline.py);
  `test_prototype_snr_drift.py` removed with the module it tested (the router tests still check the SNR estimate
  against `code/scheduling/sampler.py`). The evidence lists of `PROTO-001`, `PROTO-002` and `PAPER-016` no longer
  name the two removed files, and their validations carry a dated note.
- **Analysis screens:** the 14 scripts in `code/analysis/` import from `code/scheduling/prototype` and the new
  modules (`examples`, `pipeline.Pipeline`, `router.prompt_snr`, `decode`).
- **Manuscript ([appendices.tex](../../../paper/chapters/appendices.tex)):** Appendix A value $0.0287\to0.0264$
  (equation and Table A.2). Appendix C now describes the modular code and the selectable paths instead of
  `snr_invariant.py`/`engine.py`, and its last paragraph no longer states that the pre-experiment checks of
  Section 3 "tools" have been run: it says which four the prototype's CPU tests cover and that repeatability and
  fallback reproduction remain to be run on the T4.
- **Progress records:** evidence paths of `PROTO-001`, `PROTO-002` and `PAPER-016` re-pointed to the new files; four
  dead links in `STATUS.md` replaced.

## Equivalence with the previous engine on the real model

Old code = `engine.py`, `snr_invariant.py`, `snr_drift.py` at `adbd47a` (extracted with `git show`, `ROOT` adjusted
for the copy location). Both ran on the same DMOSpeech 2 weights (loaded once by the new loader and shared; the loader
code was moved without change), CPU, 11 threads, development example `#38`
(`common_voice_en_19845853-common_voice_en_19845856`, seed `1184759464`), default preset $\lambda_r=0.3416$, with the
released-system comparison on.

| Condition | $\hat S$ (dB) | $r$ | Choice | Passes | Output audio | Released-system audio | Unprojected teacher-payload audio | Per-step $r$ and band residuals |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `clean` | 48.456 | 0.26194 | teacher payload | 13 | bitwise equal | bitwise equal | not produced (teacher payload chosen) | equal |
| `gauss25` | 27.860 | 0.56523 | projection | 13 | bitwise equal | bitwise equal | bitwise equal | equal |

New paths on the same example (`clean`): $k=2$ gives $r=0.25030$ in 10 passes, $k=6$ gives $r=0.26793$ in 16
passes; the six-step run's $r$ at $t_2$ and $t_4$ equals the two-step and four-step runs' values exactly. These CPU
values are not expected to equal the T4 records (`EXP-034` has $r=0.2731$ and $0.5427$ for this speaker); they are
not results. The script and its JSON report stayed in the session scratchpad and were not committed.

## Checks run

- `.venv\Scripts\python -m unittest discover -s code/tests -p "test_prototype_*.py"`: 36 tests OK (44 before the
  SNR + drift test was removed).
- `python -m unittest discover -s code/tests -p "test_prototype_*.py"` (system Python, no PyTorch): 36 tests OK, 9
  skipped.
- `python -m unittest discover -s code/tests` (system Python): 465 tests OK, 14 skipped (473 and 15 before the
  removal).
- The calibrator reproduces Chapter 3's numbers (minimum size 67, and 45 for one path; Table "calibration size"),
  agrees with `code/analysis/ltt_sim.py`'s `ltt_select` on ten resampled calibration sets, and on the pilot's 240
  $k=4$ records counts 9 excess failures at $\lambda=0$ and 14 at $\lambda=1$; with 30 speakers it selects nothing.
- The 14 analysis screens import without error in `.venv` (they were not rerun).
- `python scripts/render_progress.py`, `python scripts/check_workspace.py`, the full
  `python -m unittest discover -s code/tests`, and `latexmk -g -pdf -interaction=nonstopmode -halt-on-error -Werror
  main.tex` in `paper/`: see the `PROTO-004` validation in `tasks.json` for the results of this handover.

## Remaining blockers

- The page still shows the experiment records' labels (`CPH8`, `CPQH`, `W8`); the README explains them.
- The calibrator has only been run on synthetic records, the Appendix B simulation and the pilot's 30 speakers; the
  calibration split's recorded outcomes for all three paths do not exist yet (`EVAL-002`/`EVAL-030`).
- The repeatability and fallback-reproduction checks of Section 3 "tools" remain for the T4 setup; the prototype has
  no fallback branch.
- A separate redesign of the same prototype is on `origin/prototype/end-design` (`46e15b4`, 2026-11-29, by
  `mrkurydrug`, task `PROTO-003` there: plain-language page, per-path thresholds from `calibration.json`,
  released-system fallback, mock server). It edits `engine.py`, `snr_invariant.py`, `server.py` and `web/index.html`,
  which this change renames, splits or removes, so merging the two needs a reconciliation decision by the team. This
  task was numbered `PROTO-004` to avoid a duplicate ID.
- The README's held-out column (`EXP-035`, 30 unseen speakers: clean flags, spectral prompts caught, UTMOS) comes from
  the 2026-11-18 log; no `EXP-035` result files are committed on any branch (the experiment folder holds only its
  README and preregistration), so those figures cannot be checked from the repository.
- Changes are unreviewed by the team and the adviser.
