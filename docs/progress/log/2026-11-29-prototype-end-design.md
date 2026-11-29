# Prototype redesigned as an end prototype of the Chapter 3 router (2026-11-29)

Task: `PROTO-003` (`review`, owner: Mark Vincent D. Limpahan).

## Why

The prototype ([code/scheduling/prototype/](../../../code/scheduling/prototype/README.md)) matched Chapter 3's routing rule (Q if the prompt SNR is below the gate or r is above the threshold), but its page and back end still described the November development runs: path k = 4 only, threshold presets from EXP-034 (a clean false-flag risk at alpha = 0.15, delta = 0.10, n = 30) instead of Chapter 3's per-path threshold on excess failures, a comparison with the removed 30-pass paper configuration, internal codes (CPH8, CPQH, W8, P25, EXP-034, gauss25) and recorded T4 results. Mark asked for a look suited to an end prototype: one input to speech at a lower cost, with a plain reason.

## What changed

- **Page ([web/index.html](../../../code/scheduling/prototype/web/index.html)), single column, presentation design tokens kept:** voice and text (sample speaker or upload; "add damage to the prompt" chips with the paper's conditions in plain words); a pipeline strip with the boxes of Figure 3.1 lit live; the output with passes, saving against 21 and time; a "Why this result" card (prompt SNR against the gate, residual against the path's threshold, and the decision in one sentence); and a folded details panel with side-by-side listening (released system and the payload not chosen), the path selector (k = 2, 4, 6; 10, 13, 16 passes; default k = 4) and the calibration in use. Internal codes, threshold presets, the paper configuration, the EXP-034/035 footer and recorded results are removed.
- **Paths ([snr_invariant.py](../../../code/scheduling/prototype/snr_invariant.py)):** `PATHS`, `path_passes` (C(k) = 2(k+1) + 1 + (4 - k/2)), `path_commit_time` (t_k = 1 - cos(pi k / 16)), `path_restart_taus` (student restart at j = k/2) and `path_info`; existing constants and functions unchanged.
- **Thresholds ([calibration.py](../../../code/scheduling/prototype/calibration.py)):** read per path from `calibration.json` (or `PROTOTYPE_CALIBRATION`), with `null` meaning no accepted threshold, in which case the path falls back to the released system as in the router algorithm of Chapter 3. Until the Chapter 4 calibration produces that file, every path uses the development threshold from the path k = 4 development run (0.342) and the page says "Not yet calibrated". No calibration result is invented.
- **Engine ([engine.py](../../../code/scheduling/prototype/engine.py)):** `Engine.synthesize_path` runs teacher Steps 0..k, the draft, the routing and the student finish for any k in {2, 4, 6}, or the released system when the threshold is none; the earlier `synthesize` is kept.
- **Server ([server.py](../../../code/scheduling/prototype/server.py)) and terminal mode ([cli.py](../../../code/scheduling/prototype/cli.py)):** take a path k and the calibrated threshold; EXP-034 records and presets removed from the API.
- **Mock ([mock_server.py](../../../code/scheduling/prototype/mock_server.py), `start_mock.bat`):** the same API with six made-up speakers, placeholder tones and illustrative SNR and residual values per condition, Python standard library only, so the page can be designed without the environment or the 4.3 GB checkpoints. The page shows a banner saying nothing is a result.
- **Shared names ([conditions.py](../../../code/scheduling/prototype/conditions.py))**, README rewritten, requirements path fixed.

## Checks run

- `python -m unittest discover -s code/tests`: all pass (prototype tests updated: path costs and restart times against Chapter 3's formulas, calibration file and fallback, mock agrees with the router module, server status, page tokens).
- A stand-in model (random tensors, counting forward passes) drove `Engine.synthesize_path` on every path with the gate closed, the residual tripped, a clean pass and no threshold: the counted passes equal C(k) (10, 13, 16) and 21 for the fallback, and each case takes the intended payload. The real DMOSpeech 2 model was not run here (no checkpoints in this environment).
- The page was rendered in Chrome against the mock at 1280 px and 390 px: default state, a run on light hiss with comparison, a gate-closed run on path k = 2 and a fallback path with a test calibration file. No console errors.
- `server.py` started without the model reports the missing files on the page.
- `python scripts/check_workspace.py`.

## Remaining

- Run the real prototype on a machine with the checkpoints to confirm a full synthesis on each path.
- `calibration.json` will come from the Chapter 4 calibration; the page will then show the calibrated thresholds.
- Background babble is not offered (needs DEMAND).
