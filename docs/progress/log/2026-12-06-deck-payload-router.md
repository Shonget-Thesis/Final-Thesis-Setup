# 2026-12-06 — Proposal deck updated to the payload router (PRES-004)

The modular deck in `presentation/` moved from the 27 October concept version (per-utterance stopping time, two signals, stopping rule) to the current proposal manuscript on `main`.

## What changed

- 21 slides (was 19). Order follows the paper: Proposal (1–2), Chapter I (3–8), Chapter II (9–10), Chapter III (11–17), Appendix (18–21).
- New slides: conceptual framework (Fig. 1.1), problem statement with RQ1–RQ3 and the B.1 evidence, objectives (general + three specific), architecture (Fig. 3.1), candidate teacher paths with C(k) = 2(k+1) + 1 + (4 − k/2), quantile projection / invariant residual / prompt SNR, routing rule with Props. 3.6–3.9, Learn-Then-Test per path at δ/3 (Prop. 3.10, n ≥ 67), evaluation and robustness, Appendix A sample calculation, Appendix B.1–B.2, Appendix B.3 development run, revision matrix (22 items with locations).
- Rewritten: outline, model at a glance, scope and beneficiaries, Table 2.1 (adaptive computation), research gap, contribution and summary.
- Removed: one-handover, old architecture, where-the-switch-lives, two signals, stopping rule, old calibration, workflow and benchmarks, three old appendix slides.
- `template.html`: `.hat` class for hatted symbols (λ̂, R̂) because the combining circumflex renders displaced in the math fonts.
- `build.py --pdf`: also finds Chrome/Chromium on macOS and Linux and adds `--no-sandbox` when run as root.

## Checks

- `python presentation/build.py --sync-md`: 21 slides, SCRIPT.md synced.
- Every slide screenshotted at 1600×900 after all beats; no console errors, no overflow.
- PDF not re-exported: the workspace cannot reach Google Fonts, so an export here falls back to other fonts. Re-export with `python presentation/build.py --pdf` on a connected machine.

## Notes

- Slide 12 shows 10/13/16 passes and t_k values, labelled as worked in Appendix A; the paper's Chapter 3 itself carries no computed values.
