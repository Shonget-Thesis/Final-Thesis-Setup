# Proposal-defense revisions and compliance matrix (2026-12-10)

Task: `PAPER-023` (`review`, owner: Mark Vincent D. Limpahan). Requested by Mark Vincent D. Limpahan.

## Source of the comments

The panel's comments from the December 7, 2026 proposal defense (Ms. Marylene S. Eder, chair and adviser; Dr. Maricel
A. Esclamado; Ms. Cheryll S. Pagal; Dr. Paul Joseph M. Estrera; approved, subject to revisions), taken from the
open-forum and debrief recordings (minutes and summarized transcript kept with the team's supplementary documents),
and the four comments written on the approved manuscript cover. The order of questioning (Pagal, Estrera, Esclamado,
Eder) was given by the requester. The defended state is preserved on the branch `archive/proposal-defense-2026-12-07`.

## Manuscript changes

Chapter 1 ([01-introduction.tex](../../../paper/chapters/01-introduction.tex)):

- Teacher and student defined as neural networks (F5-TTS and the DMOSpeech 2 generator) at their first mention.
- New closing paragraph of the Background: the 21-pass breakdown (18 teacher, 3 student), the costs of the three
  paths (10, 13, 16 passes; 52%, 38%, 24% fewer), adaptivity in the payload only, and the contribution stated plainly.
- Problem Statement: root-cause analysis with Table 1.1 (observed problem, root cause, what the study does, RQ).
- Specific objectives and the general objective shortened without changing their content.
- Conceptual Framework moved after the Objectives (order: Background, Problem Statement, Objectives, Conceptual
  Framework, Significance, Scope, Definition of Terms); its text now states that it is an abstract view and points to
  Figure 3.1 for the full architecture. The figure itself is unchanged.
- Scope: no denoising, no training data; each input is one sentence (prompt recording with transcript, target text).

Chapter 3 ([03-methodology.tex](../../../paper/chapters/03-methodology.tex)):

- Reader's guide at the start of the chapter.
- Table 3.1, claims of the study (six claims; two proved, four tested on data) with the test and section for each.
- Table 3.3, what the method changes in the released system, with a lead paragraph (process: teacher path, draft,
  payload choice; architecture: router, calibrator).
- Candidate paths: the saving comes from fewer, larger steps; quality of the shorter paths is measured, not assumed,
  and protected by calibration with fallback. Cost paragraph: C(2), C(4), C(6) and their savings.
- Data: input unit; the prompt conditions already add white (static) and pink noise to every prompt; no denoising.
- Quantile projection: what is kept and what is dropped.
- Invariant residual: what happens when the teacher's estimate is poor (it copies noise, which raises r).
- Prompt SNR: the 20 dB gate is a design choice carried over from the earlier experiments (no published threshold for
  this purpose was found), with a new sensitivity analysis at 15 and 25 dB (Robustness, Step 14 of Table 3.2).
- Routing rule: the yes and no branches and the two parameters (theta fixed, lambda_k calibrated per path).
- Calibration size: worked minimum (67 speakers for three paths, 45 for one) and the status of the 200 in Appendix A.
- Figure 3.1 ([fig_method.tex](../../../paper/figures/fig_method.tex)): separate yes/no arrows labelled with the payload
  each passes, and a note on the two parameters.

Appendix A ([appendices.tex](../../../paper/chapters/appendices.tex)): Step 9 and Table A.4, the role, effect on the
output and a sample computation for each of the 25 numbered equations. Sample values are marked illustrative, except
grid points, costs and limits, which follow from the definitions.

No result, citation or adviser approval was added. The only new plan item is the gate sensitivity analysis.

## Compliance matrix

[compliance-matrix.tex](../../../paper/compliance-matrix.tex) lists 28 comments with the action taken, the location
(section and page, read from `build/main.aux`) and a status: 23 complied (2 of them clarifications), 2 complied in the
plan with results to follow in Chapter 4, 1 partly complied (no published source for the 20 dB gate), 1 complied
outside the manuscript (minutes and transcript), 1 pending (written comments not yet received).

## Checks run

- `latexmk -Werror` in `paper/` (TeX Live from the CI package list): exit 0, 85 pages (79 before), no undefined
  references or citations, no overfull boxes (as before); the seven underfull boxes are the same as before.
- `pdflatex -output-directory=build compliance-matrix.tex` twice: exit 0, 4 pages, no undefined references.
- Revised pages (Table 1.1, Section 1.4, Tables 3.1 and 3.3, Figure 3.1, Table A.4) inspected as rendered images.
- `python scripts/check_workspace.py` and the full unit tests: see the pull request.

## Remaining

- Cite a source for the 20 dB gate if the team finds one; otherwise the sensitivity analysis stands in for it.
- Add the panel's written comments to the matrix when they arrive.
- The team has not reviewed these edits yet; they are not adviser-approved.
