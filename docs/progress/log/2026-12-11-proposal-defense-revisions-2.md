# 2026-12-11 — Proposal-defense revisions, second round (PAPER-023)

Requested by Mark Vincent D. Limpahan on top of the first round (PR #33). Branch `paper/proposal-defense-revisions-2`.

## Changes

- **Chapter 1, Background.** The closing paragraph no longer gives 21/10/13/16 passes or the 52/38/24% savings. It now states in general terms that every network is kept, the teacher is shortened, a decision is added at the handover, and its failure rate is stated in advance. The exact figures belong to Chapter 4.
- **Chapter 1, Problem Statement.** The separate root-cause paragraph and Table 1.1 were removed. The root causes are now part of the existing paragraphs:
  - the cost traces back to the teacher;
  - the risk traces back to the prompt;
  - the quality trade-off traces back to replacing loudness values;
  - the lack of warning traces back to the missing reliability measure.
  One sentence points to Appendix C.
- **Objectives.** "the released DMOSpeech~2 system" became "the released system". "Training-free" is kept for now, pending the team's decision.
- **New Appendix C (Problem Analysis and Claims of the Study).** Holds the root-cause table (`tab:rootcause`, from Chapter 1) and the claims table (`tab:claims`, from Section 3.1). The claims paragraph in Section 3.1 and its mention in the reader's guide were removed.
- **Figure 3.1.** The two yes/no arrows were replaced by a payload node that shows the payload $x$ for each answer ($x=Q(\hat x_1,s_0)$ for yes, $x=\hat x_1$ for no). The student box now shows where $x$ enters each step, $\phi=(1-\tau)\varepsilon+\tau x$. The student, vocoder and calibrator moved right.
- **Table 3.3 (changes to the released system).** The candidate values ($k\in\{2,4,6\}$, 10/13/16 passes, percentages) were removed.
- **Section 3.3, cost.** Removed the sentence giving C(2), C(4) and C(6) and the savings. This was comment 14, which moves to Chapter 4.
- **Section 3.4.3.** Removed the sentence "Together, these conditions add ... every prompt of the dataset."
- **Quantile projection.** Removed the "What is kept and what is dropped" paragraph. Comment 5 was answered orally.
- **Section 3.6.5, SNR gate.**
  - Replaced "This value is a design choice ..." with a reference to the LibriTTS clean-subset threshold of 20 dB (Zen et al., 2019, Interspeech, doi:10.21437/Interspeech.2019-2441, added to `references.bib`) and a pointer to Appendix A, Step 2.
  - Added a paragraph to Step 2 ("Basis of the 20 dB gate") covering three points:
    - the LibriTTS threshold;
    - why the threshold is a reference level rather than an equivalent measurement (LibriTTS used WADA-SNR, while Eq. 3-x uses frame energies);
    - the earlier experiments and the 15/25 dB sensitivity analysis.
- **Calibration size.** The main text again only says that Appendix A, Step 8 shows the calculation. Step 8 now explains:
  - why 200 is used in the example: about three times the minimum of 67;
  - that at 67 a single excess failure already blocks a threshold, since P(Bin(67,0.05) ≤ 1) ≈ 0.146 > 0.033, a value computed here;
  - that the final number is set in the protocol.
- **Compliance matrix.**
  - Rows 1, 5, 8, 9, 12, 14, 15, 17, 26 and 28 were updated.
  - No. 5 is now "answered orally".
  - No. 15 is now complied, with the LibriTTS citation.
  - Summary: 23 complied, 1 answered orally, 2 in the plan, 1 outside the manuscript, 1 pending.

## Checks

- `latexmk -Werror`: exit 0, 87 pages, 0 overfull boxes, no undefined references.
- Compliance matrix: built twice, 4 pages, no undefined references.
- Figure 3.1: rendered and inspected.
- `python scripts/check_workspace.py` and the unit tests: see the PR.

Nothing was invented. The only new citation was checked against the LibriTTS paper, and the binomial figure was computed.

## Later the same day (third pass, team decisions)

- "Training-free" kept in the general objective.
- Specific Objective 1 combines the two proposed phrasings: it establishes the quality and cost of the released system and of each candidate path with either payload, under clean and degraded prompts, to determine how shortening the teacher changes them.
- Figure 1.1 redrawn as a variables framework: independent (teacher path, payload, prompt condition), moderating (calibration settings: tolerance, confidence, number of calibration speakers, SNR gate), dependent (cost, quality, excess-failure rate) and controlled (weights, inputs and seeds, hardware, released system as reference). The Section 1.4 text was rewritten to match and links each objective to its variables.
- Table 3.1 (components): "$k\in\{2,4,6\}$" replaced by "$k$".
- Calibration size: kept as an appendix clarification (Appendix A, Step 8); no main-text change.
- Compliance matrix rows 16, 18 and 22 updated.
- Checks: `latexmk -Werror` exit 0, 87 pages, 0 overfull; compliance matrix 5 pages, no undefined references; Figure 1.1 inspected as an image.

## Objective 1 wording (team's choice)

Specific Objective 1 now reads, as chosen by the team: "Reproduce the released system and measure how its speech quality and computing cost change under clean and noisy prompts when it is modified to use a shorter teacher path that hands over either its own estimate or a corrected version." This frames the stage as a characterization of the modified released system, before the router, distinct from the evaluation in Objective 3. Compliance matrix row 18 updated.

## Title (Dr. Esclamado's comment, recovered) and writing rule

- Re-transcribing recording #29 at about 39:15–40:12 recovered a comment by Dr. Esclamado that the first transcription had garbled: the payload router is the heart of the study but is not in the title; it may be put in the title (not strictly required), and the terms should be consistent so "router" does not confuse readers. A few words remain unclear.
- Title changed, as chosen by the team, to "An Adaptive Handover Method Using a Risk-Calibrated Payload Router for Teacher-Guided Flow-Matching Text-to-Speech Inference" (frontmatter.tex, main.tex header comment, compliance matrix header with the defended title noted). Historical reports and the concept-defense matrices keep the old title.
- Background: the method is introduced as "an adaptive handover carried out by a risk-calibrated payload router".
- Section 1.4: the sentence that made the objectives its subjects was reworded to follow the team's writing rule.
- Compliance matrix: No. 29 added (complied); summary now 29 comments, 24 complied.
- Checks: latexmk -Werror exit 0, 87 pages, 0 overfull; compliance matrix 5 pages, no undefined references; title page inspected as an image.

## Compliance matrix cleanup (team request)

- Removed No. 24 ("The panel may still send written comments"), the summary paragraph and the sources line. Former Nos. 25–29 are now Nos. 24–28 (equations 24, claims 25, enhancement 26, root cause 27, title 28); earlier notes in this log use the old numbers.
- Checks: compliance matrix 5 pages, no undefined references; latexmk -Werror rerun below.
