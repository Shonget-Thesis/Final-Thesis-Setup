# Proposal defense walkthrough

An animated, full-screen presentation of the thesis proposal (Chapters 1–3) for the proposal defense, styled with a starry cosmic field, monochrome gradients, blue shade gradients (`#38BDF8` to `#0070E0`) for the teacher, grey for the student, and warm orange shade gradients (`#FFA04D` to `#D84300`) for what this study adds, with LEMMiNO-style citation footers on every content scene.

| File / Directory | What it is |
| --- | --- |
| [index.html](index.html) | The compiled standalone walkthrough: 19 scenes, single HTML file, full-screen layout (double-click ready) |
| [slides/](slides/) | 21 modular slide files containing slide markup, presenter script notes, and slide-specific styles |
| [template.html](template.html) | Base HTML shell, layout, cosmic field background, typography, and presentation controller |
| [build.py](build.py) | Fast builder (<30ms) to compile modular slides into `index.html` (supports `--watch`, `--serve`, `--sync-md`, `--pdf`) |
| [SCRIPT.md](SCRIPT.md) | The presenter script, one section per scene, about 21 minutes at the auto-play pace (about 17 without the appendix) |

## Editing slides

Each slide is modular and located in `slides/` (e.g. `slides/01-title.html`, `slides/12-candidate-teacher-paths.html`).

Inside each slide file, you'll find:
1. `<section class="scene ...">` — The slide HTML markup.
2. `<script type="text/slide-script">` — The spoken presenter script for that slide.
3. `<style>` — CSS styling specific to that slide.
4. `<script>` — Dynamic SVG or canvas animations (if applicable to that slide).

### Compiling changes
- **Build once**:
  ```bash
  python presentation/build.py
  ```
- **Auto-rebuild while editing (watch mode)**:
  ```bash
  python presentation/build.py --watch
  ```
- **Local dev server + watch mode**:
  ```bash
  python presentation/build.py --serve
  ```
- **Keep `SCRIPT.md` in sync**:
  ```bash
  python presentation/build.py --sync-md
  ```
- **Export to vector PDF with selectable text**:
  ```bash
  python presentation/build.py --pdf
  ```

## Deck structure (payload router, 2026-12-06)

The deck follows the proposal manuscript on `main` (payload router, candidate teacher paths k ∈ {2, 4, 6}, Learn-Then-Test per path, Appendices A and B).

- **Proposal (slides 1–2):** title and chapter overview.
- **Chapter I (slides 3–8):** background and cost (1.1), the model at a glance, conceptual framework (Figure 1.1), problem statement with RQ1–RQ3 and the Appendix B.1 evidence, general and specific objectives, scope, limitations and beneficiaries.
- **Chapter II (slides 9–10):** input-adaptive computation (Table 2.1) and the research gap (2.9).
- **Chapter III (slides 11–17):** system architecture (Figure 3.1), candidate teacher paths and cost C(k), quantile projection with the invariant residual and prompt SNR, the routing rule and Propositions 3.6–3.9, Learn-Then-Test calibration per path (Proposition 3.10, n ≥ 67), evaluation and robustness, contribution and summary.
- **Appendix (slides 18–21):** Appendix A sample calculation, Appendix B.1–B.2 preliminary experiments, B.3 development run of the router, and the revision matrix (22 concept-defense comments with their locations).
- There is no separate thank-you slide: stepping past the last appendix slide returns to the title.

## Opening it

Open `index.html` in a current Chrome, Edge or Firefox (double-click works; no server needed). It loads Google Sans from Google Fonts (with variable weights for typography hierarchy and light weight for `--mono` labels/metadata) and Computer Modern for mathematical formulas, so present with an internet connection or fonts fall back to system fonts.

- **← / →** (or **Space** / clicking the stage) steps through each beat and scene. If a scene is still building, the first press finishes it and the next moves on. The ‹ › buttons at the bottom right do the same; ‹ and the ← key go back one slide.
- **F** toggles fullscreen to fill the entire display.
- **1, 2, 3, 4** jumps directly to Outline, Chapter I, Chapter II, or Chapter III.
- **Home / End** jumps to Title or Summary.
- **S** opens full presenter script notes with a copy button; **Esc** closes notes.

## Other copies

- Editable Figma version with the original 19-scene version (it does not reflect the compact restructure), motion timelines, script blocks and a click-through prototype: [Adaptive Handover — Proposal Deck](https://www.figma.com/design/MsZHwBo3nKbgjZMXXbhtGE). Edits made there are not synced to this file.
- A published copy of the page exists as a private claude.ai artifact on Mark Vincent D. Limpahan's account.

## Provenance and limits

All slides follow the proposal manuscript of November–December 2026 (`paper/main.tex` on `main`). Values on slides 12 and 18 (10/13/16 passes, t_k, the worked example) are illustrative and come from Appendix A; Chapter 3 of the paper itself carries no computed values. Appendix B.1–B.3 figures are development evidence that shaped the method, not held-out results.

- `proposal-defense-slides.pdf` is exported via `python presentation/build.py --pdf` (Edge or Chrome on Windows, macOS or Linux). Export it on a machine with internet access so Google Sans loads; without it the PDF falls back to other fonts. On Windows the export can leave its headless Edge running on port 9229, which makes the next export hang: end those `msedge.exe` processes (their command line contains `slide_pdf_`) before exporting again.
- The Figma copy reflects the older concept deck.
