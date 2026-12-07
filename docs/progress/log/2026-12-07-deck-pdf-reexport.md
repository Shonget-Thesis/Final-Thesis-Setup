# 2026-12-07 — Proposal deck PDF re-exported (PRES-004)

The PDF still showed the 19-slide deck from 17 November. It had not been re-exported after the 6 December payload-router update because that workspace could not reach Google Fonts.

## What changed

- `presentation/proposal-defense-slides.pdf` was re-exported from the current `index.html` with `python presentation/build.py --pdf` (headless Edge). It now has 21 pages and matches the 21 HTML scenes.
- Size: 10,083,245 bytes. SHA-256: `6d89c47d1320a858277477d01d213518fce9f67fa63bf2c180020805913cc508`.

## Checks

- `python presentation/build.py`: 21 slides. `index.html` has no content change, only line endings.
- Counted page objects in the PDF: 21.
- Embedded fonts include GoogleSans (Regular, Medium, Bold, Italic) and CMUSerif, so the web fonts loaded and nothing fell back to system fonts.
- Pages were not inspected visually.
