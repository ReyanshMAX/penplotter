# STATUS (updated 2026-12-24)

Update this file at the end of every meaningful unit of work.

## Done (simulation only)
- [x] Neural handwriting (Graves net, numpy) -> strokes -> humanize -> G-code -> replay parser. `tests/test_gcode.py` passes ("ok: 383 lines, pen-down 109 mm, est 9s").
- [x] Chunked sampling + best-of-6 by NLL; procedural glyphs for `+ = / * < > %`, minus, variable x (layout.py).
- [x] Calibration jobs: `calibration_gcode` (Z-contact ladder), `origin_marker_gcode`.
- [x] Owner's handwriting template printed, filled, photographed (4 pages, 297 boxes).
- [x] `extract/rectify.py`: photos -> page-mm images via 4 registration squares. Found 4 squares in all 4 photos; box overlay lines up.
- [x] `extract/extract.py`: ink mask -> skeleton -> single-line paths. `bank.json`: 88 chars x 3 variants + 33 line/word/paragraph boxes.
- [x] `glyphbank.py`: `GlyphBank` loads bank, measures style stats, composes a line. Test render of "3x + 7 = 22", "12/15/2026", "(2, 3) and (6, 11)", "9.8 m/s" has all digits/symbols correct.
- [x] Repo created and populated.
- [x] Phase 2, unblocked parts: `Human.backend` switch (default `glyphbank`), per-glyph stroke ordering, y flip, scaling to `x_height_mm`, field + paragraph wrap. `tests/test_glyphbank.py` passes; neural output is bit-identical to before for a fixed seed. Previews: `python3 -I preview_glyphbank.py` -> `out/glyphbank_{page4,symbols,paragraph}.png`.

## Current
- [ ] BUILD.md phase 2, remaining. Not accepted yet:
  - "+" is wrong in 2 of 3 variants (Q8). Digits: waiting for the owner's eye check.
  - spacing and connected letters (Q5), floating glyphs (Q13), bad traces listed in docs/HANDWRITING.md
  - paragraph lines can touch at the default 8 mm pitch (Q12); missing-character policy (Q11)

## Next
1. Phase 2 (BUILD.md). 2. Phase 3 humanize tuned to measured stats. 3. Phase 4 printer bring-up (owner must run; see docs/HARDWARE.md). 4. Phases 5-6 deferred.

## Measured style (owner's handwriting, mm)
x-height 3.51, cap 6.20, digit 5.38, ascender 5.11, descender -3.12, slant about -3 deg (near upright). Measured by `GlyphBank.stats` from isolated boxes.

## Known problems
- Glyph bank is isolated characters: no real letter connections, flat inter-glyph gap (1.0 mm, space 3.2 mm, both guesses).
- Traced "+" is missing an arm in 2 of 3 variants: extractor spur pruning, not the owner's writing. Not fixed (Q8).
- Stroke order/direction is chosen for short travel within a glyph, not the owner's real order.
- Skeleton junction merging can add small spurs/double lines (seen in R, k).
- Variable `x` is small relative to digits in rendered lines.
- Neural backend: digits unreliable (2026 -> 20260). OCR gate unusable (PP-OCR 0.3-0.6 on clean cursive).
- `config.Human.x_height_mm=3.0` is a neural-era value; the glyph backend scales to it, so output is 85% of his real size (3.5).

## UNVERIFIED hardware (never run on the P1S)
Homing with pen (G28), raw G-code submission path, Z direction/contact height, paper origin + y_sign, M204 behavior, real print time. Details: docs/HARDWARE.md.
