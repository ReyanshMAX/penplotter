# STATUS (updated 2026-12-25)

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

- [x] Extraction fixes: strokes now continue through junctions (chains were walked from the wrong end; 605 -> 465 strokes in the bank) and through the loop crossing of g/y; "+" and "*" keep all arms; 4 bad samples dropped (`SKIP` in extract.py).
- [x] `extract/spacing.py` -> `spacing.json`: his real pair gaps, word space, letter heights and join rates from pages 3/4 (695 of 766 characters aligned). `GlyphBank.text` uses all four and draws connecting strokes.

- [x] Two notebook pages (40 lines, college ruled) added: `extract/lined.py` straightens the page, removes the ruling, traces the ink. Ruling measured 7.14 mm, so the scale is right. 2168 of 2395 characters aligned across all lines.
- [x] Pieces cut from his lines (`runs.json`), picked by eye by Claude (`runs_ok.json`): 124 joined pieces ("the", "and", "er") and 150 extra single letters. `GlyphBank.text` uses real joined pieces first. Paragraph lines that touch are redrawn: 0 of 120 test paragraphs touch.

- [x] Word spacing varies: every space is drawn from his 393 measured ones.

## Current
- [x] BUILD.md phase 2 accepted by the owner by eye on 2026-12-25. Characters missing from the bank still raise an error (Q11).
- [x] BUILD.md phase 3 accepted by the owner on 2026-12-25 from `out/compare_real_generated.png`. Size, lean, wander, tilt and size variation match his notebook lines (table in docs/HANDWRITING.md); line pitch 7.14 mm (D16).
- [ ] BUILD.md phase 4: not started. Firmware known (01.11.00.00), sending goes through Bambu Studio (D20). Blocked on the owner: a sliced sample `.gcode.3mf` (Q1), pen mount details (Q3), homing (Q2).

## Next
1. Phase 4 printer bring-up (owner must run; see docs/HARDWARE.md). 2. Phases 5-6 deferred.

## Measured style (owner's handwriting, mm)
x-height 3.51, cap 6.20, digit 5.38, ascender 5.11, descender -3.12, slant about -3 deg (near upright). Measured by `GlyphBank.stats` from isolated boxes.

## Known problems
- Joined pieces are real ink where he has an approved sample. Other pairs get a generated curve only if he joins them at least half the time.
- His own letter shapes can be ambiguous (w like u, open a like c, u like n), and the output copies that.
- Capitals, digits and symbols still have only the 3 boxed samples each.
- Stroke order/direction is chosen for short travel within a glyph, not the owner's real order.
- Skeleton junction merging can add small spurs/double lines (seen in R, k).
- Neural backend: digits unreliable (2026 -> 20260). OCR gate unusable (PP-OCR 0.3-0.6 on clean cursive).
- Pen speed profile is a model, not measured from him.

## UNVERIFIED hardware (never run on the P1S)
Homing with pen (G28), raw G-code submission path, Z direction/contact height, paper origin + y_sign, M204 behavior, real print time. Details: docs/HARDWARE.md.
