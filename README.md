# p1s-writer

Text -> handwriting strokes -> G-code for a pen mounted on a Bambu P1S toolhead. Paper position is assumed fixed.
No printer has been connected yet: everything below is verified in simulation only (G-code replay + previews).

## Run

    python3 -I demo.py                 # writes out/demo.gcode and out/demo_replay.png
    python3 -I tests/test_gcode.py     # G-code safety/replay checks
    python3 -I tests/test_glyphbank.py # own-handwriting backend checks
    python3 -I preview_glyphbank.py    # out/glyphbank_*.png for checking by eye

`config.Human.backend`: `'glyphbank'` (own handwriting, default) or `'neural'` (demo takes ~40 s on CPU).

Deps: numpy, scipy, matplotlib, opencv-python-headless. No TensorFlow at runtime (weights are in weights/hw.npz).

## Pipeline

| file | job |
|---|---|
| hwsynth.py | Graves handwriting-synthesis net in numpy (3x LSTM-400, attention, 20-mixture head). `sample_aligned` also returns which character the attention is on per point; `nll` scores a sample. Weights: sjvasquez/handwriting-synthesis checkpoint, exported to npz. |
| strokes.py | offsets -> polylines, Savitzky-Golay denoise, baseline alignment, scale to mm |
| layout.py | `PageWriter.field(text, x, y, max_width)` / `.paragraph(...)`. Lines are cut into <=26-char chunks, each sampled up to 6x and the lowest-NLL one kept. Symbols the net can't draw (`+ = / * < > %`, math minus, standalone `x`) are drawn procedurally into the gap the net leaves at a space. |
| humanize.py | arc-length resampling, tremor, baseline drift/slant, speed profile from the 2/3 power law (slow in curves) |
| gcode.py | page mm -> machine mm, pen up/down via bed Z, bounds checks, replay parser, Z-contact ladder, origin marker |
| config.py | all machine/writing/humanization parameters |

Page space: mm, origin top-left of sheet, y down. Machine mapping: `paper_x0/y0`, `y_sign`.

## UNVERIFIED (must be measured on the real machine)

1. Homing with a pen instead of a nozzle (`config.header` has `G28`). Do not run until you know how Z homing behaves on your P1S.
2. How to submit raw G-code to a P1S (LAN mode, `.gcode.3mf` wrapper, firmware version). Not implemented.
3. Z direction and contact height: run `calibration_gcode()` first. Defaults `z_down=1.0, z_up=3.0` are placeholders.
4. `paper_x0/y0`, `y_sign`, XY limits: run `origin_marker_gcode()` and adjust.
5. Whether the firmware honors `M204` and how fast it really draws 0.3 mm segments. The time estimate ignores acceleration.

## Known problems

- **Digits are unreliable.** The net garbles digits at times (`2026` came out as `20260`, `15` as `13`). NLL ranking reduces it, doesn't remove it. A wrong digit is a wrong answer. Fix candidates: digit glyph bank cut from the net's own samples (alignment already gives per-char points), plus a per-digit check.
- Alphabet: no `Q X Z`, and no `+ = / * % < > [ ] _ & @ $` natively (aliases/glyphs cover most).
- Quality is stochastic. ~1-2 s per candidate chunk on 2 CPU cores; a full page takes a few minutes.
- No OCR gate: PP-OCR (rapidocr) scores clean cursive at 0.3-0.6, so it is useless here. The camera check needs a better recognizer or image diffing against the render.
- Pen pressure (`pressure_mm`) is unused until the pen mount has spring travel.


## Own-handwriting pipeline

    template/make_template.py     -> template/handwriting_template.pdf + layout.json (print, fill in, photograph)
    extract/photos/p1..p4.jpg     -> your photos of the filled pages (originals)
    python3 -I extract/rectify.py -> photos/rect*.png (gitignored, regenerated)
    python3 -I extract/extract.py -> extract/bank.json (single-line pen paths in mm)
    python3 -I extract/lined.py   -> extract/lined.json (notebook pages)
    python3 -I extract/spacing.py -> extract/spacing.json (his gaps, joins, heights), runs.json (joined pieces)
    glyphbank.py                  -> GlyphBank: style stats + text composition

Run scripts from their own directory; `python3 -I` ignores the cwd, so add the repo root to `sys.path` in ad-hoc snippets.
