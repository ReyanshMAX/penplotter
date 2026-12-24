# OPEN QUESTIONS

Ask the owner; never pick a default silently. When answered: move to DECISIONS.md and delete here.

| ID | Question | Blocks | Options |
|---|---|---|---|
| Q1 | How is raw G-code sent to the P1S? Firmware version, LAN-only/developer mode available? | Phase 4 | LAN mode + MQTT; `.gcode.3mf` wrapper over FTPS; SD card |
| Q2 | Is `G28` with a pen mounted safe? Where does Z home and where is the pen tip then? | Phase 4 | Keep G28; skip homing and require manual home; home then verify with `calibration_gcode` |
| Q3 | Pen mount design: model, spring travel, tip offset from nozzle | Phase 4, `Human.pressure_mm` | Printed holder with spring; commercial pen holder |
| Q4 | Paper origin, `y_sign`, XY limits | Phase 4 | Measure with `origin_marker_gcode` |
| Q5 | How to produce connected letters and spacing from his data | Phase 2/3 | (a) per-pair gap statistics from page 3/4 word boxes; (b) pick whole-word samples from the bank when text matches; (c) isolated glyphs with a tuned gap only |
| Q6 | Worksheet input: how are answer fields located? | Phase 5 | Manual boxes; PDF form fields; vision model on page image |
| Q7 | Camera mount position/model and what "error" means (wrong letter, smudge, missing answer) | Phase 6 | Image diff vs render; handwriting recognizer |
| Q8 | Owner's "+" glyph: use as written, or redraw procedurally? New info: the ink is a normal plus; the extractor deletes arms under 1.1 mm (docs/HANDWRITING.md) | Phase 2 | Keep his and re-extract with a lower spur threshold for `+` and `*`; procedural plus scaled to his stroke weight |
| Q9 | Can the owner allow huggingface.co in claude.ai Settings > Capabilities, or run text2ink locally? | optional neural upgrade (D4) | Allow host; local run; skip |
| Q10 | Pen type and line weight (affects `seg_mm`, jitter amplitude, and how his photo-derived stroke width compares) | Phase 3 | Owner states pen |
| Q11 | Glyph backend: what to do with characters not in the bank (`& @ # $ { } \| ~ °`), and should `√` / `π` map to the `sqrt` / `pi` glyphs? Now: raises `ValueError` | Phase 2/5 | Keep the error; draw `?`; procedural glyphs; owner writes more samples |
| Q12 | At `line_pitch_mm` 8.0 descenders sometimes touch the next line (6 contacts under 0.15 mm in 20 renders of the page-4 paragraph; 0 at 9 mm) | Phase 2 acceptance (no overlaps) | Raise default pitch to 9-10; smaller `x_height_mm`; accept it |
| Q13 | Some isolated glyphs float above or sit below the baseline as written in the boxes (`x` floats, "mx" reads as m^x) | Phase 2 | Keep as written; shift each non-descender letter to the baseline; take heights from the page 3/4 word boxes |
