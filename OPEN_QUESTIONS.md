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
| Q8 | Owner's "+" glyph: use as written, or redraw procedurally? | Phase 2 | Keep his; procedural plus scaled to his stroke weight |
| Q9 | Can the owner allow huggingface.co in claude.ai Settings > Capabilities, or run text2ink locally? | optional neural upgrade (D4) | Allow host; local run; skip |
| Q10 | Pen type and line weight (affects `seg_mm`, jitter amplitude, and how his photo-derived stroke width compares) | Phase 3 | Owner states pen |
