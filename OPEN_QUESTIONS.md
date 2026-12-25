# OPEN QUESTIONS

Ask the owner; never pick a default silently. When answered: move to DECISIONS.md and delete here.

| ID | Question | Blocks | Options |
|---|---|---|---|
| Q1 | How is raw G-code sent to the P1S? Firmware version, LAN-only/developer mode available? | Phase 4 | LAN mode + MQTT; `.gcode.3mf` wrapper over FTPS; SD card |
| Q2 | Is `G28` with a pen mounted safe? Where does Z home and where is the pen tip then? | Phase 4 | Home without the pen, pause, then clip it in (the BambuPlot tool on MakerWorld works this way with a dwell after G28; not tried here); Keep G28; skip homing and require manual home; home then verify with `calibration_gcode` |
| Q3 | Owner has a pen mount. Still needed: which model, spring travel, how far the tip sits below and beside the nozzle, can the pen be clipped in after homing | Phase 4, `Human.pressure_mm` | Printed holder with spring; commercial pen holder |
| Q4 | Paper origin, `y_sign`, XY limits | Phase 4 | Measure with `origin_marker_gcode` |
| Q6 | Worksheet input: how are answer fields located? | Phase 5 | Manual boxes; PDF form fields; vision model on page image |
| Q7 | Camera mount position/model and what "error" means (wrong letter, smudge, missing answer) | Phase 6 | Image diff vs render; handwriting recognizer |
| Q9 | Can the owner allow huggingface.co in claude.ai Settings > Capabilities, or run text2ink locally? | optional neural upgrade (D4) | Allow host; local run; skip |
| Q11 | Glyph backend: what to do with characters not in the bank (`& @ # $ { } \| ~ °`), and should `√` / `π` map to the `sqrt` / `pi` glyphs? Now: raises `ValueError` | Phase 2/5 | Keep the error; draw `?`; procedural glyphs; owner writes more samples |
| Q12 | Line pitch on blank paper now that letters are smaller: D16's 9.5 mm was picked for 3.0 mm letters. At 2.46 mm, 24 of 24 test paragraphs had no contact at 7.14 mm | Phase 3 | Keep 9.5; 7.14 (his notebook spacing) |
