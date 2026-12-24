# HARDWARE (everything here is UNVERIFIED unless marked)

Goal: pen replaces nozzle on a Bambu P1S. Stock closed firmware.

## Facts used by the code
- CoreXY; the bed moves in Z. Pen up/down = Z move of the bed (larger Z = bed farther from toolhead, assumed). VERIFIED: no.
- Bed travel ~256 x 256 mm; Letter is 215.9 x 279.4 mm, so only the top ~256 mm of the sheet is written; the bottom ~23 mm is margin (D1).
- `config.Machine` defaults are placeholders: x/y limits 5..250, `z_down=1.0`, `z_up=3.0`, `paper_x0/y0=20`, `y_sign=+1`.

## Unverified items (all must be measured by the owner on the machine)
| item | code location | how to check |
|---|---|---|
| Homing with a pen | `Config.header` (`G28`) | Do not run before reading Q2 in OPEN_QUESTIONS.md |
| Raw G-code submission | not implemented | Q1 |
| Z direction and contact height | `Machine.z_down/z_up` | `gcode.calibration_gcode(cfg, z_start, z_end, step=0.1)` draws a ladder of marks at decreasing Z; pick the first mark that appears |
| Paper origin, `y_sign`, limits | `Machine.paper_x0/y0`, `y_sign` | `gcode.origin_marker_gcode(cfg, size=20.0)` draws a square at the predicted corner |
| `M204` honored mid-job | `Writing.accel_mm_s2` | Time a known job |
| Real print time | `Stats` estimate ignores acceleration | Time a known job |

## Safety rules in code (keep)
- `gcode._check` raises `BoundsError` for any XY outside `Machine` limits; `_check_z` rejects bad Z config.
- `gcode.replay(gcode, cfg)` re-parses emitted G-code into strokes; tests compare against the input.
- Extruder commands are not emitted. Do not add heating.

## Deferred hardware
- Paper feeder (roller + stepper on a Pi/ESP32 was proposed; parts not owned; no design exists).
- Overhead camera for error checking (none chosen).
