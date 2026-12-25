# BUILD

Each phase is a working vertical slice. Do not start a phase before the previous one's acceptance criteria pass. At the end of a phase: update STATUS.md.

## Phase 1: simulation pipeline (DONE)
Neural text -> G-code -> replay. Acceptance: `python3 -I tests/test_gcode.py` prints `ok:`; `python3 -I demo.py` writes out/demo.gcode and replay matches 195/195 strokes.

## Phase 2: own-handwriting backend (DONE)
Scope: `PageWriter` can render with `GlyphBank` instead of the neural model, selected by config.
Interface to establish (new):
```python
# config.py
@dataclass
class Human:
    backend: str = 'glyphbank'        # 'glyphbank' | 'neural'
# layout.py
class PageWriter:
    def field(self, text: str, x: float, y: float, max_width: float | None = None) -> float: ...   # existing; must work for both backends
# glyphbank.py (extend)
class GlyphBank:
    def order_strokes(self, strokes: list[np.ndarray]) -> list[np.ndarray]: ...    # left-to-right, nearest-endpoint, direction chosen to shorten travel
    def text(...) -> tuple[list[np.ndarray], float, list[str]]                     # existing
```
Work items: stroke ordering; y-up -> page y-down conversion; scale to `Human.x_height_mm`; per-pair spacing and connected-letter use from pages 3/4 word boxes (needs an OPEN_QUESTIONS decision on method); fix "+" and spur artifacts; wrap/paragraph for glyph backend.
Non-goals: printer I/O, camera, training a neural model on his data.
Acceptance:
- `PageWriter(cfg).field("3x + 7 = 22", 20, 30)` with `backend='glyphbank'` returns a width > 0 and `.strokes()` non-empty, no exception.
- Rendered preview of all strings on page 4 of the template (dates, equations, units, "(2, 3) and (6, 11)") shows every digit and symbol correct, checked by eye by the owner.
- `tests/test_gcode.py` still passes; new test generates G-code from a glyph-bank page and `replay()` matches stroke count.
- A full paragraph (page 4 text) renders without overlapping glyphs.

## Phase 3: humanization tuned to his writing (DONE)
Scope: set `Human` parameters from measured stats and word boxes: x-height, slant, baseline drift (measured from line boxes), tremor, per-glyph jitter, speed profile.
Non-goals: new model.
Acceptance: side-by-side preview (his real line box vs generated line) judged acceptable by the owner. Parameters in config.py have comments citing the measurement.

## Phase 4: printer bring-up (owner runs; Claude prepares) (CURRENT)
Scope: pen mount spec, safe header (no G28 if unsafe), job submission path, calibration run.
Acceptance (all observed on the real machine, reported by the owner): pen-up/pen-down verified with `calibration_gcode`; `origin_marker_gcode` square lands where predicted; a one-line job ("3x + 7 = 22") is drawn legibly. Record results in docs/HARDWARE.md and clear the matching OPEN_QUESTIONS entries.
Non-goals: feeder, camera.

## Phase 5: worksheet fields (deferred)
Letter size and line pitch must follow the target: worksheet field height or lined-paper ruling (D19). Known from his notebook: 2.46 mm size setting on 7.14 mm ruling, sitting 0.46 mm above the line.
PDF worksheet -> field boxes (page mm) -> LLM answers -> `PageWriter.field` per box. Needs OPEN_QUESTIONS Q6.

## Phase 6: feeder + camera (deferred)
Paper swap mechanism and overhead camera check. Needs a recognizer that works on handwriting or image diffing against the render. No parts are owned yet.
