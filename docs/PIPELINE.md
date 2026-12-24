# PIPELINE: strokes -> G-code

Spaces: page = mm, origin top-left, y down. Machine = `(paper_x0 + x, paper_y0 + y_sign*y)`.

## Modules and signatures
```python
# config.py   dataclasses Machine, Writing, Human, Config(machine, writing, human, seed, header, footer)
# strokes.py
offsets_to_polylines(offsets: np.ndarray) -> list[np.ndarray]
denoise(strokes, window=7, order=3) -> list[np.ndarray]
align_baseline(strokes) -> list[np.ndarray]
normalize_to_mm(strokes, x_height_mm) -> list[np.ndarray]
prepare_line(offsets, x_height_mm=2.5) -> list[np.ndarray]
prepare_line_aligned(offsets, char_idx, x_height_mm=2.5)
# humanize.py
resample(poly, step) ; tremor(poly, amp, rng) ; baseline_warp(strokes, amp, wavelength, rng, ...) ; speed_profile(poly, v_min, v_max)
# layout.py
class PageWriter:
    __init__(cfg: Config, model: HandwritingModel | None = None)
    field(text, x, y, max_width=None) -> float          # returns width used
    paragraph(text, x, y, width, line_pitch=None) -> float
    strokes() -> list[np.ndarray]                       # page-space polylines
# gcode.py
strokes_to_gcode(strokes, cfg, rng=None) -> tuple[str, Stats]
calibration_gcode(cfg, z_start, z_end, step=0.1) -> str
origin_marker_gcode(cfg, size=20.0) -> str
replay(gcode, cfg) -> list[np.ndarray]
class BoundsError(ValueError)
```

## Behavior
- Strokes are resampled at `Writing.seg_mm` (0.3). Feed per segment from the 2/3 power law, v ~ R^(1/3), clamped to `v_min..v_max` (12..38 mm/s). F is re-emitted only when it changes by more than `feed_change_frac` (6%).
- Pen-up travel at `v_travel` 150 mm/s; Z at `v_z_down` 5 / `v_z_up` 10 mm/s. Single-point strokes become dots with `dot_dwell_ms`.
- Humanize defaults: tremor 0.05 mm, baseline drift 0.25 mm over 140 mm wavelength, scale jitter 3%, slant jitter 1.5 deg, `pressure_mm=0`.
- Header: `G90`, `M83`, `G28` (UNVERIFIED). Footer: `M400`, `M84`.

## Tests
`tests/test_gcode.py`: replay stroke count and coordinates match the input (<2e-3 mm), Z stays within `z_down..z_up` and pen is up on travel, feeds within `v_min*0.8..v_travel`, `BoundsError` raised for out-of-range strokes, calibration and origin-marker jobs emit the expected marks. `demo.py` replays a full page: 195/195 strokes match.

## Non-goals
No printer communication. No extrusion. No travel optimization across strokes yet (order is as generated).
