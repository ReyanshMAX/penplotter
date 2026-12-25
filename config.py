"""Machine + writing configuration. All lengths mm, feeds mm/s unless suffixed.

Every value marked UNVERIFIED must be measured on the real P1S before first run.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Machine:
    # Travel limits of the PEN TIP in machine coordinates (not the nozzle). UNVERIFIED: measure.
    x_min: float = 5.0
    x_max: float = 250.0
    y_min: float = 5.0
    y_max: float = 250.0
    # Bed Z. On the P1S the bed moves in Z; larger Z = bed further from the toolhead. UNVERIFIED.
    z_min: float = 0.0
    z_max: float = 20.0
    z_down: float = 1.0      # pen tip touching paper (calibrate with calibration_gcode)
    z_up: float = 3.0        # pen clear of paper by ~2 mm
    # Paper top-left corner in machine coordinates, as reached by the pen tip. UNVERIFIED.
    paper_x0: float = 20.0
    paper_y0: float = 20.0
    # +1: machine Y grows as page y grows (down the page). -1: opposite. UNVERIFIED.
    y_sign: int = 1
    # Printable area inside the paper (page coordinates), keeps the pen on the sheet.
    page_w: float = 215.9
    page_h: float = 256.0 - 20.0   # top ~256 mm of the sheet reachable minus paper_y0 margin


@dataclass
class Writing:
    seg_mm: float = 0.3           # resample spacing along strokes
    v_min: float = 12.0           # mm/s
    v_max: float = 38.0           # mm/s
    v_travel: float = 150.0       # mm/s pen-up moves
    v_z_down: float = 5.0         # mm/s lowering the pen
    v_z_up: float = 10.0          # mm/s raising the pen
    accel_mm_s2: int = 1500       # M204 S. UNVERIFIED that P1S honors it mid-job.
    feed_change_frac: float = 0.06  # re-emit F only if it changed by more than this fraction
    dot_dwell_ms: int = 40


@dataclass
class Human:
    backend: str = 'glyphbank'     # 'glyphbank' (owner's handwriting, extract/bank.json) | 'neural' (hwsynth)
    # Measured on the owner's notebook pages with extract/measure.py unless noted (docs/HANDWRITING.md, Phase 3 table).
    x_height_mm: float = 2.46      # his line writing is 0.70x the boxed letters: 0.70 * 3.51
    line_pitch_mm: float = 7.14     # college ruling, what his notebook pages use (D16)
    tremor_mm: float = 0.05        # smooth positional noise, neural only: glyph-bank strokes already carry his own shake
    baseline_drift_mm: float = 0.30  # slow wander sd 0.16 mm in his lines
    drift_wavelength_mm: float = 140.0
    scale_jitter: float = 0.055    # per-line size variation (fraction); his letter height varies 0.23 mm between lines
    slant_deg: float = 1.7         # extra lean, glyph bank only: his lines lean 7.5 deg, bank letters alone 5.8
    slant_jitter_deg: float = 2.0  # his lean varies 2.5 deg between lines
    tilt_jitter_deg: float = 0.24  # whole line running up or down, glyph bank only; his lines vary 0.27 deg
    pressure_mm: float = 0.0       # Z modulation during strokes; 0 until pen mount has spring travel
    # neural backend only:
    bias: float = 1.0              # model sampling bias: higher = neater
    style: int = 12                # priming style id (0-12)
    nll_accept: float = -4.62      # stop resampling a chunk once its mean NLL is this good (more negative = stricter)
    max_tries: int = 6


@dataclass
class Config:
    machine: Machine = field(default_factory=Machine)
    writing: Writing = field(default_factory=Writing)
    human: Human = field(default_factory=Human)
    seed: int | None = None
    # Printer-specific lines. UNVERIFIED: homing with a pen instead of a nozzle may be unsafe.
    header: list[str] = field(default_factory=lambda: [
        '; --- p1s-writer ---',
        'G90                 ; absolute XY/Z',
        'M83                 ; relative extruder (unused)',
        'G28                 ; HOME: verify safe with pen mounted before first run',
    ])
    footer: list[str] = field(default_factory=lambda: [
        'M400',
        'M84                 ; steppers off',
    ])
