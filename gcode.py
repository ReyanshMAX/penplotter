"""Page-space strokes -> G-code for a pen on the P1S, plus calibration jobs and a replay parser.

Page space: mm, origin top-left of the sheet, x right, y down.
Machine space: pen-tip coordinates; mapped via Machine.paper_x0/y0 and y_sign.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from config import Config
from humanize import resample, speed_profile


class BoundsError(ValueError):
    pass


@dataclass
class Stats:
    lines: int
    pen_down_mm: float
    travel_mm: float
    strokes: int
    est_seconds: float
    machine_bbox: tuple[float, float, float, float]


def _to_machine(p: np.ndarray, cfg: Config) -> np.ndarray:
    m = cfg.machine
    out = np.empty_like(p)
    out[:, 0] = m.paper_x0 + p[:, 0]
    out[:, 1] = m.paper_y0 + m.y_sign * p[:, 1]
    return out


def _check(p: np.ndarray, cfg: Config, what: str):
    m = cfg.machine
    if (p[:, 0] < m.x_min).any() or (p[:, 0] > m.x_max).any() or (p[:, 1] < m.y_min).any() or (p[:, 1] > m.y_max).any():
        raise BoundsError(f'{what}: machine XY out of [{m.x_min},{m.x_max}]x[{m.y_min},{m.y_max}] '
                          f'(got x {p[:,0].min():.1f}..{p[:,0].max():.1f}, y {p[:,1].min():.1f}..{p[:,1].max():.1f})')


def _check_z(cfg: Config):
    m = cfg.machine
    for name, z in (('z_down', m.z_down), ('z_up', m.z_up)):
        if not (m.z_min <= z <= m.z_max):
            raise BoundsError(f'{name}={z} outside [{m.z_min},{m.z_max}]')
    if m.z_up <= m.z_down:
        raise BoundsError('z_up must exceed z_down (bed moves away from pen as Z grows)')


def strokes_to_gcode(strokes: list[np.ndarray], cfg: Config, rng: np.random.Generator | None = None
                     ) -> tuple[str, Stats]:
    _check_z(cfg)
    w, m = cfg.writing, cfg.machine
    rng = rng or np.random.default_rng(cfg.seed)
    out: list[str] = list(cfg.header)
    out.append(f'M204 S{w.accel_mm_s2}')
    out.append(f'G1 Z{m.z_up:.2f} F{w.v_z_up * 60:.0f}')

    pos = None  # last machine XY
    last_f = None
    pen_down_mm = travel_mm = 0.0
    secs = 0.0
    n_strokes = 0
    bb = [1e9, 1e9, -1e9, -1e9]

    def emit_f(f: float) -> str:
        nonlocal last_f
        if last_f is None or abs(f - last_f) / last_f > w.feed_change_frac:
            last_f = f
            return f' F{f:.0f}'
        return ''

    for si, poly in enumerate(strokes):
        if len(poly) == 0:
            continue
        pm = _to_machine(resample(poly, w.seg_mm), cfg)
        _check(pm, cfg, f'stroke {si}')
        bb = [min(bb[0], pm[:, 0].min()), min(bb[1], pm[:, 1].min()), max(bb[2], pm[:, 0].max()), max(bb[3], pm[:, 1].max())]
        start = pm[0]
        if pos is None or np.linalg.norm(start - pos) > 1e-3:
            dist = 0.0 if pos is None else float(np.linalg.norm(start - pos))
            travel_mm += dist
            secs += dist / w.v_travel
            out.append(f'G1 X{start[0]:.3f} Y{start[1]:.3f} F{w.v_travel * 60:.0f}')
            last_f = w.v_travel * 60
        out.append(f'G1 Z{m.z_down:.2f} F{w.v_z_down * 60:.0f}')
        secs += (m.z_up - m.z_down) / w.v_z_down
        if len(pm) == 1:                       # dot
            out.append(f'G4 P{w.dot_dwell_ms}')
            secs += w.dot_dwell_ms / 1000
        else:
            v = speed_profile(pm, w.v_min, w.v_max)
            z_dn = m.z_down
            for k in range(1, len(pm)):
                seg = float(np.linalg.norm(pm[k] - pm[k - 1]))
                pen_down_mm += seg
                secs += seg / max(v[k - 1], 1e-3)
                out.append(f'G1 X{pm[k,0]:.3f} Y{pm[k,1]:.3f}{emit_f(v[k-1] * 60)}')
        out.append(f'G1 Z{m.z_up:.2f} F{w.v_z_up * 60:.0f}')
        last_f = None  # Z move changed F
        secs += (m.z_up - m.z_down) / w.v_z_up
        pos = pm[-1]
        n_strokes += 1

    out.append(f'G1 Z{m.z_up:.2f} F{w.v_z_up * 60:.0f}')
    out.extend(cfg.footer)
    st = Stats(len(out), pen_down_mm, travel_mm, n_strokes, secs, tuple(bb))  # type: ignore[arg-type]
    return '\n'.join(out) + '\n', st


def calibration_gcode(cfg: Config, z_start: float, z_end: float, step: float = 0.1) -> str:
    """Z-contact ladder: short horizontal ticks, each at a lower Z, spaced 8 mm apart in X.
    The first tick that leaves ink is the contact height; set Machine.z_down ~0.2 mm below it
    (pen needs spring travel). Run with paper_x0/y0 set to a safe spot; pen starts at z_up."""
    _check_z(cfg)
    m, w = cfg.machine, cfg.writing
    zs = np.arange(z_start, z_end - 1e-9, -abs(step))
    out = list(cfg.header) + [f'M204 S{w.accel_mm_s2}', f'G1 Z{m.z_up:.2f} F{w.v_z_up * 60:.0f}']
    x0 = m.paper_x0
    for i, z in enumerate(zs):
        x = x0 + 8 * i
        if x + 6 > m.x_max:
            raise BoundsError('ladder too long for bed; use a bigger step')
        out += [f'G1 X{x:.2f} Y{m.paper_y0:.2f} F{w.v_travel * 60:.0f}',
                f'G1 Z{z:.2f} F{w.v_z_down * 60:.0f}',
                f'G1 X{x + 6:.2f} Y{m.paper_y0:.2f} F{20 * 60:.0f}',
                f'G1 Z{m.z_up:.2f} F{w.v_z_up * 60:.0f}',
                f'; tick {i}: Z={z:.2f}']
    out += cfg.footer
    return '\n'.join(out) + '\n'


def origin_marker_gcode(cfg: Config, size: float = 20.0) -> str:
    """Draws an L-shaped marker at the paper origin (page 0,0 -> +size right and +size down)
    to verify paper_x0/y0 and y_sign against the real sheet."""
    pts = np.array([[size, 0], [0, 0], [0, size]], float)
    g, _ = strokes_to_gcode([pts], cfg)
    return g


# ---- replay -----------------------------------------------------------------
_tok = re.compile(r'([GXYZF])(-?\d+\.?\d*)')


def replay(gcode: str, cfg: Config) -> list[np.ndarray]:
    """Parse our own G-code back into machine-space pen-down polylines (for verification)."""
    x = y = None
    z = cfg.machine.z_up
    strokes: list[list[tuple[float, float]]] = []
    cur: list[tuple[float, float]] | None = None
    thr = cfg.machine.z_down + 0.05
    for line in gcode.splitlines():
        line = line.split(';')[0].strip()
        if not line.startswith('G1'):
            if line.startswith('G4') and cur is not None and len(cur) == 1:
                cur.append(cur[0])
            continue
        vals = {k: float(v) for k, v in _tok.findall(line) if k != 'G'}
        nx, ny, nz = vals.get('X', x), vals.get('Y', y), vals.get('Z', z)
        down_before = z <= thr
        down_after = nz <= thr
        if not down_before and down_after and nx is not None:
            cur = [(nx, ny)]
        elif down_before and not down_after and cur is not None:
            strokes.append(cur)
            cur = None
        elif down_before and down_after and cur is not None and 'Z' not in vals:
            cur.append((nx, ny))
        x, y, z = nx, ny, nz
    return [np.array(s) for s in strokes]
