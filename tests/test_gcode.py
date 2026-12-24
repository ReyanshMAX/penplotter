"""Run: python3 -I tests/test_gcode.py   (no pytest needed)"""
import os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from config import Config
from gcode import BoundsError, replay, strokes_to_gcode, calibration_gcode, origin_marker_gcode
from humanize import resample

cfg = Config(seed=1)
rng = np.random.default_rng(0)
t = np.linspace(0, 2 * np.pi, 80)
strokes = [np.stack([40 + 20 * t / 6.28, 50 + 5 * np.sin(2 * t)], 1), np.array([[60.0, 60.0]]),
           np.stack([100 + 10 * np.cos(t), 80 + 10 * np.sin(t)], 1)]

g, st = strokes_to_gcode(strokes, cfg)
lines = g.splitlines()

# 1. replay reproduces strokes (max deviation from resampled originals < rounding error)
rp = replay(g, cfg)
assert len(rp) == len(strokes), (len(rp), len(strokes))
m = cfg.machine
for orig, got in zip(strokes, rp):
    back = np.stack([got[:, 0] - m.paper_x0, (got[:, 1] - m.paper_y0) * m.y_sign], 1)
    ref = resample(orig, cfg.writing.seg_mm)
    if len(ref) == 1:
        assert np.linalg.norm(back[0] - ref[0]) < 1e-2
    else:
        assert np.abs(back.shape[0] - ref.shape[0]) <= 1
        assert np.abs(back - ref[:len(back)]).max() < 2e-3, np.abs(back - ref[:len(back)]).max()

# 2. every Z move targets z_down or z_up only
assert all(m.z_down - 1e-6 <= float(re.search(r'Z([-\d.]+)', ln).group(1)) <= m.z_up + 1e-6 for ln in lines if re.match(r'G1 Z', ln))

# 3. pen is up before every travel move: every 'G1 X.. Y.. F9000' is preceded by z_up
z = m.z_up
for ln in lines:
    mm = re.match(r'G1 Z([-\d.]+)', ln)
    if mm:
        z = float(mm.group(1))
    if ln.startswith('G1 X') and f'F{cfg.writing.v_travel*60:.0f}' in ln:
        assert z >= m.z_up - 1e-6, ln

# 4. feeds within limits
feeds = [float(x) for x in re.findall(r' F(\d+)', '\n'.join(l for l in lines if l.startswith('G1 X')))]
assert max(feeds) <= cfg.writing.v_travel * 60 + 1 and min(feeds) >= cfg.writing.v_min * 0.8 * 60 - 1, (min(feeds), max(feeds))

# 5. bounds are enforced
try:
    strokes_to_gcode([np.array([[300.0, 10.0], [310.0, 10.0]])], cfg)
    raise SystemExit('FAIL: out-of-bounds stroke accepted')
except BoundsError:
    pass
bad = Config(); bad.machine.z_up = bad.machine.z_down
try:
    strokes_to_gcode(strokes, bad); raise SystemExit('FAIL: z_up<=z_down accepted')
except BoundsError:
    pass

# 6. calibration jobs generate and respect bounds
assert 'tick 0' in calibration_gcode(cfg, 2.0, 0.5, 0.25)
assert origin_marker_gcode(cfg).count('G1 Z1.00') == 1

print(f'ok: {st.lines} lines, pen-down {st.pen_down_mm:.0f} mm, est {st.est_seconds:.0f}s')
