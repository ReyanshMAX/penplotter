"""Phase 3 measurements from the notebook lines (lined.json, y = height above the ruling). Prints; changes nothing.

    python3 -I measure.py            (the owner's pages)
measure(lines) also takes generated lines in the same format, so real and generated can be compared.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # python3 -I drops the script's directory
from spacing import FIT_OK, HERE, ON_LINE, _pts, align, cut_runs

XH = set('acemnorsuvwxz')


def slant(strokes) -> float:
    """Shear (deg, + = leans right) that makes the steep pen segments of a line vertical on average."""
    d = np.vstack([np.diff(np.asarray(s, float)[::4], axis=0) for s in strokes if len(s) > 8])
    d = d * np.where(d[:, 1:] < 0, -1, 1)
    steep = d[:, 1] > 1.5 * np.abs(d[:, 0])
    return float(np.degrees(np.arctan(np.median(d[steep, 0] / d[steep, 1]))))


def measure(lines, G) -> dict:
    """lines: [(text, strokes)] in mm. Medians/SDs over lines."""
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(align, [(t, s, G) for t, s in lines]))
    xh, tall, slope, off, drift, jit, sl, width = [], [], [], [], [], [], [], []
    for (t, st), res in zip(lines, rows):
        ink = _pts(st, 0.1)[0]
        good = [r for r in res if r[6] < FIT_OK]
        h = [np.ptp(np.vstack(q)[:, 1]) for _, run, q, _ in cut_runs(st, ink, res) if run in XH]
        if len(h) >= 4:
            xh.append(np.median(h))
        tall += [np.ptp(np.vstack(q)[:, 1]) for _, run, q, _ in cut_runs(st, ink, res) if len(run) == 1 and run in 'bdhkl']
        B = np.array([(0.5 * (r[2] + r[3]), r[5]) for r in good if r[0] in ON_LINE])
        m, c = np.polyfit(B[:, 0], B[:, 1], 1)
        r = B[:, 1] - m * B[:, 0] - c
        slope.append(m); off.append(m * B[:, 0].mean() + c)
        w = np.exp(-0.5 * ((B[:, 0][:, None] - B[:, 0]) / 12.0) ** 2)      # slow part of the wander, 12 mm window
        slow = (w * r).sum(1) / w.sum(1)
        drift.append(slow.std()); jit.append((r - slow).std())
        sl.append(slant(st)); width.append(np.ptp(ink[:, 0]) / len(t))
    f = lambda v: (round(float(np.median(v)), 3), round(float(np.std(v)), 3))
    return dict(x_letter_height=f(xh), tall_letter_height=f(tall), height_above_rule=f(off), line_slope_deg=f(np.degrees(slope)),
                slow_drift_sd_mm=f(drift), letter_jitter_sd_mm=f(jit), slant_deg=f(sl), mm_per_char=f(width))


def load():
    G = {c: [v['strokes'] for v in V] for c, V in json.load(open(os.path.join(HERE, 'bank.json')))['glyphs'].items()}
    L = json.load(open(os.path.join(HERE, 'lined.json')))
    return [(r['target'], [np.asarray(s, float) for s in r['strokes']]) for r in L], G


if __name__ == '__main__':
    for k, v in measure(*load()).items():
        print(f'{k:22s} median {v[0]:7.3f}   spread between lines (sd) {v[1]:.3f}')
