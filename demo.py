"""End-to-end demo: text -> strokes -> G-code -> replay -> preview PNGs."""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config
from gcode import replay, strokes_to_gcode
from layout import PageWriter
from preview import plot_strokes

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
os.makedirs(OUT, exist_ok=True)


def main(seed: int = 7):
    cfg = Config(seed=seed)
    w = PageWriter(cfg)
    w.field('Name: Reyansh Rastogi', 15, 20, max_width=90)
    w.field('Date: 12/15/2026', 130, 20, max_width=60)
    w.paragraph('1) Solve for x: 3x + 7 = 22. Subtract 7 from both sides to get 3x = 15, then divide by 3, so x = 5.',
                15, 40, width=185)
    w.paragraph('2) The slope of the line through (2, 3) and (6, 11) is (11 - 3) / (6 - 2) = 2.', 15, 70, width=185)
    strokes = w.strokes()
    g, st = strokes_to_gcode(strokes, cfg)
    path = os.path.join(OUT, 'demo.gcode')
    open(path, 'w').write(g)
    print(f'{path}: {st.lines} lines, {st.strokes} strokes, pen-down {st.pen_down_mm:.0f} mm, '
          f'travel {st.travel_mm:.0f} mm, est {st.est_seconds/60:.1f} min, bbox {tuple(round(v,1) for v in st.machine_bbox)}')

    # verify: replay the G-code, convert back to page space, compare with the intended strokes
    rp = replay(g, cfg)
    m = cfg.machine
    back = [np.stack([s[:, 0] - m.paper_x0, (s[:, 1] - m.paper_y0) * m.y_sign], axis=1) for s in rp]
    print(f'replay strokes {len(back)} vs intended {len(strokes)}')
    plot_strokes([np.stack([s[:, 0], -s[:, 1]], axis=1) for s in back], os.path.join(OUT, 'demo_replay.png'),
                 title='replayed from G-code (pen-down only)', lw=0.8)
    return strokes, back


if __name__ == '__main__':
    main()
