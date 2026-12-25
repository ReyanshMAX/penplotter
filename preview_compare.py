"""Phase 3 check: his real notebook lines above the same text generated, same scale. -> out/compare_real_generated.png

    python3 -I preview_compare.py
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from config import Config
from layout import PageWriter

LINES = [1, 4, 7, 14, 21, 25, 33, 36]          # lined.json lines without scribbles


def main():
    recs = json.load(open(os.path.join(HERE, 'extract', 'lined.json')))
    w = PageWriter(Config(seed=11))
    fig, ax = plt.subplots(figsize=(15, 17))
    for n, i in enumerate(LINES):
        r = recs[i]
        real = [np.asarray(s, float) for s in r['strokes']]
        x0 = min(s[:, 0].min() for s in real)
        w._out = []
        w.field(r['target'], 0, 0)
        for lab, y, st in (('real', 22 * n, [np.stack([s[:, 0] - x0, -s[:, 1]], 1) for s in real]), ('generated', 22 * n + 9.5, w.strokes())):
            c = '#1a3fb0' if lab == 'real' else 'k'
            ax.text(-3, y, lab, ha='right', fontsize=9, color=c)
            for s in st:
                dot = np.ptp(s, axis=0).max() < 1e-6
                ax.plot(s[:, 0], s[:, 1] + y, color=c, lw=1.4, marker='o' if dot else None, ms=1.9, solid_capstyle='round')
    ax.set_aspect('equal'); ax.invert_yaxis(); ax.axis('off')
    path = os.path.join(HERE, 'out', 'compare_real_generated.png')
    fig.savefig(path, dpi=100, bbox_inches='tight')
    print(path)


if __name__ == '__main__':
    main()
