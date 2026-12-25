"""Matplotlib previews. Pen-down strokes black, pen-up travel moves light grey dashed."""
from __future__ import annotations

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot_strokes(strokes: list[np.ndarray], path: str, width_in: float = 12, title: str | None = None,
                 travel: bool = False, lw: float = 0.9):
    allp = np.vstack(strokes)
    w = allp[:, 0].max() - allp[:, 0].min()
    h = allp[:, 1].max() - allp[:, 1].min()
    fig, ax = plt.subplots(figsize=(width_in, max(1.5, width_in * h / max(w, 1e-6) + 0.6)))
    prev_end = None
    for s in strokes:
        if travel and prev_end is not None:
            ax.plot([prev_end[0], s[0, 0]], [prev_end[1], s[0, 1]], color='#bbbbbb', lw=0.5, ls='--')
        dot = np.ptp(s, axis=0).max() < 1e-6                 # a line of zero length would be invisible
        ax.plot(s[:, 0], s[:, 1], color='k', lw=lw, marker='o' if dot else None, ms=1.8 * lw, solid_capstyle='round')
        prev_end = s[-1]
    ax.set_aspect('equal')
    ax.axis('off')
    if title:
        ax.set_title(title, fontsize=9)
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)
