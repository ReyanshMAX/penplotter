"""Eye-check previews of the glyph-bank backend, drawn from replayed G-code (not from the strokes directly).

    python3 -I preview_glyphbank.py
      out/glyphbank_page4.png     every page-4 item string, 3 renders each
      out/glyphbank_symbols.png   all 3 variants of every digit and symbol, plus the page-4 letters
      out/glyphbank_paragraph.png page-4 paragraph at the config defaults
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
from gcode import replay, strokes_to_gcode
from layout import PageWriter

OUT = os.path.join(HERE, 'out')


def draw(ax, strokes, x=0.0, y=0.0):
    """Page-space strokes (y down) shifted by (x, y)."""
    for s in strokes:
        dot = len(s) == 1 or np.ptp(s, axis=0).max() < 1e-6
        ax.plot(s[:, 0] + x, s[:, 1] + y, color='k', lw=1.3, marker='o' if dot else None, ms=1.8, solid_capstyle='round')


def through_gcode(w: PageWriter):
    m = w.cfg.machine
    rp = replay(strokes_to_gcode(w.strokes(), w.cfg)[0], w.cfg)
    return [np.stack([s[:, 0] - m.paper_x0, (s[:, 1] - m.paper_y0) * m.y_sign], 1) for s in rp]


def finish(fig, ax, name):
    ax.set_aspect('equal')
    ax.invert_yaxis()
    ax.axis('off')
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(path)


def main():
    boxes = json.load(open(os.path.join(HERE, 'template', 'layout.json')))['boxes']
    items = [b['target'] for b in boxes if b['kind'] == 'item']
    para = next(b['target'] for b in boxes if b['kind'] == 'paragraph')

    fig, ax = plt.subplots(figsize=(15, 15))
    for col in range(3):
        w = PageWriter(Config(seed=col))
        for i, t in enumerate(items):
            w.field(t, 5, 10 + 11 * i, max_width=75)
            if col == 0:
                ax.text(-2, 10 + 11 * i, t, ha='right', fontsize=9, color='#2060c0')
        draw(ax, through_gcode(w), x=75 * col)
    finish(fig, ax, 'glyphbank_page4.png')

    w = PageWriter(Config())
    w.bank.g = {c: v[:3] for c, v in w.bank.g.items()}      # the boxed samples; pieces cut from lines are in the other previews
    chars = [c for c in w.bank.g if not c.isalpha() or not c.isascii() or len(c) > 1]
    chars += sorted({c for t in items for c in t if c.isalpha()})
    k = w.cfg.human.x_height_mm / w.bank.stats['x_height']
    fig, ax = plt.subplots(figsize=(15, 13))
    for i, c in enumerate(chars):
        x, y = 34 * (i % 7), 13 * (i // 7)
        ax.text(x - 2, y, c, ha='right', fontsize=9, color='#2060c0')
        ax.plot([x, x + 27], [y, y], color='#cccccc', lw=0.5)
        for v, st in enumerate(w.bank.g[c]):
            draw(ax, [s * [k, -k] for s in st], x + 9 * v, y)
    finish(fig, ax, 'glyphbank_symbols.png')

    w = PageWriter(Config(seed=0))
    w.paragraph(para, 5, 10, 185)
    fig, ax = plt.subplots(figsize=(15, 5))
    draw(ax, through_gcode(w))
    finish(fig, ax, 'glyphbank_paragraph.png')


if __name__ == '__main__':
    main()
