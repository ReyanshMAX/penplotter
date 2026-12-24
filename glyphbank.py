"""Glyph-bank handwriting backend built from the user's own template pages.

bank.json (from extract/extract.py): glyphs[char] -> variants, each with strokes in mm
(x from box left, y ABOVE baseline). This module normalises them, measures style stats, and
composes single lines (mm, baseline y=0, y UP). layout.PageWriter flips y and places them on the page.
"""
from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BANK = os.path.join(HERE, 'extract', 'bank.json')

LOWER_X = 'acemnorsuvwxz'          # x-height letters
CAPS = 'ABCDEFGHIJKLMNOPRSTUVWXYZ'
DIGITS = '0123456789'

# Native-size spacing between glyph bounding boxes. GUESSES, not measured (OPEN_QUESTIONS Q5).
GAP_MM = 1.0
SPACE_MM = 3.2


def _bbox(strokes):
    pts = np.vstack([np.asarray(s) for s in strokes])
    return pts.min(0), pts.max(0)


class GlyphBank:
    def __init__(self, path: str = DEFAULT_BANK, rng: np.random.Generator | None = None):
        raw = json.load(open(path))
        self.rng = rng or np.random.default_rng()
        self.g: dict[str, list[list[np.ndarray]]] = {}
        for ch, variants in raw['glyphs'].items():
            for v in variants:
                st = [np.asarray(s, float) for s in v['strokes'] if len(s)]
                if not st:
                    continue
                lo, _ = _bbox(st)
                st = [s - np.array([lo[0], 0.0]) for s in st]       # left edge -> x=0, keep baseline y=0
                self.g.setdefault(ch, []).append(st)
        self.lines = raw['lines']
        self.stats = self._measure()

    # ---- measurement -------------------------------------------------
    def _heights(self, chars, which='top'):
        out = []
        for c in chars:
            for st in self.g.get(c, []):
                lo, hi = _bbox(st)
                out.append(hi[1] if which == 'top' else lo[1])
        return np.array(out)

    def _widths(self, chars):
        return np.array([_bbox(st)[1][0] for c in chars for st in self.g.get(c, [])])

    def _measure(self) -> dict:
        s = {}
        s['x_height'] = float(np.median(self._heights(LOWER_X)))
        s['cap_height'] = float(np.median(self._heights(CAPS)))
        s['digit_height'] = float(np.median(self._heights(DIGITS)))
        s['ascender'] = float(np.median(self._heights('bdfhklt')))
        s['descender'] = float(np.median(self._heights('gjpqy', 'bottom')))
        s['median_width_lower'] = float(np.median(self._widths(LOWER_X)))
        s['median_width_digit'] = float(np.median(self._widths(DIGITS)))
        # slant from near-vertical strokes of 1, l, I, |: angle of PCA main axis from vertical
        sl = []
        for c in '1lI':
            for st in self.g.get(c, []):
                p = max(st, key=len)
                if len(p) < 6:
                    continue
                d = p[-1] - p[0]
                if abs(d[1]) > 3.0:
                    sl.append(np.degrees(np.arctan2(d[0], d[1])))    # + = leans right when y up
        s['slant_deg'] = float(np.median(sl)) if sl else 0.0
        # baseline drift on whole-line boxes: slope of median-ink y across x
        dr = []
        for ln in self.lines:
            if ln['kind'] != 'line' or not ln['strokes']:
                continue
            pts = np.vstack([np.asarray(q) for q in ln['strokes'] if len(q)])
            if len(pts) > 50 and np.ptp(pts[:, 0]) > 60:
                dr.append(np.polyfit(pts[:, 0], pts[:, 1], 1)[0])
        s['line_drift_mm_per_mm'] = float(np.median(dr)) if dr else 0.0
        # inter-glyph gap in digit runs: not measurable from isolated boxes, use ratio of width
        s['n_variants'] = {c: len(v) for c, v in self.g.items()}
        return s

    # ---- composition -------------------------------------------------
    def has(self, ch: str) -> bool:
        return ch in self.g

    def glyph(self, ch: str, x_height_mm: float | None = None, jitter: float = 0.0):
        """One random variant, scaled so the user's own x-height maps to x_height_mm (None = native size)."""
        st = self.g[ch][int(self.rng.integers(len(self.g[ch])))]
        k = 1.0 if x_height_mm is None else x_height_mm / self.stats['x_height']
        out = [s * k for s in st]
        if jitter > 0:
            rot = self.rng.normal(0, np.radians(jitter * 2.0))
            sc = 1 + self.rng.normal(0, jitter * 0.03)
            c, sn = np.cos(rot), np.sin(rot)
            R = np.array([[c, -sn], [sn, c]]) * sc
            out = [s @ R.T for s in out]
        return out

    def order_strokes(self, strokes: list[np.ndarray]) -> list[np.ndarray]:
        """Drawing order for ONE glyph: start at the leftmost stroke end, then always go to the nearest remaining
        stroke end, reversing a stroke if its far end is closer. Shortens pen-up travel; it is not the order the
        owner writes in (the skeleton does not record that). text() calls it per glyph, so a line runs left to right."""
        left = list(strokes)
        out: list[np.ndarray] = []
        while left:
            ends = [(i, rev, s[-1] if rev else s[0]) for i, s in enumerate(left) for rev in (False, True)]
            if out:
                pos = out[-1][-1]
                i, rev, _ = min(ends, key=lambda e: float(np.linalg.norm(e[2] - pos)))
            else:
                i, rev, _ = min(ends, key=lambda e: float(e[2][0]))
            s = left.pop(i)
            out.append(s[::-1] if rev else s)
        return out

    def text(self, text: str, x_height_mm: float | None = None, gap_mm: float | None = None, space_mm: float | None = None,
             jitter: float = 0.35, missing: str = '?'):
        """Compose a single line. Returns (strokes, width_mm, missing_chars); strokes are y-up, baseline y=0, x from 0."""
        k = 1.0 if x_height_mm is None else x_height_mm / self.stats['x_height']
        gap = (gap_mm if gap_mm is not None else GAP_MM) * k
        space = (space_mm if space_mm is not None else SPACE_MM) * k
        x = 0.0
        strokes, miss = [], []
        for ch in text:
            if ch == ' ':
                x += space
                continue
            if ch not in self.g:
                miss.append(ch)
                if missing not in self.g:
                    continue
                ch = missing
            gl = self.order_strokes(self.glyph(ch, x_height_mm, jitter))
            lo, hi = _bbox(gl)
            dy = self.rng.normal(0, 0.12 * k * jitter)
            for s in gl:
                strokes.append(s + np.array([x - lo[0], dy]))
            x += (hi[0] - lo[0]) + gap
        return strokes, max(x - gap, 0.0), miss
