"""Glyph-bank handwriting backend built from the user's own template pages.

bank.json (from extract/extract.py): glyphs[char] -> variants, each with strokes in mm
(x from box left, y ABOVE baseline). This module normalises them, measures style stats, and
composes single lines (mm, baseline y=0, y UP). layout.PageWriter flips y and places them on the page.
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BANK = os.path.join(HERE, 'extract', 'bank.json')

LOWER_X = 'acemnorsuvwxz'          # x-height letters
CAPS = 'ABCDEFGHIJKLMNOPRSTUVWXYZ'
DIGITS = '0123456789'

DEFAULT_SPACING = os.path.join(HERE, 'extract', 'spacing.json')
DEFAULT_RUNS = os.path.join(HERE, 'extract', 'runs.json')           # pieces cut from his lines, all candidates
DEFAULT_RUNS_OK = os.path.join(HERE, 'extract', 'runs_ok.json')     # {id: letters} approved by eye; only these are used

# Composition constants, mm at boxed-glyph size (multiplied by the same scale as the glyphs).
CLEAR_MM = 0.45          # least ink-to-ink distance between neighbours that are not joined
JOIN_MIN_RATE = 0.5      # a connecting curve is generated only for pairs he joins at least this often
JOIN_MAX_MM = 4.0        # longest connecting stroke; a pair needing more stays unjoined
MIN_OBS = 2              # characters seen fewer times than this in the line boxes keep their boxed height


def _bbox(strokes):
    pts = np.vstack([np.asarray(s) for s in strokes])
    return pts.min(0), pts.max(0)


class GlyphBank:
    def __init__(self, path: str = DEFAULT_BANK, rng: np.random.Generator | None = None,
                 spacing: str = DEFAULT_SPACING):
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
        self.stats = self._measure()                                  # boxed sizes, before heights are corrected
        sp = json.load(open(spacing))
        s = np.array(sp['space'])                                      # middle 96%: the extremes are misaligned words
        self.spaces = np.maximum(s[(s >= np.percentile(s, 2)) & (s <= np.percentile(s, 98))], CLEAR_MM)
        self._fit_gaps(sp['gap'])
        self._fix_heights(sp['height'])
        self._load_runs()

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

    # ---- spacing, joins, heights measured on the page 3/4 lines (extract/spacing.py) ----
    def _fit_gaps(self, gap: dict[str, list]):
        """Gap and join rate for any pair: his median for that pair, pulled toward (typical gap after the left
        character + before the right one) when the pair was seen only a few times or never."""
        obs = [(k[0], k[1], g, j) for k, v in gap.items() for g, j in v]
        free = [o for o in obs if not (o[3] and o[0].islower() and o[1].islower())]
        tied = [o for o in obs if o[3] and o[0].islower() and o[1].islower()]
        self._gap = self._pair_model(free, [o[2] for o in free])         # joined pairs sit differently: fitted apart
        self._gap_joined = self._pair_model(tied, [o[2] for o in tied])
        low = [o for o in obs if o[0].islower() and o[1].islower()]     # only lowercase pairs are ever joined
        self._join = self._pair_model(low, [float(o[3]) for o in low])

    @staticmethod
    def _pair_model(obs, y):
        y = np.clip(y, *np.percentile(y, [2, 98]))
        cols = {k: i for i, k in enumerate(sorted({('L', o[0]) for o in obs} | {('R', o[1]) for o in obs}))}
        A = np.zeros((len(obs), len(cols)))
        for i, o in enumerate(obs):
            A[i, cols['L', o[0]]] = A[i, cols['R', o[1]]] = 1.0
        mu = float(np.median(y))
        w = np.linalg.solve(A.T @ A + 2.0 * np.eye(len(cols)), A.T @ (y - mu))
        base = lambda a, b: mu + sum(w[cols[c]] for c in (('L', a), ('R', b)) if c in cols)
        seen: dict[tuple[str, str], list[float]] = {}
        for o, v in zip(obs, y):
            seen.setdefault((o[0], o[1]), []).append(v)
        rates = set(np.unique(y)) <= {0.0, 1.0}

        def predict(a: str, b: str) -> float:
            v = seen.get((a, b), [])
            mid = 0.0 if not v else float(np.mean(v) if rates else np.median(v))
            return (len(v) * mid + 1.0 * base(a, b)) / (len(v) + 1.0)
        return predict

    def _fix_heights(self, height: dict[str, list[float]]):
        """Move every boxed variant to the height the character has in his lines."""
        for ch, h in height.items():
            if len(h) < MIN_OBS:
                continue
            for i, st in enumerate(self.g.get(ch, [])):
                lo, hi = _bbox(st)
                on_line = ch.isalnum() and ch.isascii() and ch not in 'gjpqy'          # same rule as extract/spacing.py
                now = lo[1] if on_line else 0.5 * (lo[1] + hi[1])
                self.g[ch][i] = [s + np.array([0.0, float(np.median(h)) - now]) for s in st]

    def _load_runs(self):
        """Approved pieces cut from his lines: single letters become extra variants, joined ones go to self.runs."""
        ok = json.load(open(DEFAULT_RUNS_OK))
        self.runs: dict[str, list[list[np.ndarray]]] = {}
        found = set()
        for letters, pieces in json.load(open(DEFAULT_RUNS)).items():
            for p in pieces:
                if ok.get(p['id']) == letters:
                    found.add(p['id'])
                    st = [np.asarray(s, float) for s in p['strokes']]
                    (self.g if len(letters) == 1 else self.runs).setdefault(letters, []).append(st)
        if len(found) != len(ok):
            raise ValueError(f'runs_ok.json does not match runs.json: {sorted(set(ok) - found)[:5]} ... re-approve the pieces')
        self._max_run = max(map(len, self.runs), default=1)
        self._run_pairs = {k for k in self.runs if len(k) == 2}

    def _split(self, word: str, join: bool) -> list[str]:
        """Cut text into pieces: a real joined piece where he has one, taken as often as he joins those letters."""
        out, i = [], 0
        while i < len(word):
            n = 1
            for m in range(self._max_run if join else 1, 1, -1):
                w = word[i:i + m]
                if len(w) == m and w in self.runs and self.rng.random() < min(self.join_rate(a, b) for a, b in zip(w, w[1:])):
                    n = m
                    break
            out.append(word[i:i + n])
            i += n
        return out

    def space(self) -> float:
        """One word space, picked at random from the ones he actually left (mm at boxed-glyph size)."""
        return float(self.rng.choice(self.spaces))

    def pair_gap(self, a: str, b: str, joined: bool = False) -> float:
        return (self._gap_joined if joined else self._gap)(a, b)

    def join_rate(self, a: str, b: str) -> float:
        return float(np.clip(self._join(a, b), 0, 1)) if a.islower() and b.islower() else 0.0

    # ---- composition -------------------------------------------------
    def has(self, ch: str) -> bool:
        return ch in self.g

    def glyph(self, ch: str, x_height_mm: float | None = None, jitter: float = 0.0):
        """One random variant of a character or joined piece, scaled so the user's own x-height maps to x_height_mm (None = native size)."""
        pool = self.g[ch] if len(ch) == 1 or ch in self.g else self.runs[ch]
        st = pool[int(self.rng.integers(len(pool)))]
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

    @staticmethod
    def _connect(prev: list[np.ndarray], cur: list[np.ndarray], k: float):
        """Join two placed glyphs with one connecting curve. Returns (prev', merged stroke, cur') or None if the shapes
        do not allow it: the left glyph must have a stroke end near its right edge."""
        right = max(s[:, 0].max() for s in prev)
        ends = [(s[-1, 0], i, False) for i, s in enumerate(prev) if len(s) > 3] + \
               [(s[0, 0], i, True) for i, s in enumerate(prev) if len(s) > 3]
        ends = [e for e in ends if e[0] > right - 0.6 * k]
        if not ends:
            return None
        _, i, rev = max(ends)
        a = prev[i][::-1] if rev else prev[i]
        p = a[-1]
        # enter at the nearest stroke end on the left part of the next glyph, else touch its nearest ink
        lo, hi = _bbox(cur)
        cand = [(float(np.linalg.norm(q - p)), j, r_) for j, s in enumerate(cur) if len(s) > 3
                for r_, q in ((False, s[0]), (True, s[-1])) if q[0] < lo[0] + 0.35 * (hi[0] - lo[0])]
        near = min(((float(np.linalg.norm(s - p, axis=1).min()), j) for j, s in enumerate(cur) if len(s) > 3), default=None)
        if near is None:
            return None
        end = min(cand) if cand else None
        if end is not None and end[0] <= near[0] + 1.0 * k:
            d, j, r_ = end
            b = cur[j][::-1] if r_ else cur[j]
            q, tail = b[0], b[1:]
            t1 = b[min(3, len(b) - 1)] - b[0]
        else:
            d, j = near
            q, tail, t1 = cur[j][int(np.argmin(np.linalg.norm(cur[j] - p, axis=1)))], None, None
        if d > JOIN_MAX_MM * k:
            return None
        unit = lambda v: v / max(float(np.linalg.norm(v)), 1e-9)
        t0 = unit(a[-1] - a[-min(4, len(a))])
        t1 = unit(t1) if t1 is not None else unit(q - p)
        t = np.linspace(0, 1, max(3, int(np.ceil(d / (0.15 * k))) + 1))[1:, None]
        curve = ((2*t**3 - 3*t**2 + 1) * p + (t**3 - 2*t**2 + t) * d * 0.7 * t0 + (3*t**2 - 2*t**3) * q + (t**3 - t**2) * d * 0.7 * t1)
        merged = np.vstack([a, curve] + ([tail] if tail is not None else []))
        return prev[:i] + prev[i + 1:], merged, (cur[:j] + cur[j + 1:] if tail is not None else cur)

    def text(self, text: str, x_height_mm: float | None = None, gap_mm: float | None = None, space_mm: float | None = None,
             jitter: float = 0.35, missing: str = '?', join: bool = True):
        """Compose a single line. Returns (strokes, width_mm, missing_chars); strokes are y-up, baseline y=0, x from 0.
        gap_mm=None uses his measured pair gaps, space_mm=None a random one of his word spaces; a number forces one value. join draws connecting strokes between lowercase
        letters at the rate he joins that pair. Unjoined neighbours are pushed apart to at least CLEAR_MM."""
        k = 1.0 if x_height_mm is None else x_height_mm / self.stats['x_height']
        done: list[np.ndarray] = []
        prev: list[np.ndarray] = []          # strokes of the previous glyph (a joined run keeps its merged stroke here)
        pc, edge, pending, miss = '', 0.0, 0.0, []
        for ch in self._split(text, join):
            if ch == ' ':
                pending += (space_mm if space_mm is not None else self.space()) * k
                pc = ''
                continue
            if ch not in self.g and ch not in self.runs:
                miss.append(ch)
                if missing not in self.g:
                    continue
                ch = missing
            gl = self.order_strokes(self.glyph(ch, x_height_mm, jitter))
            dy = self.rng.normal(0, 0.12 * k * jitter)
            lo = _bbox(gl)[0][0]
            tree = cKDTree(np.vstack(prev)) if pc else None

            def place(joined: bool):
                g = 0.0 if not pc else (gap_mm if gap_mm is not None else self.pair_gap(pc, ch[0], joined)) * k
                out = [s + np.array([edge + pending + g - lo, dy]) for s in gl]
                pts = np.vstack(out)
                for step in range(200 if pc else 0):
                    if tree.query(pts + [0.1 * k * step, 0.0], distance_upper_bound=CLEAR_MM * k)[0].min() == np.inf:
                        return [s + np.array([0.1 * k * step, 0.0]) for s in out]
                return out

            # generated join only for pairs with no real joined sample (those were already offered in _split)
            rate = self.join_rate(pc, ch[0]) if pc and pc + ch[0] not in self._run_pairs else 0.0
            con = None
            if rate >= JOIN_MIN_RATE and self.rng.random() < rate and join:
                tied = place(True)
                con = self._connect(prev, tied, k)
            gl = tied if con else place(False)
            edge = max(edge, float(_bbox(gl)[1][0]))
            if con:
                done += con[0]
                prev = [con[1]] + con[2]
            else:
                done += prev
                prev = gl
            pc, pending = ch[-1], 0.0
        done += prev
        if done:                             # a descender tail can reach left of the first glyph's edge
            x0 = _bbox(done)[0][0]
            done = [s - np.array([x0, 0.0]) for s in done]
        return done, max(edge, 0.0), miss
