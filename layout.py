"""Text -> page-space strokes. Handles unsupported characters, wrapping, and field placement.

Backend is cfg.human.backend: 'glyphbank' (owner's handwriting) or 'neural' (hwsynth).

Public API:
    w = PageWriter(cfg)
    w.paragraph(text, x, y_baseline, width)           # wrapped paragraph
    w.field(text, x, y_baseline, max_width)           # single-line answer in a box
    strokes = w.strokes()                             # page-space, y down, mm, in writing order
"""
from __future__ import annotations

import re

import numpy as np
from scipy.spatial import cKDTree

from config import Config
from glyphbank import GlyphBank
from humanize import baseline_warp, resample, tremor
from hwsynth import CHAR_TO_IDX, HandwritingModel
from strokes import prepare_line_aligned

# Characters the model cannot draw -> procedural glyphs (unit box: x 0..w, y 0..1 where 1 = x-height*1.0, y up)
_GLYPHS: dict[str, tuple[float, list[list[tuple[float, float]]]]] = {
    '+': (0.9, [[(0.1, 0.5), (0.8, 0.5)], [(0.45, 0.1), (0.45, 0.9)]]),
    '=': (0.9, [[(0.1, 0.65), (0.8, 0.65)], [(0.1, 0.3), (0.8, 0.3)]]),
    '/': (0.6, [[(0.5, 1.3), (0.05, -0.2)]]),
    '*': (0.7, [[(0.35, 0.2), (0.35, 0.9)], [(0.05, 0.75), (0.65, 0.35)], [(0.05, 0.35), (0.65, 0.75)]]),
    '\x02': (0.8, [[(0.1, 0.9), (0.7, 0.1)], [(0.1, 0.1), (0.7, 0.9)]]),   # variable x
    '\x01': (0.7, [[(0.05, 0.5), (0.65, 0.5)]]),   # math minus
    '<': (0.8, [[(0.7, 0.9), (0.1, 0.5), (0.7, 0.1)]]),
    '>': (0.8, [[(0.1, 0.9), (0.7, 0.5), (0.1, 0.1)]]),
    '%': (1.2, [[(0.85, 1.3), (0.25, -0.1)], [(0.1, 1.0), (0.3, 1.0), (0.3, 0.7), (0.1, 0.7), (0.1, 1.0)],
                [(0.75, 0.4), (0.95, 0.4), (0.95, 0.1), (0.75, 0.1), (0.75, 0.4)]]),
}
_ALIASES = {'×': '*', '÷': '/', '−': '-', '–': '-', '—': '-', '’': "'", '‘': "'", '“': '"', '”': '"',
            'Q': 'O', 'X': 'x', 'Z': 'z', '\t': ' ', ' ': ' ', '[': '(', ']': ')', '{': '(', '}': ')',
            '_': '-', '\\': '/', '&': '+', '@': 'a', '$': 'S', '^': "'", '~': '-', '|': 'l', '`': "'"}


def sanitize(text: str) -> str:
    out = []
    for ch in text:
        ch = _ALIASES.get(ch, ch)
        out.append(ch)
    return ''.join(out)


# Glyph backend: only same-character typography. None of _ALIASES' lookalike swaps (Q->O, [->( ...): the bank has those.
_BANK_ALIASES = {'−': '-', '–': '-', '—': '-', '’': "'", '‘': "'", '“': '"', '”': '"', '\t': ' ', '\u00a0': ' '}


def _supported(ch: str) -> bool:
    return ch in CHAR_TO_IDX and ch != '\x00'


_VAR_X = re.compile(r'(?<![A-Za-z])x(?![A-Za-z])')
_MINUS = re.compile(r'(?:(?<=[\d\)\s])|^)-(?=[\d\(\sA-Za-z])')


def _plan(text: str) -> tuple[str, list[tuple[int, str, float]]]:
    """Return (model_text, marks). Each unsupported symbol becomes ONE space in model_text; marks are
    (index_of_that_space, glyph_char, pad_mm_factor). Spaces around a symbol are folded into its padding."""
    text = _MINUS.sub('\x01', sanitize(text))
    text = _VAR_X.sub('\x02', text)
    out: list[str] = []
    marks: list[tuple[int, str, float]] = []
    ph: set[int] = set()          # indices in `out` that are glyph placeholders
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in _GLYPHS:
            had_space = bool(out and out[-1] == ' ' and (len(out) - 1) not in ph)
            if had_space:
                out.pop()
            j = i + 1
            if j < n and text[j] == ' ':
                had_space = True
                j += 1
            if out and (len(out) - 1) in ph:        # glyph directly after another glyph: share its placeholder
                marks.append((len(out) - 1, ch, 0.55 if had_space else 0.2))
            else:
                marks.append((len(out), ch, 0.55 if had_space else 0.2))
                ph.add(len(out))
                out.append(' ')
            i = j
        elif _supported(ch):
            out.append(ch)
            i += 1
        else:
            i += 1
    return ''.join(out), marks


class PageWriter:
    def __init__(self, cfg: Config, model: HandwritingModel | None = None):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        backend = cfg.human.backend
        if backend not in ('glyphbank', 'neural'):
            raise ValueError(f"Human.backend must be 'glyphbank' or 'neural', got {backend!r}")
        self.bank = GlyphBank(rng=self.rng) if backend == 'glyphbank' else None
        self.model = (model or HandwritingModel(rng=self.rng)) if backend == 'neural' else None
        self._out: list[np.ndarray] = []
        self.last_nll: list[float] = []
        self._char_w: float | None = None   # mm per char at current x-height, learned from samples

    # ---- low level ----------------------------------------------------
    def _glyph(self, ch: str, x_h: float) -> tuple[list[np.ndarray], float]:
        gw, polys = _GLYPHS[ch]
        res = []
        for p in polys:
            q = np.array(p, float) * x_h
            q += self.rng.normal(0, 0.03 * x_h, q.shape)         # shape wobble
            res.append(q)
        return res, gw * x_h

    @staticmethod
    def _coverage(mt: str, idx: np.ndarray, min_pts: int = 3) -> float:
        """Fraction of visible characters the attention actually dwelt on (>= min_pts points)."""
        cnt = np.bincount(idx, minlength=len(mt) + 1)
        vis = [i for i, c in enumerate(mt) if c != ' ']
        if not vis:
            return 1.0
        return sum(cnt[i] >= min_pts for i in vis) / len(vis)

    def _bank_line(self, text: str, x_h: float) -> tuple[list[np.ndarray], float]:
        """One line from the glyph bank at baseline y=0 (y up), x from 0, scaled to x-height x_h."""
        text = ''.join(_BANK_ALIASES.get(c, c) for c in text)
        bad = sorted({c for c in text if c != ' ' and not self.bank.has(c)})
        if bad:
            raise ValueError(f'characters not in the glyph bank: {bad} in {text!r}')
        st, w, _ = self.bank.text(text, x_height_mm=x_h)
        return st, w

    def _line(self, text: str, x_h: float) -> tuple[list[np.ndarray], float]:
        if self.bank is not None:
            return self._bank_line(text, x_h)
        return self._neural_line(text, x_h)

    def _neural_line(self, text: str, x_h: float) -> tuple[list[np.ndarray], float]:
        """One line at baseline y=0 (y up), x from 0. The line is cut into <= CHUNK chars at real spaces; each
        chunk is sampled on its own (the model drifts on long strings) and chunks are joined with a word gap."""
        mt, marks = _plan(text)
        ph = {m[0] for m in marks}
        # tokens split at real spaces only
        toks, start = [], 0
        for i, c in enumerate(mt + ' '):
            if c == ' ' and i not in ph:
                if i > start:
                    toks.append((start, i))
                start = i + 1
        chunks, cur = [], None
        for (a_, b_) in toks:
            if cur is not None and b_ - cur[0] <= self.CHUNK:
                cur = (cur[0], b_)
            else:
                if cur is not None:
                    chunks.append(cur)
                cur = (a_, b_)
        if cur is not None:
            chunks.append(cur)
        strokes: list[np.ndarray] = []
        cursor = 0.0
        for (a_, b_) in chunks:
            sub = mt[a_:b_]
            sm = [(j - a_, ch, pf) for (j, ch, pf) in marks if a_ <= j < b_]
            st, w = self._chunk(sub, sm, x_h)
            strokes += [p + np.array([cursor, 0.0]) for p in st]
            cursor += w + 0.9 * x_h
        return strokes, max(cursor - 0.9 * x_h, 0.0)

    CHUNK = 26
    LINE_TRIES = 12
    LINE_CLEAR_MM = 0.4       # least ink distance between paragraph lines (glyph backend)

    def _chunk(self, mt: str, marks: list[tuple[int, str, float]], x_h: float) -> tuple[list[np.ndarray], float]:
        h = self.cfg.human
        best = None
        for attempt in range(h.max_tries):
            off, cidx = self.model.sample_aligned(mt, bias=h.bias, style=h.style)
            st, idxs = prepare_line_aligned(off, cidx, x_h)
            cov = self._coverage(mt, np.concatenate(idxs))
            wmm = max(s_[:, 0].max() for s_ in st)
            per_char = wmm / max(len(mt), 1) / x_h
            if cov < 0.97 or not (0.5 <= per_char <= 1.8):
                continue                                  # alignment failure: cheap reject, no scoring
            nll = self.model.nll(mt, off, h.style)
            if best is None or nll < best[0]:
                best = (nll, st, idxs)
            if nll <= h.nll_accept:
                break
        if best is None:                                  # every try failed the cheap checks: keep the last one
            best = (0.0, st, idxs)
        self.last_nll.append(best[0])
        best = (best[0], best[1], best[2])
        _, st, idxs = best
        st = [p.copy() for p in st]
        i_first = [int(ix[0]) for ix in idxs]
        i_last = [int(ix[-1]) for ix in idxs]
        glyph_items: list[tuple[float, list[np.ndarray]]] = []   # (stroke-order key, strokes)
        prev_end = -1e9
        n_st = len(st)
        last_jk: tuple[int, int] | None = None
        for (j, ch, pad_f) in sorted(marks, key=lambda m: m[0]):
            gs, gw = self._glyph(ch, x_h)
            pad = pad_f * x_h
            # candidate boundaries k (between stroke k and k+1; k=-1 is before the first, k=n-1 after the last)
            best_k, best_dx = None, -1e9
            for k in (range(-1, n_st) if not (last_jk and last_jk[0] == j) else []):
                lo = i_last[k] if k >= 0 else -1
                hi = i_first[k + 1] if k + 1 < n_st else 10 ** 9
                if lo <= j <= hi or (lo < j and hi > j):
                    xa_k = st[k][-1, 0] if k >= 0 else 0.0
                    xb_k = st[k + 1][0, 0] if k + 1 < n_st else xa_k
                    if xb_k - xa_k > best_dx:
                        best_dx, best_k = xb_k - xa_k, k
            if last_jk and last_jk[0] == j:
                best_k = last_jk[1]
            if best_k is None:     # fall back: first stroke that starts after j
                best_k = next((k for k in range(-1, n_st) if (i_first[k + 1] if k + 1 < n_st else 10 ** 9) > j), n_st - 1)
            k = best_k
            last_jk = (j, k)
            left = np.vstack(st[:k + 1])[:, 0].max() if k >= 0 else 0.0
            xa = max(left, prev_end)
            xb = np.vstack(st[k + 1:])[:, 0].min() if k + 1 < n_st else xa
            need = gw + 2 * pad
            delta = max(need - (xb - xa), 0.0)
            for q in range(k + 1, n_st):
                st[q][:, 0] += delta
            glyph_items.append((k + 0.5 + 1e-3 * j, [g + np.array([xa + pad, 0.0]) for g in gs]))
            prev_end = xa + need
        items = [(float(i), [p]) for i, p in enumerate(st)] + glyph_items
        items.sort(key=lambda t: t[0])
        strokes = [p for _, grp in items for p in grp]
        width = max(p[:, 0].max() for p in strokes)
        return strokes, float(width)

    # ---- placement ------------------------------------------------------
    def _place(self, strokes_up: list[np.ndarray], x: float, y: float, scale: float = 1.0,
               slant_deg: float | None = None) -> list[np.ndarray]:
        h = self.cfg.human
        sl = self.rng.normal(0, h.slant_jitter_deg) if slant_deg is None else slant_deg
        if self.bank is not None:
            sl += h.slant_deg
        st = baseline_warp([s * scale for s in strokes_up], h.baseline_drift_mm, h.drift_wavelength_mm, self.rng, sl)
        tilt, mid = 0.0, 0.0
        if self.bank is not None and st:
            tilt = np.tan(np.radians(self.rng.normal(0, h.tilt_jitter_deg)))
            mid = 0.5 * max(s[:, 0].max() for s in st)       # turn about the middle of the line
        out = []
        for s in st:
            if self.bank is None:
                s = tremor(s, h.tremor_mm, self.rng)
            else:
                s = s + np.stack([0 * s[:, 0], tilt * (s[:, 0] - mid)], axis=1)
            out.append(np.stack([x + s[:, 0], y - s[:, 1]], axis=1))     # flip y: page y is down
        return out

    def field(self, text: str, x: float, y: float, max_width: float | None = None) -> float:
        """One line at baseline y. If wider than max_width, scale down (to 80%) then error. Returns width used."""
        h = self.cfg.human
        sc = 1.0 + self.rng.normal(0, h.scale_jitter)
        for attempt in range(4):
            st, w = self._line(text, h.x_height_mm)
            w *= sc
            if max_width is None or w <= max_width:
                break
            if w * 0.8 <= max_width:
                sc *= max_width / w
                break
        else:
            raise ValueError(f'text too wide for field ({w:.0f} mm > {max_width:.0f} mm): {text!r}')
        if max_width is not None and w > max_width:
            sc *= max_width / w
            w = max_width
        self._out += self._place(st, x, y, scale=sc)
        return w

    def paragraph(self, text: str, x: float, y: float, width: float, line_pitch: float | None = None) -> float:
        """Greedy-wrap, render each line. Returns baseline y of the last line.
        Glyph backend wraps on real word widths; neural on an estimated char width."""
        h = self.cfg.human
        pitch = line_pitch or h.line_pitch_mm
        if self.bank is not None:
            return self._bank_paragraph(text, x, y, width, pitch)
        cw = self._char_w or 0.9 * h.x_height_mm
        words = text.split()
        lines, cur = [], ''
        for wd in words:
            trial = (cur + ' ' + wd).strip()
            if (len(trial) * cw > width or len(trial) > 60) and cur:
                lines.append(cur)
                cur = wd
            else:
                cur = trial
        if cur:
            lines.append(cur)
        yy = y
        for ln in lines:
            used = self.field(ln, x, yy, max_width=width)
            if len(ln) > 8:
                self._char_w = used / len(ln) * 0.97 if self._char_w is None else 0.7 * self._char_w + 0.3 * used / len(ln)
            yy += pitch
        return yy - pitch

    def _bank_paragraph(self, text: str, x: float, y: float, width: float, pitch: float) -> float:
        """Each word is composed once, so the widths used for wrapping are the widths drawn."""
        h = self.cfg.human
        k = h.x_height_mm / self.bank.stats['x_height']
        lines: list[tuple[list[np.ndarray], float]] = []
        words: list[list[str]] = []
        for word in text.split():
            st, w = self._bank_line(word, h.x_height_mm)
            if w * 0.8 > width:
                raise ValueError(f'word too wide for paragraph ({w:.0f} mm > {width:.0f} mm): {word!r}')
            sep = self.bank.space() * k                       # varies per word, as in bank.text
            if lines and lines[-1][1] + sep + w <= width:
                cur, cw = lines[-1]
                words[-1].append(word)
                lines[-1] = (cur + [s + np.array([cw + sep, 0.0]) for s in st], cw + sep + w)
            else:
                lines.append((st, w))
                words.append([word])
        above = None
        for i, (st, w) in enumerate(lines):
            best = None
            for _ in range(self.LINE_TRIES):                  # a tail hits the line above: redraw this line
                sc = min(1.0 + self.rng.normal(0, h.scale_jitter), width / w if w > 0 else 1.0)
                placed = self._place(st, x, y + i * pitch, scale=sc)
                pts = np.vstack([resample(s, 0.2) for s in placed])
                gap = np.inf if above is None else float(above.query(pts)[0].min())
                if best is None or gap > best[0]:
                    best = (gap, placed, pts)
                if gap >= self.LINE_CLEAR_MM:
                    break
                st, w = self._bank_line(' '.join(words[i]), h.x_height_mm)
            self._out += best[1]
            above = cKDTree(best[2])
        return y + (len(lines) - 1) * pitch

    def strokes(self) -> list[np.ndarray]:
        return list(self._out)
