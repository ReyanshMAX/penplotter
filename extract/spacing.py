"""Real letter spacing, heights and joined pieces from the owner's lines. bank.json + lined.json -> spacing.json, runs.json.

    python3 -I spacing.py

For every line (page 3/4 boxes and the notebook pages) the known text is aligned to the ink: his own isolated glyphs (bank.json) are slid along the line and
the cheapest left-to-right placement is found by dynamic programming. Cost, in mm of pen line: glyph line that has no
ink under it + ink no glyph accounts for. Each accepted placement gives
  gap    = left edge of a glyph - right edge of the previous one (bounding boxes, what GlyphBank.text uses)
  joined = both letters are one connected piece of ink
  height = glyph bottom (middle for descenders and symbols) above the line he actually wrote on (robust straight fit per
           line, not the printed line)
  run    = a stretch of letters written as one connected piece ("the", "er", also single unjoined letters), with its ink
All lengths are divided by the line's own scale, so they are in the units of the boxed glyphs.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
D = 0.2                               # grid, mm
YLO, YHI = -9.0, 13.0
DY = np.arange(-3.0, 3.01, 0.3)
SCALES = (0.6, 0.65, 0.7, 0.75, 0.85, 1.0)    # he writes ~0.7x smaller in lines than in the single-letter boxes
TAU = 0.8                             # mm; a glyph point this far from ink counts as fully missed
FIT_OK = 0.35                         # accept a glyph if its mean miss (0..1) is below this
GAP_IN = (-2.0, 6.0)                  # search range inside a word, mm
GAP_SPACE = (0.0, 16.0)
ON_LINE = set('abcdehiklmnorstuABCDEFGHIKLMNOPRSTUVWXYZ')     # used to fit the written line; x z v w and digits are not

# Line breaks of the owner's copy of the page-4 paragraph, read off photos/p4.jpg.
PARA_LINES = ['To find the slope of a line, pick two points and divide',
              'the change in y by the change in x. For the points (2, 3)',
              'and (6, 11), the change in y is 8 and the change in x is 4, so',
              'the slope is 2. Then use y = mx + b with m = 2 and one point to',
              'solve for b. Check the answer by plugging in the other point.']


def _pts(strokes, step=0.3):
    """Points every ~step mm and the pen-line length each stands for."""
    P, W = [], []
    for s in strokes:                                         # (float32 below only to halve the lookup time)
        s = np.asarray(s, float)
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(s, axis=0), axis=1))]
        n = max(1, int(round(d[-1] / step)))
        t = (np.arange(n) + 0.5) * d[-1] / n
        P.append(np.stack([np.interp(t, d, s[:, 0]), np.interp(t, d, s[:, 1])], 1))
        W.append(np.full(n, max(d[-1] / n, step)))
    return np.vstack(P), np.concatenate(W)


def align(job):
    """-> [(char, space_before, left, right, y_mid, y_bottom, miss, scale)] in line order."""
    text, strokes, glyphs = job
    ink, iw = _pts(strokes, 0.1)
    x0 = ink[:, 0].min() - 4
    nx = int((ink[:, 0].max() + 4 - x0) / D) + 1
    ny = int((YHI - YLO) / D) + 1
    ix = ((ink[:, 0] - x0) / D).astype(int)
    grid = np.ones((nx, ny), bool)
    grid[ix, np.clip(((ink[:, 1] - YLO) / D).astype(int), 0, ny - 1)] = False
    miss = np.minimum(distance_transform_edt(grid) * D / TAU, 1.0).astype(np.float32)
    cum = np.r_[0, np.cumsum(np.bincount(ix, iw, nx))]        # ink length left of column i

    cand = {}
    for ch in set(text) - {' '}:
        out = []
        for v in glyphs[ch]:
            for sc in SCALES:
                P, W = _pts([np.asarray(s) * sc for s in v])
                lo = min(np.min(np.asarray(s)[:, 0]) for s in v) * sc
                w = int(round((max(np.max(np.asarray(s)[:, 0]) for s in v) * sc - lo) / D))
                n = nx - w - 1
                if n < 1:
                    continue
                gx = np.clip(((P[:, 0] - lo) / D).astype(int), 0, w)
                cols = np.arange(n)[:, None] + gx
                best = np.full(n, np.inf); bdy = np.zeros(n)
                for dy in DY:
                    m = (miss[cols, np.clip(((P[:, 1] + dy - YLO) / D).astype(int), 0, ny - 1)] * W).sum(1)
                    m = m + 0.02 * W.sum() * abs(dy)
                    better = m < best
                    best[better] = m[better]; bdy[better] = dy
                inside = cum[np.arange(n) + w + 1] - cum[np.arange(n)]
                over = np.maximum(inside - W.sum(), 0)        # ink in the glyph's columns that it cannot explain
                out.append((best + over, bdy, w, v, sc, best / W.sum()))
        cand[ch] = out

    toks, sp = [], False
    for c in text:
        if c == ' ':
            sp = True
        else:
            toks.append((c, sp)); sp = False
    INF = 1e9
    back = []
    R = None                                                  # R[r] = best cost with the last right edge at column r
    for ti, (c, sp) in enumerate(toks):
        if R is None:
            entry = cum[:nx].copy(); src = np.full(nx, -1)
        else:
            lo, hi = [int(round(g / D)) for g in (GAP_SPACE if sp else GAP_IN)]
            entry = np.full(nx, INF); src = np.zeros(nx, int)
            for g in range(lo, hi + 1):                       # left edge x = r + g
                x = np.arange(max(0, g), min(nx, nx + g)); r = x - g
                val = R[r] + (np.maximum(cum[x] - cum[np.minimum(r + 1, nx)], 0) if g > 0 else 0)
                b = val < entry[x]
                entry[x[b]] = val[b]; src[x[b]] = r[b]
        newR = np.full(nx, INF); who = np.full((nx, 2), -1)
        for k, (cost, *_r) in enumerate(cand[c]):
            w = cand[c][k][2]
            tot = entry[:len(cost)] + cost
            x = np.arange(len(cost)); r = x + w
            b = tot < newR[r]
            newR[r[b]] = tot[b]; who[r[b], 0] = k; who[r[b], 1] = x[b]
        back.append((who, src)); R = newR
    r = int(np.argmin(R + cum[-1] - cum[np.minimum(np.arange(nx) + 1, nx)]))
    res = []
    for (c, sp), (who, src) in zip(reversed(toks), reversed(back)):
        k, x = who[r]
        _, bdy, w, v, sc, m = cand[c][k]
        ys = np.concatenate([np.asarray(s)[:, 1] for s in v]) * sc + bdy[x]
        res.append((c, sp, x0 + x * D, x0 + (x + w) * D, float((ys.min() + ys.max()) / 2), float(ys.min()), float(m[x]), sc))
        r = src[x]
    return res[::-1]


def by_bottom(ch: str) -> bool:
    """Characters whose height is measured at the bottom; the rest (descenders, symbols) at the middle."""
    return ch.isalnum() and ch.isascii() and ch not in 'gjpqy'


def joined(ink: np.ndarray, a, b) -> bool:
    """Is the ink of neighbours a, b (rows of align) one connected piece, looking only at their own columns?"""
    P = ink[(ink[:, 0] >= a[2] - 0.1) & (ink[:, 0] <= b[3] + 0.1)]
    if len(P) < 4:
        return False
    e = cKDTree(P).query_pairs(0.3, output_type='ndarray')
    lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(P),) * 2), directed=False)[1]
    cut = 0.5 * (a[3] + b[2])
    L, Rr = lab[P[:, 0] < cut], lab[P[:, 0] >= cut]
    return bool(len(L) and len(Rr) and np.bincount(L).argmax() == np.bincount(Rr).argmax())


def leftover(q: np.ndarray, run: str) -> bool:
    """Bit of ruling or a speck: flat or point-like ink right at the line, in a run without low punctuation."""
    return not set(run) & set('.,;:?!_') and np.ptp(q[:, 1]) < 0.5 and abs(np.median(q[:, 1])) < 1.0 and np.ptp(q[:, 0]) < 6


def cut_runs(strokes, ink, res):
    """-> [(index of first letter, letters, strokes, worst letter miss)] for every maximal joined stretch whose letters all fit and whose ink
    is cleanly its own: no stroke may straddle the edge to a neighbour."""
    groups, cur = [], [0]
    for i in range(1, len(res)):
        if not res[i][1] and joined(ink, res[i - 1], res[i]):
            cur.append(i)
        else:
            groups.append(cur); cur = [i]
    groups.append(cur)
    edges = [(res[g[0]][2], res[g[-1]][3]) for g in groups]
    own = [[] for _ in groups]
    bad = [False] * len(groups)
    for s in strokes:                                         # give each stroke to the group its points overlap most
        inside = [float(((s[:, 0] >= a - 0.15) & (s[:, 0] <= b + 0.15)).mean()) for a, b in edges]
        k = int(np.argmax(inside))
        own[k].append(s)
        L = np.linalg.norm(np.diff(s, axis=0), axis=1).sum() if len(s) > 1 else 0.0
        if (1 - inside[k]) * L > 0.8:                         # over 0.8 mm of it lies outside: unclear cut
            bad[k] = True
    out = []
    for g, (a, b), st, no in zip(groups, edges, own, bad):
        fit = max(res[i][6] for i in g)
        if not no and st and fit < FIT_OK:
            out.append((g[0], ''.join(res[i][0] for i in g), st, fit))
    return out


def line_jobs(bank):
    G = {c: [v['strokes'] for v in V] for c, V in bank['glyphs'].items()}
    jobs = []
    for rec in bank['lines']:
        st = [np.asarray(s, float) for s in rec['strokes']]
        if rec['kind'] == 'paragraph':
            bl = np.array(rec['baselines'])
            rows = [int(np.argmin(np.abs(-np.median(s[:, 1]) + 1.5 - bl))) for s in st]
            for i, t in enumerate(PARA_LINES):
                jobs.append((t, [s + [0, bl[i]] for s, r in zip(st, rows) if r == i], G))
        else:
            jobs.append((rec['target'], st, G))
    return jobs


def main():
    bank = json.load(open(os.path.join(HERE, 'bank.json')))
    bank['lines'] += json.load(open(os.path.join(HERE, 'lined.json')))
    jobs = line_jobs(bank)
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(align, jobs))
    gaps, spaces, heights, scales, runs = defaultdict(list), [], defaultdict(list), [], defaultdict(list)
    n = ok = 0
    for li, ((text, st, _), res) in enumerate(zip(jobs, rows)):
        ink = _pts(st, 0.1)[0]
        good = [r for r in res if r[6] < FIT_OK]
        n += len(res); ok += len(good)
        sc = float(np.median([r[7] for r in good])); scales.append(sc)
        base = [(0.5 * (r[2] + r[3]), r[5]) for r in good if r[0] in ON_LINE]
        if len(base) < 5:                                     # digit lines: the digits themselves define the line
            base += [(0.5 * (r[2] + r[3]), r[5]) for r in good if r[0].isdigit()]
        if len(base) >= 4:                                    # Theil-Sen line under the letters that sit on it
            B = np.array(base)
            i, j = np.triu_indices(len(B), 1)
            far = np.abs(B[j, 0] - B[i, 0]) > 5
            sl = np.median((B[j, 1] - B[i, 1])[far] / (B[j, 0] - B[i, 0])[far]) if far.any() else 0.0
            off = np.median(B[:, 1] - sl * B[:, 0])
            for r in good:
                heights[r[0]].append((r[5 if by_bottom(r[0]) else 4] - (sl * 0.5 * (r[2] + r[3]) + off)) / sc)
            for at, run, strokes, fit in cut_runs(st, ink, res):
                s_ = [np.stack([q[:, 0], q[:, 1] - sl * q[:, 0] - off], 1) / sc for q in strokes]
                s_ = [q for q in s_ if not leftover(q, run)]
                if not s_:
                    continue
                left = min(q[:, 0].min() for q in s_)
                runs[run].append(dict(id=f'{li}:{at}', fit=round(fit, 3), strokes=[(q - [left, 0]).round(3).tolist() for q in s_]))
        for a, b in zip(res, res[1:]):
            if a[6] < FIT_OK and b[6] < FIT_OK:
                g = (b[2] - a[3]) / sc
                if not b[1]:
                    gaps[a[0] + b[0]].append((g, joined(ink, a, b)))
                elif '  ' not in text and not text.startswith('because'):     # those prompts asked for wide spacing
                    spaces.append(g)
    json.dump({k: sorted(v, key=lambda r: r['fit']) for k, v in sorted(runs.items())}, open(os.path.join(HERE, 'runs.json'), 'w'), ensure_ascii=False)
    allg = np.array([g for v in gaps.values() for g, _ in v])
    low = [j for k, v in gaps.items() if k.isalpha() and k.islower() for _, j in v]
    out = dict(gap={k: [[round(g, 2), int(j)] for g, j in v] for k, v in sorted(gaps.items())}, space=[round(x, 2) for x in spaces],
               height={k: [round(x, 2) for x in v] for k, v in sorted(heights.items())})
    json.dump(out, open(os.path.join(HERE, 'spacing.json'), 'w'), indent=0, ensure_ascii=False)
    print(f'{ok}/{n} glyphs accepted, {len(gaps)} pairs from {len(allg)} gaps: median {np.median(allg):.2f}, '
          f'IQR {np.percentile(allg, 25):.2f}..{np.percentile(allg, 75):.2f}; space median {np.median(spaces):.2f} (n={len(spaces)}); '
          f'line scale median {np.median(scales):.2f}; '
          f'lowercase pairs joined {np.mean(low):.0%} (n={len(low)})')
    multi = {k: len(v) for k, v in runs.items() if len(k) > 1}
    print(f'runs: {sum(map(len, runs.values()))} pieces, {len(multi)} different joined ones: '
          + ' '.join(f'{k}:{n}' for k, n in sorted(multi.items(), key=lambda t: -t[1])[:40]))
    return jobs, rows


if __name__ == '__main__':
    main()
