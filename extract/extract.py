"""Rectified page photos -> single-line pen paths (mm) per box, using layout.json.

    python3 -I extract.py     -> bank.json (glyph variants + line strokes)

Coordinates stored per box: x mm from the box's left edge, y mm ABOVE the printed baseline (y up).
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
from scipy.signal import savgol_filter
from skan import Skeleton, summarize
from skimage.morphology import skeletonize

HERE = os.path.dirname(os.path.abspath(__file__))
PX = 10.0
SPUR_MM = 1.1
SPUR_MM_BY_CHAR = {'+': 0.7, '*': 0.7}   # their real arms are ~1.0 mm; 1.1 deleted them (DECISIONS D13)
BRIDGE_MM = 1.2        # two pen lines crossing at a shallow angle skeletonize to 2 junctions joined by a bridge up to this long
# (char, rep) whose trace does not match the photo; left out of the bank, the other 2 samples are used.
SKIP = {('i', 0): 'dot too faint, lost', ('F', 0): 'stray bar above', ('_', 0): 'stray dot', ('"', 1): 'only one tick'}
MARGIN = {'single': (0.8, 0.8), 'item': (0.2, 0.8), 'line': (0.2, 0.8), 'paragraph': (0.0, 0.0)}   # (top, bottom) mm


def ink_mask(img_bgr: np.ndarray, thresh: float = 0.62) -> np.ndarray:
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    bg = cv2.morphologyEx(g, cv2.MORPH_CLOSE, k)
    bg = cv2.GaussianBlur(bg, (0, 0), 15)
    norm = g / np.maximum(bg, 1.0)
    return (norm < thresh)


def _smooth(p: np.ndarray) -> np.ndarray:
    n = len(p)
    if n < 7:
        return p
    w = min(9, n if n % 2 else n - 1)
    return np.stack([savgol_filter(p[:, 0], w, 2, mode='interp'), savgol_filter(p[:, 1], w, 2, mode='interp')], 1)


def _resample(p: np.ndarray, step: float) -> np.ndarray:
    d = np.linalg.norm(np.diff(p, axis=0), axis=1)
    L = d.sum()
    if L < 1e-6 or len(p) < 2:
        return p[:1]
    n = max(2, int(np.ceil(L / step)) + 1)
    s = np.concatenate([[0], np.cumsum(d)])
    t = np.linspace(0, L, n)
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)


def _trace_component(comp: np.ndarray, spur_mm: float = SPUR_MM) -> list[np.ndarray]:
    """comp: bool crop of ONE connected ink component. Returns pen paths in (x=col, y=row) px."""
    sk = skeletonize(comp)
    if sk.sum() < 3:
        ys, xs = np.nonzero(sk if sk.any() else comp)
        return [np.array([[xs.mean(), ys.mean()]])]
    S = Skeleton(sk)
    df = summarize(S, separator='-')
    paths = []   # (coords (N,2) as x,y), src node, dst node, type
    for i in range(S.n_paths):
        c = S.path_coordinates(i)[:, ::-1].astype(float)          # (row,col) -> (x,y)
        row = df.iloc[i]
        paths.append(dict(c=c, a=int(row['node-id-src']), b=int(row['node-id-dst']), t=int(row['branch-type']),
                          L=float(row['branch-distance'])))
    # prune short spurs hanging off junctions
    keep = [p for p in paths if not (p['t'] == 1 and p['L'] < spur_mm * PX and len(paths) > 1)]
    if not keep:
        keep = paths
    # join at nodes by straightest continuation
    ends: dict[int, list[tuple[int, int, np.ndarray]]] = {}
    for i, p in enumerate(keep):
        for side, node in ((0, p['a']), (1, p['b'])):
            c = p['c']
            k = min(6, len(c) - 1)
            v = (c[k] - c[0]) if side == 0 else (c[-1 - k] - c[-1])
            nv = np.linalg.norm(v)
            ends.setdefault(node, []).append((i, side, v / nv if nv > 0 else v))
    link: dict[tuple[int, int], tuple[int, int]] = {}
    # Crossing seen as junction-bridge-junction (the loop of g, y): send both lines over the bridge when continuing
    # across it is straighter than turning back at each junction.
    via: dict[tuple[int, int], tuple[int, int]] = {}      # branch end -> (bridge index, side it is entered from)
    crossed: set[int] = set()                             # nodes already resolved
    for bi, p in enumerate(keep):
        a, b = p['a'], p['b']
        if a == b or p['L'] > BRIDGE_MM * PX or len(ends[a]) != 3 or len(ends[b]) != 3 or crossed & {a, b}:
            continue
        ea = [e for e in ends[a] if e[0] != bi]
        eb = [e for e in ends[b] if e[0] != bi]
        if len(ea) != 2 or len(eb) != 2:
            continue
        dot = lambda u, v: float(u[2] @ v[2])
        best = min(([(ea[0], eb[0]), (ea[1], eb[1])], [(ea[0], eb[1]), (ea[1], eb[0])]),
                   key=lambda prs: sum(dot(u, v) for u, v in prs))
        if max(dot(u, v) for u, v in best) > -0.35 or sum(dot(u, v) for u, v in best) > dot(*ea) + dot(*eb):
            continue
        for u, v in best:
            link[u[:2]], link[v[:2]] = v[:2], u[:2]
            via[u[:2]], via[v[:2]] = (bi, 0), (bi, 1)
        crossed |= {a, b}
    bridges = {bi for bi, _ in via.values()}
    for node, lst in ends.items():
        if node in crossed:
            continue
        cand = []
        for x in range(len(lst)):
            for y in range(x + 1, len(lst)):
                if lst[x][0] == lst[y][0]:
                    continue
                cand.append((float(lst[x][2] @ lst[y][2]), x, y))
        cand.sort()
        used = set()
        for dot, x, y in cand:
            if dot > -0.35 or x in used or y in used:      # turn sharper than ~70 deg: leave as separate strokes
                continue
            used.update((x, y))
            link[(lst[x][0], lst[x][1])] = (lst[y][0], lst[y][1])
            link[(lst[y][0], lst[y][1])] = (lst[x][0], lst[x][1])
    seen, strokes = set(bridges), []

    def walk(i, side):
        pts = []
        while True:
            seen.add(i)
            c = keep[i]['c']
            seg = c if side == 0 else c[::-1]
            pts.append(seg if not pts else seg[1:])
            nxt = link.get((i, 1 - side))
            if nxt is None or nxt[0] in seen:
                break
            if (i, 1 - side) in via:
                bi, bs = via[(i, 1 - side)]
                pts.append((keep[bi]['c'] if bs == 0 else keep[bi]['c'][::-1])[1:])
            i, side = nxt[0], nxt[1]
        return np.vstack(pts)

    for i in range(len(keep)):                 # chains that start at an unlinked end
        if i in seen:
            continue
        for side in (0, 1):
            if (i, side) not in link:
                strokes.append(walk(i, side))         # enter at the free end
                break
    for i in range(len(keep)):                 # remaining closed loops
        if i not in seen:
            strokes.append(walk(i, 0))
    return strokes


def trace_mask(mask: np.ndarray, spur_mm: float = SPUR_MM) -> list[np.ndarray]:
    """Whole-box mask -> list of pen paths in crop px (x, y). Small blobs become single-point dots."""
    m8 = mask.astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m8, 8)
    out: list[np.ndarray] = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 10:
            continue
        if max(w, h) < 1.2 * PX and a < 1.4 * PX * PX * 0.35:
            out.append(np.array([[cen[i][0], cen[i][1]]]))
            continue
        comp = (lab[y:y + h, x:x + w] == i)
        comp = np.pad(comp, 2)
        for p in _trace_component(comp, spur_mm):
            out.append(p - 2 + np.array([x, y]))
    return out


def process_box(rect_img: np.ndarray, mask_full: np.ndarray, b: dict) -> dict:
    mt, mb = MARGIN[b['kind']]
    x0 = int(round((b['x'] + 0.3) * PX))
    x1 = int(round((b['x'] + b['w'] - 0.3) * PX))
    y0 = int(round((b['y'] - mt) * PX)) if b['kind'] != 'paragraph' else int(round(b['y'] * PX))
    y1 = int(round((b['y'] + b['h'] + mb) * PX))
    if b['kind'] == 'paragraph':
        y1 = int(round((b['y'] + b['h']) * PX))
    crop = mask_full[y0:y1, x0:x1]
    spur = SPUR_MM_BY_CHAR.get(b['target'], SPUR_MM) if b['kind'] == 'single' else SPUR_MM
    paths = trace_mask(crop, spur)
    ref_y = b.get('baseline_y', None)
    out = []
    for p in paths:
        if len(p) > 1:
            p = _resample(_smooth(p.astype(float)), 1.5)        # 0.15 mm
        mm = np.stack([(p[:, 0] + x0) / PX - b['x'],
                       (ref_y - (p[:, 1] + y0) / PX) if ref_y is not None else -((p[:, 1] + y0) / PX)], 1)
        if len(mm) > 1 and np.linalg.norm(np.diff(mm, axis=0), axis=1).sum() < 0.8:
            continue
        out.append(mm)
    return dict(strokes=out)


def main():
    L = json.load(open(os.path.join(HERE, '..', 'template', 'layout.json')))
    pages = {}
    for p in range(1, 5):
        img = cv2.imread(os.path.join(HERE, 'photos', f'rect{p}.png'))
        pages[p] = (img, ink_mask(img))
    bank_g: dict[str, list] = {}
    lines = []
    for i, b in enumerate(L['boxes']):
        img, mask = pages[b['page']]
        r = process_box(img, mask, b)
        if not r['strokes']:
            print('EMPTY box', b['kind'], repr(b['target'])[:30], 'rep', b['rep'], file=sys.stderr)
        rec = dict(page=b['page'], target=b['target'], rep=b['rep'], kind=b['kind'], box=[b['x'], b['y'], b['w'], b['h']],
                   baselines=b.get('baselines') or [b['baseline_y']],
                   strokes=[s.round(3).tolist() for s in r['strokes']])
        if (b['target'], b['rep']) in SKIP and b['kind'] == 'single':
            continue
        if b['kind'] == 'single':
            bank_g.setdefault(b['target'], []).append(rec)
        else:
            lines.append(rec)
    json.dump(dict(glyphs=bank_g, lines=lines), open(os.path.join(HERE, 'bank.json'), 'w'))
    print(f'glyph chars {len(bank_g)}, variants {sum(len(v) for v in bank_g.values())}, line boxes {len(lines)}')


if __name__ == '__main__':
    main()
