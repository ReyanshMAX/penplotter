"""Photos of the owner's notebook pages (college ruled, black pen) -> traced text lines. photos/lined*.webp -> lined.json.

    python3 -I lined.py

The page edge gives the perspective, the ruling (7.14 mm) the scale. Records look like the line boxes in bank.json:
strokes in mm, x from the page's left edge, y above the ruled line the text sits on. spacing.py reads them.
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
from scipy.ndimage import median_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # python3 -I drops the script's directory
from extract import HERE, PX, _resample, _smooth, trace_mask

RULE_MM = 7.14                      # college ruling, 9/32 in
PAGE_MM = (203.2, 266.7)            # 8 x 10.5 in filler paper
INK = 0.60                          # brightest colour channel relative to the paper. Measured: ink ~0.28, ruling ~0.65
INK_ON_RULE = 0.50                  # stricter within RULE_HALF px of a ruled line, whose darkest 1% reaches 0.59
RULE_HALF = 5

# What was actually written (not the prompt), one entry per ruled line. erase: scribbles, (line, x0, x1) in mm.
PAGES = {
    'lined1.webp': dict(erase=[(2, 146.0, 158.5)], text=[
        'In the beginning, nobody believed it was true.',
        'She walked through the quiet village before sunrise.',
        'The author uses imagery to show how lonely he feels.',
        'However, this chaged after the war in Europe.',
        'People often forget how difficult it was to travel.',
        'My favorite part was when they finally got home.',
        'Although it was raining, we decided to go anyway.',
        'He opened the box and found a small yellow key.',
        'This quote shows that freedom always has a cost.',
        'Many workers moved to the city looking for jobs.',
        'The judge asked a question, but nobody answered.',
        'It would have been easier if someone had helped.',
        'Everything about the room felt cold and empty.',
        'Another reason is that the law was never enforced.',
        'We watched the fog drift slowly over the river.',
        'At first glance, both characters seem very similar.',
        'Their friendship survives because they are honest.',
        'A few weeks later, the letter arrived by mail.',
        'In conclusion, small choices can shape a whole life.',
        'The lazy fox and the quick dog just kept walking.']),
    'lined2.webp': dict(erase=[(11, 169.0, 185.0)], text=[
        'the answer is the same because both sides are',
        'equal. First find the slope, then use it to solve for y.',
        'We know that the total force is mass times gravity.',
        'There are three ways to show this, but one is quick.',
        'When the object stops moving, its velocity is zero.',
        'Subtract five from each side and divide by two.',
        'The graph shows how the height changes over time.',
        'If the angle gets bigger, the force gets smaller.',
        'Energy is never lost, it just changes to heat.',
        'You could also check your work by plugging it in.',
        'Which of these would you expect to happen next?',
        'I think the larger gear turns slower than the other.',
        'Just because it looks right does not mean it is.',
        'The voltage drops as the current flows through it.',
        'Explain why the bridge did not break under the load.',
        'A jet flew over the frozen lake at half past six.',
        'Maybe we should have measured the width again.',
        'They joined the pieces with glue, screws, and tape.',
        'Extra weight makes the axle bend and squeak.',
        'My project uses a motor, a belt, and a fixed pen.']),
}


def rectify(img: np.ndarray) -> np.ndarray:
    """Straighten to PAGE_MM at PX px/mm from the four edges of the sheet."""
    _, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    m = cv2.morphologyEx(((sat < 75) & (val > 120)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25)))
    _, lab, st, _ = cv2.connectedComponentsWithStats(m)
    m = lab == 1 + st[1:, 4].argmax()
    h, w = m.shape
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = np.percentile(ys, 1), np.percentile(ys, 99), np.percentile(xs, 1), np.percentile(xs, 99)
    rows = np.arange(int(y0 + 0.1 * (y1 - y0)), int(y1 - 0.1 * (y1 - y0)), 5)
    cols = np.arange(int(x0 + 0.1 * (x1 - x0)), int(x1 - 0.1 * (x1 - x0)), 5)

    def edge(u, v):                                          # robust v = a*u + b
        for _ in range(4):
            c = np.polyfit(u, v, 1); r = np.abs(v - np.polyval(c, u)); k = r <= max(1.5, 1.5 * np.median(r))
            u, v = u[k], v[k]
        return c
    L = edge(rows, np.array([np.argmax(m[r]) for r in rows]))
    R = edge(rows, np.array([w - 1 - np.argmax(m[r][::-1]) for r in rows]))
    T = edge(cols, np.array([np.argmax(m[:, c]) for c in cols]))
    B = edge(cols, np.array([h - 1 - np.argmax(m[::-1, c]) for c in cols]))

    def cross(v, hz):                                        # x = v0*y + v1 ; y = hz0*x + hz1
        y = (hz[0] * v[1] + hz[1]) / (1 - hz[0] * v[0])
        return [v[0] * y + v[1], y]
    W, H = PAGE_MM[0] * PX, PAGE_MM[1] * PX
    M = cv2.getPerspectiveTransform(np.float32([cross(L, T), cross(R, T), cross(R, B), cross(L, B)]),
                                    np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
    return cv2.warpPerspective(img, M, (int(W), int(H)), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def ruling(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ruled lines as (intercepts px at x=0, slopes), top to bottom."""
    b, g, r = [c.astype(np.float32) for c in cv2.split(img)]
    blue = cv2.GaussianBlur(b - r, (0, 0), 2)
    blue -= cv2.GaussianBlur(blue, (0, 0), 25)
    bands = np.linspace(0.18, 0.96, 14) * img.shape[1]
    prof = [blue[:, int(c) - 60:int(c) + 60].mean(1) for c in bands]
    mid = np.convolve(np.mean(prof, 0), np.ones(5) / 5, 'same')
    p = RULE_MM * PX
    offs = np.arange(0, p, 0.5)                              # phase of the comb in the middle of the page
    n = np.arange(int(len(mid) / p) + 1)
    seed = max(offs, key=lambda o: sum(mid[int(o + k * p)] for k in n if o + k * p < len(mid)))
    out = []
    for k in n:
        y = seed + k * p
        ok = []
        for c, q in zip(bands, prof):
            lo, hi = int(max(y - 0.35 * p, 0)), int(min(y + 0.35 * p, len(q)))
            if hi - lo < 10:
                continue
            j = lo + int(np.argmax(q[lo:hi]))
            if q[j] > 4 * np.median(np.abs(q)):
                ok.append((c, j))
        if len(ok) >= 8:
            u = np.array(ok, float)
            sl, off = np.polyfit(u[:, 0], u[:, 1], 1)
            keep = np.abs(u[:, 1] - sl * u[:, 0] - off) < 4
            if keep.sum() >= 7:
                sl, off = np.polyfit(u[keep, 0], u[keep, 1], 1)
                out.append((off, sl))
    return np.array(out)[:, 0], np.array(out)[:, 1]


def ink(img: np.ndarray, off: np.ndarray, sl: np.ndarray) -> np.ndarray:
    v = img.max(2).astype(np.float32)                        # black ink is dark in every channel, coloured ruling is not
    bg = cv2.GaussianBlur(cv2.morphologyEx(v, cv2.MORPH_CLOSE, np.ones((41, 41))), (0, 0), 20)
    q = v / np.maximum(bg, 1)
    thr = np.full(q.shape, INK, np.float32)
    x = np.arange(q.shape[1])
    blue = cv2.GaussianBlur(img[:, :, 0].astype(np.float32) - img[:, :, 2], (0, 0), 1.5)
    xc = np.arange(20, q.shape[1] - 20, 20)
    for o, s in zip(off, sl):                                # paper curls: follow the ruling in 40 px blocks
        d0 = []
        for c in xc:
            y = int(round(o + s * c))
            d0.append(int(np.argmax(blue[max(y - 9, 0):y + 10, c - 20:c + 20].mean(1))) - 9 if 9 < y < len(blue) - 10 else 0)
        y = np.round(o + s * x + np.interp(x, xc, median_filter(d0, 9))).astype(int)
        for d in range(-RULE_HALF, RULE_HALF + 1):
            thr[np.clip(y + d, 0, q.shape[0] - 1), x] = INK_ON_RULE
    return q < thr


def main():
    recs = []
    for name, page in PAGES.items():
        img = rectify(cv2.imread(os.path.join(HERE, 'photos', name)))
        off, sl = ruling(img)
        xm = img.shape[1] / 2
        ymid = off + sl * xm
        step = np.diff(ymid) / PX
        print(f'{name}: {len(off)} ruled lines, spacing {np.median(step):.2f} mm (min {step.min():.2f}, max {step.max():.2f})')
        m = ink(img, off, sl)
        text = page['text']
        base = [(off[i + 1], sl[i + 1]) for i in range(len(text))]     # ruled line 0 is above the first text line
        for i, x0, x1 in page['erase']:
            y = int(base[i][0] + base[i][1] * xm)
            m[y - int(6.5 * PX):y + int(1.0 * PX), int(x0 * PX):int(x1 * PX)] = False
        m[:, :int(29 * PX)] = False                          # punch holes; text starts at the margin line
        m[:int(base[0][0] - 9 * PX)] = False
        m[int(base[-1][0] + 5 * PX):] = False
        strokes = [[] for _ in text]
        B = np.array(base)
        for p in trace_mask(m):
            if len(p) > 1:
                p = _resample(_smooth(p.astype(float)), 1.5)
                if np.linalg.norm(np.diff(p, axis=0), axis=1).sum() < 0.5 * PX:
                    continue
            h = (B[:, 0] + p[:, :1] * B[:, 1] - p[:, 1:]) / PX      # height above every line
            i = int(np.argmin(np.abs(np.median(h, 0) - 1.2)))
            strokes[i].append(np.stack([p[:, 0] / PX, h[:, i]], 1).round(3).tolist())
        for i, t in enumerate(text):
            recs.append(dict(page=name, line=i, target=t, rep=0, kind='lined', strokes=strokes[i]))
    json.dump(recs, open(os.path.join(HERE, 'lined.json'), 'w'))
    print(f'{len(recs)} lines, {sum(len(r["strokes"]) for r in recs)} strokes')


if __name__ == '__main__':
    main()
