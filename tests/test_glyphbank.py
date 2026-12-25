"""Run: python3 -I tests/test_glyphbank.py   (no pytest needed). Glyph-bank backend of PageWriter, simulation only."""
import json, os, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, ROOT)
import numpy as np
from scipy.spatial import cKDTree
from config import Config
from gcode import replay, strokes_to_gcode
from glyphbank import GlyphBank
from humanize import resample
from layout import PageWriter

L = json.load(open(os.path.join(ROOT, 'template', 'layout.json')))
ITEMS = [b['target'] for b in L['boxes'] if b['kind'] == 'item']
PARA = next(b['target'] for b in L['boxes'] if b['kind'] == 'paragraph')


def raises(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def still(seed=0):
    """No randomness except which variant is picked."""
    c = Config(seed=seed)
    h = c.human
    h.tremor_mm = h.baseline_drift_mm = h.scale_jitter = h.slant_jitter_deg = h.tilt_jitter_deg = h.slant_deg = 0.0
    return c


# 1. backend switch: glyphbank is the default and does not load the net; typos are rejected
w = PageWriter(Config(seed=1))
assert w.bank is not None and w.model is None
bad = Config(); bad.human.backend = 'glyphbnak'
assert raises(lambda: PageWriter(bad))
assert w.field('3x + 7 = 22', 20, 30) > 0 and w.strokes()

# 2. order_strokes keeps the ink, only reorders/reverses, and shortens total pen-up travel over the bank
bank = GlyphBank(rng=np.random.default_rng(0))
key = lambda s: min(s.tobytes(), s[::-1].copy().tobytes())
travel = lambda ss: sum(np.linalg.norm(b[0] - a[-1]) for a, b in zip(ss, ss[1:]))
before = after = 0.0
for variants in bank.g.values():
    for st in variants:
        o = bank.order_strokes(st)
        assert sorted(map(key, o)) == sorted(map(key, st))
        before += travel(st); after += travel(o)
assert after < before, (before, after)

# 3. y-up -> page y-down: caps sit above the baseline (smaller page y), descenders go below it
for text, ok in (('T', lambda y: y.min() < -3.2 and y.max() < 1), ('p', lambda y: y.min() < -0.4 and y.max() > 1.6)):
    w = PageWriter(still()); w.field(text, 20, 100)
    y = np.vstack(w.strokes())[:, 1] - 100
    assert ok(y), (text, y.min(), y.max())

# 4. size follows Human.x_height_mm
for xh in (2.0, 3.0, 4.0):
    b = GlyphBank(rng=np.random.default_rng(0))
    tops = [max(s[:, 1].max() for s in b.glyph(c, xh)) for c in 'acemnorsuvwxz' for _ in range(20)]
    assert abs(np.median(tops) - xh) < 0.12 * xh, (xh, np.median(tops))

# 5. unknown characters and too-wide text raise instead of drawing something else
assert raises(lambda: PageWriter(Config()).field('5 @ 3', 20, 30))
assert raises(lambda: PageWriter(Config()).field('this does not fit', 20, 30, max_width=10))
w = PageWriter(Config(seed=2)); assert w.field('12/15/2026', 20, 30, max_width=60) <= 60

# 6. page-4 paragraph with joins, as used: wraps inside the width, and lines never touch each other
def between(seed):
    w = PageWriter(Config(seed=seed))
    calls, p0 = [], w._place
    def place(*a, **k):
        r = p0(*a, **k); calls.append(r); return r
    w._place = place
    last = w.paragraph(PARA, 15, 40, 180)
    kept = {id(s) for s in w.strokes()}
    lines = [np.vstack([resample(s, 0.1) for s in c]) for c in calls if id(c[0]) in kept]     # drop redrawn tries
    assert last == 40 + (len(lines) - 1) * w.cfg.human.line_pitch_mm and len(lines) > 1
    P = np.vstack(w.strokes())
    assert P[:, 0].min() > 13.5 and P[:, 0].max() < 196.5, (P[:, 0].min(), P[:, 0].max())
    return min(float(cKDTree(a).query(b)[0].min()) for a, b in zip(lines, lines[1:]))

#    glyphs on one line never touch unless joined (joins off here: they are contact on purpose)
def same_line(seed):
    b = fresh(seed)
    sizes, g0 = [], GlyphBank.glyph
    b.glyph = lambda *a, **k: (sizes.append(len(r := g0(b, *a, **k))), r)[1]
    st = b.text(PARA, 3.0, join=False)[0]
    del b.glyph
    assert sum(sizes) == len(st)
    pts = [resample(s, 0.1) for s in st]
    gl = np.repeat(np.repeat(np.arange(len(sizes)), sizes), [len(p) for p in pts])
    P = np.vstack(pts)
    i, j = cKDTree(P).query_pairs(0.6, output_type='ndarray').T
    return np.linalg.norm(P[i] - P[j], axis=1)[gl[i] != gl[j]].min(initial=np.inf)

b0 = GlyphBank()
def fresh(seed):
    b0.rng = np.random.default_rng(seed)
    return b0

same, apart = min(same_line(s) for s in range(6)), min(between(s) for s in range(4))
assert same > 0.15 and apart > 0.15, (same, apart)

# 7. joins: happen for pairs he joins, never outside lowercase, and only merge strokes (no ink lost or moved)
assert b0.join_rate('t', 'h') > 0.7 and b0.join_rate('1', '2') == 0 and b0.join_rate('T', 'h') == 0
n = lambda join, s: len(fresh(s).text('the' * 3, join=join)[0])
assert 'the' in b0.runs and all(len(k) == 1 for k in b0._split('the', False))
assert sum(n(True, s) for s in range(10)) < sum(n(False, s) for s in range(10))
for s in range(5):
    a, wa, _ = fresh(s).text('12/15 = (6, 11)', join=True)
    b, wb, _ = fresh(s).text('12/15 = (6, 11)', join=False)
    assert wa == wb and len(a) == len(b)

#    word spaces vary, stay inside his measured range, and never let two words touch
sp = np.array([fresh(s).space() for s in range(300)])
assert sp.std() > 0.8 and 0.45 <= sp.min() and sp.max() < 9, (sp.std(), sp.min(), sp.max())
assert len({round(fresh(s).text('a a', jitter=0)[1], 2) for s in range(10)}) > 5

# 8. whole glyph-bank page -> G-code -> replay: same strokes, same places
cfg = Config(seed=3)
w = PageWriter(cfg)
for i, t in enumerate(ITEMS):
    w.field(t, 15 + 95 * (i % 2), 15 + 12 * (i // 2), max_width=85)
w.paragraph(PARA, 15, 135, 180)
st = w.strokes()
g, stats = strokes_to_gcode(st, cfg)
rp = replay(g, cfg)
assert len(rp) == len(st) == stats.strokes, (len(rp), len(st))
m = cfg.machine
for a, r in zip(st, rp):
    back = np.stack([r[:, 0] - m.paper_x0, (r[:, 1] - m.paper_y0) * m.y_sign], 1)
    ref = resample(a, cfg.writing.seg_mm)
    assert np.abs(back[0] - ref[0]).max() < 2e-3 and np.abs(back[-1] - ref[-1]).max() < 2e-3

print(f'ok: {len(st)} strokes replayed, in-glyph travel {before:.0f} -> {after:.0f} mm, '
      f'min unjoined glyph gap {same:.2f} mm, between lines {apart:.2f} mm (inf = over 0.6)')
