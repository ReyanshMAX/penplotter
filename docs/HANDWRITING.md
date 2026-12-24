# HANDWRITING: two backends

## A. Neural (hwsynth.py, layout.py) - exists
- Graves 2013 model from sjvasquez/handwriting-synthesis: 3x LSTM-400, 10-component Gaussian attention window, 20-mixture bivariate GMM head, pen-up Bernoulli. TF1 checkpoint exported to `weights/hw.npz`; priming styles `styles/*.npy` (0-12; 12 is the most legible).
```python
HandwritingModel(weights_path=None, rng=None)
.sample(text, **kw) -> offsets (T,3)
.sample_aligned(text, bias, style, max_steps_per_char, styles_dir) -> (offsets (T,3), char_idx (T,))
.nll(text, offsets, style) -> float        # clean ~ -4.7, garbled ~ -4.5
```
- Reliable to ~26 chars per sample. Alphabet lacks Q X Z and `+ = / * % < > [ ] _ & @ $`. Digits unreliable. This is why backend B exists.

## B. Glyph bank from owner's handwriting (glyphbank.py, extract/) - default backend, in progress
Data flow:
1. `template/make_template.py` -> `handwriting_template.pdf` + `layout.json`. 4 US-Letter pages. Registration squares: 5 mm black at page-mm centres (10.5,10.5) (205.4,10.5) (10.5,268.9) (205.4,268.9). Pages 1-2: 18 rows x 3 boxes (15x11 mm) for a-z, A-Z, 0-9, 26 symbols. Page 3: full-width line boxes (pangram, caps, common words, digits). Page 4: item boxes (dates, equations, units, "because" x5, a ruled paragraph). `layout.json` `boxes[]`: `page, x, y, w, h, kind ('single'|'line'|'item'|'paragraph'), target, rep, baseline_y | baselines`.
2. `extract/photos/p1..p4.jpg` = owner's photos (page order 1..4).
3. `extract/rectify.py`: EXIF-transpose, find 4 black squares, homography -> `photos/rect{n}.png` at 10 px/mm (2159x2794). Gitignored; regenerate.
4. `extract/extract.py`: local background normalise + threshold (light-grey guides drop out) -> per-box mask -> connected components -> skeletonize (scikit-image) -> branch graph (skan) -> prune spurs < 1.1 mm -> join branches by straightest continuation (turn sharper than ~70 deg splits) -> Savitzky-Golay smooth, resample 0.15 mm -> mm coordinates, x from box left, y above printed baseline. Output `extract/bank.json`: `{glyphs: {char: [variant]}, lines: [record]}`; record = `{page, target, rep, kind, box, baselines, strokes}`.
5. `glyphbank.GlyphBank(path=DEFAULT_BANK, rng=None)`:
```python
.g: dict[str, list[list[np.ndarray]]]      # variants, left edge at x=0, baseline y=0, y up
.lines: list[dict]
.stats: dict   # x_height 3.51, cap_height 6.20, digit_height 5.38, ascender 5.11, descender -3.12, slant_deg -2.9, ...
.glyph(ch, x_height_mm=None, jitter=0.0) -> list[np.ndarray]
.order_strokes(strokes) -> list[np.ndarray]     # one glyph: start leftmost, then nearest stroke end, reversing if shorter
.text(text, x_height_mm=None, gap_mm=None, space_mm=None, jitter=0.35, missing='?') -> (strokes, width_mm, missing_chars)
```
Characters in bank: 88 (a-z, A-Z, 0-9, and `! " % ' ( ) * + , - . / : ; < = > ? [ ] ^ _ × ÷`, plus `sqrt` and `pi` as named in the template). Variants per char: 3.

## Known gaps (see STATUS.md)
No connected letters, flat gaps, skeleton spurs. Gap/space defaults (`GAP_MM` 1.0, `SPACE_MM` 3.2) are guesses. Stroke order minimises travel per glyph; it is not the owner's real order.

"+": the photos show a normal plus. `extract.py` prunes skeleton branches shorter than `SPUR_MM` = 1.1 mm, and "+" arms are 1.00-1.01 mm in 2 of 3 samples, so one arm is deleted (left arm in rep 0, top arm in rep 1). At 0.7 all three trace whole. `*` loses arms the same way. Not changed yet (Q8).

Other bad traces seen against the photos: `i` rep 0 has no dot, `"` rep 1 is one tick, `_` rep 0 has a stray dot, `F` rep 0 has a stray bar above it. Per-character height above the baseline is as written in the box: `x` floats, so "mx" can read as m^x (Q13).

Open: Q5, Q8, Q11, Q12, Q13.

## Non-goals
Training a new neural model on the owner's data. Pressure/width modelling (pen draws constant line).
