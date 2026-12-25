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
4. `extract/extract.py`: local background normalise + threshold (light-grey guides drop out) -> per-box mask -> connected components -> skeletonize (scikit-image) -> branch graph (skan) -> prune spurs < 1.1 mm -> join branches by straightest continuation (turn sharper than ~70 deg splits); a crossing that skeletonizes to two junctions with a bridge under 1.2 mm (g/y loops) is passed straight through -> Savitzky-Golay smooth, resample 0.15 mm -> mm coordinates, x from box left, y above printed baseline. Output `extract/bank.json`: `{glyphs: {char: [variant]}, lines: [record]}`; record = `{page, target, rep, kind, box, baselines, strokes}`.
5. `extract/lined.py`: `photos/lined{1,2}.webp` (notebook pages, cropped to the sheet) -> `lined.json`. Page edges give the perspective, the ruling the baselines. Ink is separated from ruling by brightness of the brightest colour channel (ink ~0.28 of paper, ruling ~0.65). What he actually wrote is typed into `PAGES`, with scribbles listed in `erase`.
   New page: add the photo, its text and any scribbles to `PAGES`, run lined.py and spacing.py, look at the new pieces in `runs.json`, add good ids to `runs_ok.json`.
6. `extract/spacing.py` -> `extract/spacing.json` `{gap: {pair: [[mm, joined]]}, space: [mm], height: {char: [mm]}}`. Aligns the known text of each page 3/4 and notebook line to its ink by sliding the boxed glyphs along it (dynamic programming). Lengths are divided by the line's own scale (~0.7: he writes smaller in lines than in the boxes). Paragraph line breaks are typed in from the photo. Run after extract.py and lined.py. Also writes `runs.json` `{letters: [{id, fit, strokes}]}`: every stretch he wrote as one connected piece. Ids are `line:letter` and change if lines are added before others; GlyphBank raises an error if `runs_ok.json` no longer matches.
7. `glyphbank.GlyphBank(path=DEFAULT_BANK, rng=None, spacing=DEFAULT_SPACING)`:
```python
.g: dict[str, list[list[np.ndarray]]]      # variants, left edge at x=0, baseline y=0, y up
.lines: list[dict]
.stats: dict   # x_height 3.51, cap_height 6.20, digit_height 5.38, ascender 5.11, descender -3.12, slant_deg -2.9, ...
.glyph(ch, x_height_mm=None, jitter=0.0) -> list[np.ndarray]
.order_strokes(strokes) -> list[np.ndarray]     # one glyph: start leftmost, then nearest stroke end, reversing if shorter
.pair_gap(a, b, joined=False) -> float ; .join_rate(a, b) -> float
.text(text, x_height_mm=None, gap_mm=None, space_mm=None, jitter=0.35, missing='?', join=True) -> (strokes, width_mm, missing_chars)
```
Characters in bank: 88 (a-z, A-Z, 0-9, and `! " % ' ( ) * + , - . / : ; < = > ? [ ] ^ _ × ÷`, plus `sqrt` and `pi` as named in the template). Variants per char: 3, except `i F _ "` with 2 (`SKIP` in extract.py: the trace did not match the photo).

## Composition
- Gap for a pair: his median for it, pulled toward (left character effect + right character effect) when seen rarely or never. Joined and unjoined gaps are fitted separately. Unjoined neighbours are at least `CLEAR_MM` 0.45 apart.
- Word spaces: each one is a random pick from the spaces he left in his lines (middle 96%, about 0.45-8.7 mm at boxed size, median 4.3), so some words bunch up. Never below `CLEAR_MM`.
- Joins: lowercase only. A word is cut into his real joined pieces, longest first, each taken as often as he joins those letters. Pairs with no approved piece get a generated curve only if he joins them at least `JOIN_MIN_RATE` 0.5 of the time. Skipped if the left glyph has no stroke end at its right edge or the curve would exceed `JOIN_MAX_MM` 4.
- Single letters: the boxed samples plus approved unjoined letters from his lines.
- Heights: each variant is moved to the character's median height in his lines (seen at least twice; otherwise boxed height).
- `GAP`/`JOIN` constants above are choices, not measurements.

## Phase 3 match (extract/measure.py, 40 notebook lines, median; spread between lines in brackets)
| | his lines | generated |
|---|---|---|
| height of x-height letters, mm | 2.61 (0.23) | 2.53 (0.26) |
| width per character, mm | 3.01 (0.21) | 2.98 (0.21) |
| lean, deg | 7.5 (2.5) | 6.9 (1.5) |
| line running up/down, deg | -0.08 (0.27) | 0.08 (0.31) |
| slow baseline wander, sd mm | 0.16 | 0.15 |
| letter-to-letter height jitter, sd mm | 0.39 | 0.34 |

Not measurable from photos: pen speed and shake. No tremor is added to bank strokes, they already carry his. The `slant_deg` in `GlyphBank.stats` (-2.9) comes from boxed 1, l, I only; his line writing leans right.
His pen (unbranded tip size) draws a line about 0.3 mm wide in the photos; estimate, photo resolution is 0.16 mm/px.

## Known gaps (see STATUS.md)
Stroke order minimises travel per glyph; it is not his real order. Small junction kinks remain. Open: Q11.

## Non-goals
Training a new neural model on the owner's data. Pressure/width modelling (pen draws constant line).
