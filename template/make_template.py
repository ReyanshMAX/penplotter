"""Printable handwriting-sample template (US Letter, 4 pages) + layout manifest.

Print at 100% / "Actual size" (NOT fit-to-page): the manifest assumes the mm coordinates below.
Guides are very light grey so they drop out when thresholding; prompts are mid grey and sit OUTSIDE the boxes.
Four black corner squares per page are registration marks for deskewing the photo.

    python3 -I make_template.py        -> handwriting_template.pdf, layout.json
"""
import json
import os

from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 215.9, 279.4
ML, MR = 14.0, 14.0
TOP, BOTTOM = 20.0, 268.0
BORDER = 0.80      # grey levels (1 = white)
BASE = 0.88
PROMPT = 0.45

LOWER = [chr(c) for c in range(ord('a'), ord('z') + 1)]
UPPER = [chr(c) for c in range(ord('A'), ord('Z') + 1)]
DIGITS = list('0123456789')
SYMS = ['+', '-', '=', '×', '÷', '/', '*', '(', ')', '[', ']', '<', '>', ',', '.', ':', ';', '?', '!', "'", '"',
        '%', '^', '_', 'sqrt', 'pi']
NAMES = {'+': 'plus', '-': 'minus', '=': 'equals', '×': 'times', '÷': 'divide', '/': 'slash', '*': 'star',
         '(': 'paren', ')': 'paren', '[': 'bracket', ']': 'bracket', '<': 'less', '>': 'greater', ',': 'comma',
         '.': 'period', ':': 'colon', ';': 'semi', '?': 'question', '!': 'excl', "'": 'apostr.', '"': 'quote',
         '%': 'percent', '^': 'caret', '_': 'underscore', 'sqrt': 'sqrt sign', 'pi': 'pi'}

manifest: list[dict] = []


class Page:
    def __init__(self, c: canvas.Canvas, n: int, total: int, title: str):
        self.c, self.n = c, n
        c.setFillGray(0)
        for (x, y) in ((8, 8), (W - 13, 8), (8, H - 13), (W - 13, H - 13)):   # registration squares, 5 mm
            c.rect(x * mm, y * mm, 5 * mm, 5 * mm, stroke=0, fill=1)
        c.setFillGray(PROMPT)
        c.setFont('Helvetica', 7)
        c.drawString(ML * mm, (H - 12) * mm, f'p1s-writer handwriting sample  |  page {n}/{total}  |  {title}')
        c.drawString(ML * mm, 11 * mm, 'Same pen and paper as usual. Normal size and speed. Do not try to be neat. '
                                       'Write inside the boxes; grey text is a prompt, do not copy the grey lines.')

    def box(self, x, y, w, h, base_from_bottom=3.5, **meta):
        """x,y = top-left in mm from page top-left."""
        c = self.c
        c.setStrokeGray(BORDER)
        c.setLineWidth(0.4)
        c.rect(x * mm, (H - y - h) * mm, w * mm, h * mm, stroke=1, fill=0)
        c.setStrokeGray(BASE)
        c.setLineWidth(0.3)
        by = y + h - base_from_bottom
        c.line((x + 1) * mm, (H - by) * mm, (x + w - 1) * mm, (H - by) * mm)
        manifest.append(dict(page=self.n, x=x, y=y, w=w, h=h, baseline_y=by, **meta))

    def prompt(self, x, y, text, size=7):
        self.c.setFillGray(PROMPT)
        self.c.setFont('Helvetica', size)
        self.c.drawString(x * mm, (H - y) * mm, text)


def singles(c, chars_per_page_rows=18, start_page=1, total=4):
    items = LOWER + UPPER + DIGITS + SYMS
    per_row = 3
    reps, bw, bh, lab = 3, 15.0, 11.0, 9.0
    group_pitch = lab + reps * bw + 5
    row_pitch = 13.0
    pages = [items[i:i + per_row * chars_per_page_rows] for i in range(0, len(items), per_row * chars_per_page_rows)]
    for pi, chunk in enumerate(pages):
        pg = Page(c, start_page + pi, total, 'single characters, write each one 3 times')
        for k, ch in enumerate(chunk):
            r, g = divmod(k, per_row)
            x0 = ML + g * group_pitch
            y0 = TOP + r * row_pitch
            glyph = {'sqrt': 'sqrt', 'pi': 'pi'}.get(ch, ch)
            c.setFillGray(0.35)
            c.setFont('Helvetica', 11 if len(glyph) == 1 else 7)
            c.drawString(x0 * mm, (H - y0 - 6.5) * mm, glyph)
            if not ch.isalnum():
                c.setFont("Helvetica", 5.5)
                c.setFillGray(PROMPT)
                c.drawString(x0 * mm, (H - y0 - 9.5) * mm, NAMES[ch])
            for rep in range(reps):
                pg.box(x0 + lab + rep * bw, y0, bw, bh, kind='single', target=ch, rep=rep)
        c.showPage()
    return start_page + len(pages)


def lines_page(c, n, total):
    pg = Page(c, n, total, 'how you connect letters and numbers')
    rows = [
        ('The quick brown fox jumps over the lazy dog', 3),
        ('Pack my box with five dozen liquor jugs', 2),
        ('THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG', 2),
        ('the and that with from this', 1),
        ('which there their about would other these through', 1),
        ('0123456789', 3),
    ]
    y = TOP
    for text, reps in rows:
        for rep in range(reps):
            pg.prompt(ML, y + 3, f'{text}   ({rep + 1}/{reps})')
            pg.box(ML, y + 4, W - ML - MR, 10.5, kind='line', target=text, rep=rep)
            y += 15.0
    c.showPage()


def worksheet_page(c, n, total):
    pg = Page(c, n, total, 'numbers, worksheet items, natural writing')
    half = (W - ML - MR - 4) / 2
    items = ['12/15/2026', '3.14159', '1,000', '-5', '2/3 + 1/4 = 11/12', 'x = 15', '3x + 7 = 22', 'y = mx + b',
             '(2, 3) and (6, 11)', '9.8 m/s', '25 cm', '4 kg',
             'Name: Reyansh Rastogi', 'Date: 12/15/2026', 'True', 'False', 'A  B  C  D', '1)   2)   3)']
    y = TOP
    for i in range(0, len(items), 2):
        for j in range(2):
            t = items[i + j]
            x = ML + j * (half + 4)
            pg.prompt(x, y + 3, t)
            pg.box(x, y + 4, half, 10.0, kind='item', target=t, rep=0)
        y += 14.0
    for r in range(2):
        pg.prompt(ML, y + 3, 'because   ×5 per box   (write it five times in a row)')
        pg.box(ML, y + 4, W - ML - MR, 10.0, kind='line', target='because because because because because', rep=r)
        y += 14.0
    y += 2
    para = ('To find the slope of a line, pick two points and divide the change in y by the change in x. '
            'For the points (2, 3) and (6, 11), the change in y is 8 and the change in x is 4, so the slope is 2. '
            'Then use y = mx + b with m = 2 and one point to solve for b. '
            'Check the answer by plugging in the other point.')
    pg.prompt(ML, y + 2, 'Copy this paragraph at your normal speed, on the lines below:', size=7)
    # wrap prompt text manually
    words, line, ly = para.split(), '', y + 6
    for w_ in words:
        if len(line) + len(w_) > 120:
            pg.prompt(ML, ly, line, size=6.5)
            ly += 3.2
            line = ''
        line += w_ + ' '
    pg.prompt(ML, ly, line, size=6.5)
    y = ly + 3
    pitch, nlines = 8.0, 7
    c.setStrokeGray(BASE)
    c.setLineWidth(0.3)
    for k in range(nlines):
        by = y + (k + 1) * pitch
        c.line(ML * mm, (H - by) * mm, (W - MR) * mm, (H - by) * mm)
    manifest.append(dict(page=n, x=ML, y=y, w=W - ML - MR, h=nlines * pitch, kind='paragraph', target=para,
                         baselines=[y + (k + 1) * pitch for k in range(nlines)], rep=0))
    assert y + nlines * pitch < BOTTOM, y + nlines * pitch
    c.showPage()


def main():
    out = os.path.join(HERE, 'handwriting_template.pdf')
    c = canvas.Canvas(out, pagesize=(W * mm, H * mm))
    c.setTitle('p1s-writer handwriting sample')
    nxt = singles(c)
    lines_page(c, nxt, 4)
    worksheet_page(c, nxt + 1, 4)
    assert nxt + 1 == 4, nxt
    c.save()
    json.dump(dict(page_mm=[W, H], registration_squares_mm=dict(size=5, origins_from_bottom_left=[[8, 8], [W - 13, 8], [8, H - 13], [W - 13, H - 13]]),
                   boxes=manifest), open(os.path.join(HERE, 'layout.json'), 'w'), indent=1, ensure_ascii=False)
    print(out, len(manifest), 'boxes')


if __name__ == '__main__':
    main()
