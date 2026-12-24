"""Photo -> page-space image (PX per mm) using the four black registration squares."""
import itertools, json, os, sys
import cv2, numpy as np
from PIL import Image, ImageOps

PX = 10.0
W, H = 215.9, 279.4
# registration square centres in page mm (origin top-left): TL, TR, BL, BR
CENTRES = np.array([[10.5, 10.5], [W - 10.5, 10.5], [10.5, H - 10.5], [W - 10.5, H - 10.5]], np.float32)


def load(path):
    im = ImageOps.exif_transpose(Image.open(path))
    if im.info.get('icc_profile'):
        try:
            from PIL import ImageCms
            import io
            src = ImageCms.ImageCmsProfile(io.BytesIO(im.info['icc_profile']))
            im = ImageCms.profileToProfile(im, src, ImageCms.createProfile('sRGB'), outputMode='RGB')
        except Exception:
            im = im.convert('RGB')
    return cv2.cvtColor(np.array(im.convert('RGB')), cv2.COLOR_RGB2BGR)


def find_squares(gray):
    mask = (gray < 90).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    k = np.ones((3, 3), np.uint8)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if not (400 < a < 4000) or not (0.75 < w / h < 1.33) or a / (w * h) < 0.82:
            continue
        comp = (lab == i).astype(np.uint8)
        ring = cv2.dilate(comp, k, iterations=8) - cv2.dilate(comp, k, iterations=3)
        if gray[ring > 0].mean() < 140:      # must sit on bright paper
            continue
        ys, xs = np.nonzero(comp)
        out.append((xs.mean(), ys.mean()))
    return np.array(out, np.float32)


def pick_quad(c):
    best, best_s = None, -1
    for idx in itertools.combinations(range(len(c)), 4):
        p = c[list(idx)]
        # order TL, TR, BL, BR
        s = p.sum(1); d = p[:, 0] - p[:, 1]
        tl, br = p[s.argmin()], p[s.argmax()]
        tr, bl = p[d.argmax()], p[d.argmin()]
        q = np.array([tl, tr, bl, br], np.float32)
        wt, wb = np.linalg.norm(tr - tl), np.linalg.norm(br - bl)
        hl, hr = np.linalg.norm(bl - tl), np.linalg.norm(br - tr)
        ratio = ((wt + wb) / 2) / ((hl + hr) / 2)
        if not (0.65 < ratio < 0.85):          # expected 0.754
            continue
        area = cv2.contourArea(q[[0, 1, 3, 2]])
        if area > best_s:
            best, best_s = q, area
    return best


def rectify(path):
    img = load(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cand = find_squares(gray)
    q = pick_quad(cand) if len(cand) >= 4 else None
    if q is None:
        raise RuntimeError(f'{path}: found {len(cand)} square candidates, no valid quad')
    M = cv2.getPerspectiveTransform(q, CENTRES * PX)
    warped = cv2.warpPerspective(img, M, (int(W * PX), int(H * PX)), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    return warped, q, len(cand)


if __name__ == '__main__':
    for i in range(1, 5):
        w, q, n = rectify(f'photos/p{i}.jpg')
        cv2.imwrite(f'photos/rect{i}.png', w)
        print(i, 'candidates', n, 'quad', q.round(0).tolist(), w.shape)
