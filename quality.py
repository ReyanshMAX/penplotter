"""Rasterize strokes (previews, and later: reference image for camera diffing)."""
from __future__ import annotations

import cv2
import numpy as np

def render(strokes: list[np.ndarray], px_per_mm: float = 14.0, pen_mm: float = 0.45, pad_mm: float = 3.0) -> np.ndarray:
    """Black ink on white, y up input. Returns uint8 grayscale."""
    allp = np.vstack(strokes)
    x0, y0 = allp[:, 0].min() - pad_mm, allp[:, 1].min() - pad_mm
    w = int((allp[:, 0].max() - x0 + pad_mm) * px_per_mm) + 1
    h = int((allp[:, 1].max() - y0 + pad_mm) * px_per_mm) + 1
    img = np.full((h, w), 255, np.uint8)
    th = max(1, int(round(pen_mm * px_per_mm)))
    for s in strokes:
        pts = np.stack([(s[:, 0] - x0) * px_per_mm, h - (s[:, 1] - y0) * px_per_mm], axis=1).astype(np.int32)
        if len(pts) == 1:
            cv2.circle(img, tuple(pts[0]), th, 0, -1, cv2.LINE_AA)
        else:
            cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, 0, th, cv2.LINE_AA)
    return img
