"""Stroke post-processing: model offsets -> clean polylines in mm (y up, origin at line baseline start)."""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

Polyline = np.ndarray  # (N, 2) float, mm


def offsets_to_polylines(offsets: np.ndarray) -> list[np.ndarray]:
    """Cumulative-sum offsets and split into pen-down strokes at eos==1. Model y is up."""
    pts = np.cumsum(offsets[:, :2], axis=0)
    eos = offsets[:, 2]
    # eos marks the last point of a stroke
    cuts = np.where(eos == 1)[0] + 1
    out = [p for p in np.split(pts, cuts) if len(p) > 0]
    return out


def denoise(strokes: list[np.ndarray], window: int = 7, order: int = 3) -> list[np.ndarray]:
    res = []
    for s in strokes:
        if len(s) >= window:
            s = np.stack([
                savgol_filter(s[:, 0], window, order, mode='nearest'),
                savgol_filter(s[:, 1], window, order, mode='nearest'),
            ], axis=1)
        res.append(s)
    return res


def align_baseline(strokes: list[np.ndarray]) -> list[np.ndarray]:
    """Remove global slope/offset of the line (least-squares fit through all points)."""
    allp = np.vstack(strokes)
    A = np.stack([np.ones(len(allp)), allp[:, 0]], axis=1)
    (off, slope), *_ = np.linalg.lstsq(A, allp[:, 1], rcond=None)
    th = np.arctan(slope)
    c, s_ = np.cos(th), np.sin(th)
    R = np.array([[c, -s_], [s_, c]])
    return [st @ R - np.array([0.0, off]) for st in strokes]


def normalize_to_mm(strokes: list[np.ndarray], x_height_mm: float) -> list[np.ndarray]:
    """Scale so lowercase x-height ~= x_height_mm.

    Model units: lowercase x-height is ~ 1/3 of ascender-to-baseline. We estimate the x-height
    from the median vertical extent of the strokes' central band instead of trusting a constant.
    """
    allp = np.vstack(strokes)
    y = allp[:, 1]
    # x-height proxy: interquartile range of y covers the body of lowercase text
    xh = np.percentile(y, 75) - np.percentile(y, 25)
    k = x_height_mm / max(xh, 1e-6) * 0.61  # IQR of body text ~ 0.5-0.6 x-height; tuned in preview
    out = [st * k for st in strokes]
    # shift so the baseline (median of lower quartile) sits at y=0 and line starts at x=0
    allp2 = np.vstack(out)
    base = np.percentile(allp2[:, 1], 25)
    x0 = allp2[:, 0].min()
    return [st - np.array([x0, base]) for st in out]


def prepare_line(offsets: np.ndarray, x_height_mm: float = 2.5) -> list[np.ndarray]:
    st = offsets_to_polylines(offsets)
    st = denoise(st)
    st = align_baseline(st)
    return normalize_to_mm(st, x_height_mm)


def prepare_line_aligned(offsets: np.ndarray, char_idx: np.ndarray, x_height_mm: float = 2.5
                         ) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Like prepare_line, but also returns per-point char indices (same split as the strokes)."""
    eos = offsets[:, 2]
    cuts = np.where(eos == 1)[0] + 1
    idx_parts = [p for p in np.split(char_idx, cuts) if len(p) > 0]
    st = prepare_line(offsets, x_height_mm)
    assert len(st) == len(idx_parts) and all(len(a) == len(b) for a, b in zip(st, idx_parts))
    return st, idx_parts
