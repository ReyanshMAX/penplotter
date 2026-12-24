"""Path conditioning: resampling, tremor, baseline drift, and a curvature-based speed profile."""
from __future__ import annotations

import numpy as np


def resample(poly: np.ndarray, step: float) -> np.ndarray:
    """Uniform arc-length resample, endpoints preserved. Degenerate strokes become a 1-point dot."""
    if len(poly) < 2:
        return poly.copy()
    d = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    L = d.sum()
    if L < 1e-6:
        return poly[:1].copy()
    n = max(2, int(np.ceil(L / step)) + 1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    t = np.linspace(0, L, n)
    return np.stack([np.interp(t, s, poly[:, 0]), np.interp(t, s, poly[:, 1])], axis=1)


def _arclen(poly: np.ndarray) -> np.ndarray:
    d = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(d)])


def tremor(poly: np.ndarray, amp: float, rng: np.random.Generator) -> np.ndarray:
    """Add smooth band-limited noise (spatial wavelengths 1.5-6 mm), independent in x and y.
    Endpoints keep their position so strokes still start/end where the model put them."""
    if len(poly) < 3 or amp <= 0:
        return poly
    s = _arclen(poly)
    out = poly.copy()
    for axis in (0, 1):
        n = np.zeros(len(poly))
        for _ in range(4):
            lam = rng.uniform(1.5, 6.0)
            n += np.sin(2 * np.pi * s / lam + rng.uniform(0, 2 * np.pi))
        n *= amp / 2.0
        # fade to zero at both ends
        env = np.minimum(1.0, np.minimum(s, s[-1] - s) / 0.8)
        out[:, axis] += n * env
    return out


def baseline_warp(strokes: list[np.ndarray], amp: float, wavelength: float, rng: np.random.Generator,
                  slant_deg: float = 0.0) -> list[np.ndarray]:
    """Low-frequency vertical drift along the line (+ optional shear about baseline y=0)."""
    ph = rng.uniform(0, 2 * np.pi)
    ph2 = rng.uniform(0, 2 * np.pi)
    sh = np.tan(np.radians(slant_deg))
    res = []
    for p in strokes:
        q = p.copy()
        drift = amp * (np.sin(2 * np.pi * p[:, 0] / wavelength + ph) + 0.4 * np.sin(2 * np.pi * p[:, 0] / (wavelength * 0.37) + ph2))
        q[:, 1] += drift
        q[:, 0] += sh * p[:, 1]
        res.append(q)
    return res


def speed_profile(poly: np.ndarray, v_min: float, v_max: float) -> np.ndarray:
    """Per-segment speed (mm/s, len = N-1) following the 2/3 power law: v ~ R^(1/3).
    Slow on tight curves, fast on straights; slower at stroke start/end."""
    n = len(poly)
    if n < 3:
        return np.full(max(n - 1, 0), (v_min + v_max) / 2)
    p = poly
    d1 = np.gradient(p, axis=0)
    d2 = np.gradient(d1, axis=0)
    cross = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    sp = np.linalg.norm(d1, axis=1) + 1e-9
    kappa = cross / sp ** 3                     # 1/mm
    k = min(5, n)
    kappa = np.convolve(np.pad(kappa, (k // 2, k - 1 - k // 2), mode='edge'), np.ones(k) / k, mode='valid')
    R = 1.0 / (kappa + 0.05)                    # mm, capped at 20 mm radius
    v = R ** (1 / 3)
    v = (v - v.min()) / max(v.max() - v.min(), 1e-6)
    v = v_min + (v_max - v_min) * v
    s = _arclen(p)
    ramp = np.clip(np.minimum(s, s[-1] - s) / 1.5, 0.5, 1.0)
    v = v * ramp
    v = np.clip(v, v_min * 0.8, v_max)
    return 0.5 * (v[:-1] + v[1:])
