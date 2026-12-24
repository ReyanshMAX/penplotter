"""Graves-style handwriting synthesis, numpy inference only.

Weights come from sjvasquez/handwriting-synthesis (TF1 checkpoint exported to
weights/hw.npz). Architecture: 3 stacked LSTMs (400), Gaussian-window attention
over the character sequence (10 components), 20-component bivariate-Gaussian
mixture output + pen-up Bernoulli.

Output unit: model offsets (dx, dy, eos). Scale to mm in strokes.py.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

ALPHABET = [
    '\x00', ' ', '!', '"', '#', "'", '(', ')', ',', '-', '.',
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', ':', ';',
    '?', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K',
    'L', 'M', 'N', 'O', 'P', 'R', 'S', 'T', 'U', 'V', 'W', 'Y',
    'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l',
    'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x',
    'y', 'z',
]
CHAR_TO_IDX = {c: i for i, c in enumerate(ALPHABET)}
N_CHARS = len(ALPHABET)  # 73
H = 400
K_ATT = 10
K_OUT = 20


def encode(text: str) -> np.ndarray:
    """Chars -> ids, terminated with 0. Unknown chars map to 0 (callers should sanitize first)."""
    return np.array([CHAR_TO_IDX.get(c, 0) for c in text] + [0], dtype=np.int64)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)


@dataclass
class _State:
    h1: np.ndarray
    c1: np.ndarray
    h2: np.ndarray
    c2: np.ndarray
    h3: np.ndarray
    c3: np.ndarray
    kappa: np.ndarray
    w: np.ndarray
    phi: np.ndarray


class HandwritingModel:
    def __init__(self, weights_path: str | None = None, rng: np.random.Generator | None = None):
        p = weights_path or os.path.join(HERE, 'weights', 'hw.npz')
        z = np.load(p)
        self.W = {k: z[k].astype(np.float32) for k in z.files}
        self.rng = rng or np.random.default_rng()

    # ---- one timestep -------------------------------------------------
    @staticmethod
    def _lstm(x, h, c, kernel, bias):
        g = np.concatenate([x, h]) @ kernel + bias
        i, j, f, o = np.split(g, 4)
        c_new = _sigmoid(f + 1.0) * c + _sigmoid(i) * np.tanh(j)  # forget_bias = 1.0
        h_new = _sigmoid(o) * np.tanh(c_new)
        return h_new, c_new

    def _step(self, x, s: _State, onehot: np.ndarray) -> _State:
        W = self.W
        h1, c1 = self._lstm(np.concatenate([s.w, x]), s.h1, s.c1, W['l1_k'], W['l1_b'])

        att = _softplus(np.concatenate([s.w, x, h1]) @ W['att_w'] + W['att_b'])
        alpha, beta, kappa = att[:K_ATT], att[K_ATT:2 * K_ATT], att[2 * K_ATT:]
        kappa = s.kappa + kappa / 25.0
        beta = np.clip(beta, 0.01, None)

        u = np.arange(onehot.shape[0], dtype=np.float32)
        phi = (alpha[:, None] * np.exp(-np.square(kappa[:, None] - u[None, :]) / beta[:, None])).sum(0)
        w = phi @ onehot

        h2, c2 = self._lstm(np.concatenate([x, h1, w]), s.h2, s.c2, W['l2_k'], W['l2_b'])
        h3, c3 = self._lstm(np.concatenate([x, h2, w]), s.h3, s.c3, W['l3_k'], W['l3_b'])
        return _State(h1, c1, h2, c2, h3, c3, kappa, w, phi)

    def _zero_state(self) -> _State:
        z = lambda n: np.zeros(n, np.float32)  # noqa: E731
        return _State(z(H), z(H), z(H), z(H), z(H), z(H), z(K_ATT), z(N_CHARS), z(0))

    # ---- output head ---------------------------------------------------
    def _sample_output(self, s: _State, bias: float):
        W = self.W
        p = s.h3 @ W['gmm_w'] + W['gmm_b']
        pis, sig, rho, mus, e = np.split(p, [K_OUT, 3 * K_OUT, 4 * K_OUT, 6 * K_OUT])
        pis = pis * (1 + bias)
        sig = sig - bias
        pis = np.exp(pis - pis.max())
        pis /= pis.sum()
        pis[pis < 0.01] = 0.0
        pis /= pis.sum()
        sig = np.clip(np.exp(sig), 1e-4, None)
        rho = np.clip(np.tanh(rho), -1 + 1e-8, 1 - 1e-8)
        es = float(np.clip(_sigmoid(e[0]), 1e-8, 1 - 1e-8))
        if es < 0.01:
            es = 0.0
        k = self.rng.choice(K_OUT, p=pis)
        s1, s2 = sig[k], sig[K_OUT + k]
        m1, m2 = mus[k], mus[K_OUT + k]
        z1, z2 = self.rng.standard_normal(2)
        r = rho[k]
        x1 = m1 + s1 * z1
        x2 = m2 + s2 * (r * z1 + np.sqrt(1 - r * r) * z2)
        eos = 1.0 if self.rng.random() < es else 0.0
        return np.array([x1, x2, eos], np.float32)

    def nll(self, text: str, offsets: np.ndarray, style: int | None = None) -> float:
        """Mean per-point negative log-likelihood of `offsets` (raw sampler output) under the model (bias 0).
        Lower = more typical for this text. Used to rank candidate samples."""
        sdir = os.path.join(HERE, 'styles')
        prime_x, chars = None, text
        if style is not None:
            prime_x = np.load(os.path.join(sdir, f'style-{style}-strokes.npy')).astype(np.float32)
            raw = np.load(os.path.join(sdir, f'style-{style}-chars.npy'))
            pc = raw.item() if raw.dtype.kind == 'S' else raw.tobytes()
            pc = pc.decode('utf-8').rstrip('\x00') if isinstance(pc, bytes) else str(pc)
            chars = pc + ' ' + text
        onehot = np.eye(N_CHARS, dtype=np.float32)[encode(chars)]
        s = self._zero_state()
        x_in = [np.array([0, 0, 1], np.float32)] if prime_x is None else list(prime_x)
        for pt in x_in:
            s = self._step(pt, s, onehot)
        W = self.W
        total, cnt = 0.0, 0
        for t in range(len(offsets)):
            p = s.h3 @ W['gmm_w'] + W['gmm_b']
            pis, sig, rho, mus, e = np.split(p, [K_OUT, 3 * K_OUT, 4 * K_OUT, 6 * K_OUT])
            pis = np.exp(pis - pis.max()); pis /= pis.sum()
            sig = np.clip(np.exp(sig), 1e-4, None)
            rho = np.clip(np.tanh(rho), -1 + 1e-6, 1 - 1e-6)
            y1, y2, y3 = offsets[t]
            z = ((y1 - mus[:K_OUT]) / sig[:K_OUT]) ** 2 + ((y2 - mus[K_OUT:]) / sig[K_OUT:]) ** 2 \
                - 2 * rho * (y1 - mus[:K_OUT]) * (y2 - mus[K_OUT:]) / (sig[:K_OUT] * sig[K_OUT:])
            dens = np.exp(-z / (2 * (1 - rho ** 2))) / (2 * np.pi * sig[:K_OUT] * sig[K_OUT:] * np.sqrt(1 - rho ** 2))
            lik = max(float((pis * dens).sum()), 1e-8)
            es = float(np.clip(_sigmoid(e[0]), 1e-8, 1 - 1e-8))
            total += -(np.log(lik) + np.log(es if y3 == 1 else 1 - es))
            cnt += 1
            s = self._step(offsets[t], s, onehot)
        return total / max(cnt, 1)

    # ---- public --------------------------------------------------------
    def sample(self, text: str, **kw) -> np.ndarray:
        return self.sample_aligned(text, **kw)[0]

    def sample_aligned(
        self,
        text: str,
        bias: float = 0.75,
        style: int | None = None,
        max_steps_per_char: int = 40,
        styles_dir: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (offsets (T,3): dx, dy, eos ; char_idx (T,) = index into `text` the attention is on).
        Model y is up."""
        sdir = styles_dir or os.path.join(HERE, 'styles')
        prime_x = None
        chars = text
        offset = 0
        if style is not None:
            prime_x = np.load(os.path.join(sdir, f'style-{style}-strokes.npy')).astype(np.float32)
            raw = np.load(os.path.join(sdir, f'style-{style}-chars.npy'))
            prime_chars = raw.item() if raw.dtype.kind == 'S' else raw.tobytes()
            if isinstance(prime_chars, bytes):
                prime_chars = prime_chars.decode('utf-8').rstrip('\x00')
            chars = str(prime_chars) + ' ' + text
            offset = len(chars) - len(text)

        ids = encode(chars)
        n = len(ids)
        onehot = np.eye(N_CHARS, dtype=np.float32)[ids]

        s = self._zero_state()
        x = np.array([0, 0, 1], np.float32)
        if prime_x is not None:
            # teacher-forced pass over the style strokes (inputs are consumed as-is)
            for pt in prime_x:
                s = self._step(pt, s, onehot)
            x = self._sample_output(s, bias)
        else:
            s = self._step(x, s, onehot)
            x = self._sample_output(s, bias)

        out, idxs = [], []
        for _ in range(max_steps_per_char * len(text)):
            out.append(x)
            idxs.append(int(np.argmax(s.phi)) - offset if s.phi.size else 0)
            s = self._step(x, s, onehot)
            nxt = self._sample_output(s, bias)
            char_idx = int(np.argmax(s.phi))
            if (char_idx >= n - 1 and nxt[2] == 1.0) or char_idx >= n:
                break
            x = nxt
        return np.array(out, np.float32), np.clip(np.array(idxs), 0, len(text))
