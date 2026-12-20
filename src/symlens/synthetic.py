"""Synthetic lens-like images for TESTS and smoke runs only. Never report results from these.

no_sub : smooth elliptical ring            cdm : ring + a few small point-like clumps
vortex : ring + extended filament wiggles. Ellipse orientation is random and carries no label.
"""
from __future__ import annotations
import numpy as np
import torch

NAMES = ("no_sub", "cdm", "vortex")


def make_image(label: int, size: int = 65, rng=None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    c = (size - 1) / 2
    yy, xx = np.mgrid[:size, :size] - c
    phi = rng.uniform(0, np.pi)                       # random orientation, label-independent
    q = rng.uniform(0.75, 0.95)
    u = xx * np.cos(phi) + yy * np.sin(phi)
    v = -xx * np.sin(phi) + yy * np.cos(phi)
    r = np.sqrt(u ** 2 + (v / q) ** 2)
    R = size * rng.uniform(0.22, 0.30)
    img = np.exp(-((r - R) / (size * 0.04)) ** 2)
    if label == 1:                                    # point-like clumps near the ring
        for _ in range(rng.integers(2, 5)):
            a = rng.uniform(0, 2 * np.pi)
            cx, cy = R * np.cos(a), R * np.sin(a)
            img += rng.uniform(0.4, 0.8) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (size * 0.02) ** 2))
    elif label == 2:                                  # extended filament-like wiggles
        th = np.arctan2(yy, xx)
        k = rng.integers(5, 9)
        img *= 1 + 0.5 * np.sin(k * th + rng.uniform(0, 2 * np.pi)) * np.exp(-((r - R) / (size * 0.12)) ** 2)
    img = img + rng.normal(0, 0.03, img.shape)
    return np.clip(img, 0, None).astype(np.float32)


def make_dataset(n_per_class: int = 100, size: int = 65, seed: int = 0):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for c in range(3):
        for _ in range(n_per_class):
            xs.append(make_image(c, size, rng)); ys.append(c)
    x = torch.from_numpy(np.stack(xs))[:, None]
    y = torch.tensor(ys)
    p = torch.from_numpy(rng.permutation(len(y)))
    x = (x - 0.1) / 0.2
    return x[p], y[p]
