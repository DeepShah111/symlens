"""Batched GPU augmentation in raw [0,1] pixel space.

mode 'none' : nothing
mode 'd4'   : random element of the dihedral group per sample (lossless)
mode 'full' : D4 + uniform random angle (disc-masked bilinear) + flux scaling + Gaussian noise
"""
from __future__ import annotations
import torch
from .symmetry import apply_g, rotate_disc_batch


def random_d4(x: torch.Tensor) -> torch.Tensor:
    B = x.shape[0]
    k = torch.randint(0, 4, (B,), device=x.device)
    f = torch.randint(0, 2, (B,), device=x.device)
    out = x.clone()
    for kk in range(4):
        for ff in (0, 1):
            idx = ((k == kk) & (f == ff)).nonzero().flatten()
            if len(idx):
                out[idx] = apply_g(x[idx], (kk, bool(ff)))
    return out


class Augmenter:
    def __init__(self, mode: str = "none", noise_max: float = 0.02, flux=(0.9, 1.1), fill: float = 0.0):
        assert mode in ("none", "d4", "full")
        self.mode, self.noise_max, self.flux, self.fill = mode, noise_max, flux, fill

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "none":
            return x
        x = random_d4(x)
        if self.mode == "full":
            B = x.shape[0]
            x = rotate_disc_batch(x, torch.rand(B, device=x.device) * 360.0, fill=self.fill)
            flux = torch.empty(B, 1, 1, 1, device=x.device).uniform_(*self.flux)
            sigma = torch.rand(B, 1, 1, 1, device=x.device) * self.noise_max
            x = x * flux + torch.randn_like(x) * sigma
        return x
