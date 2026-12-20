"""Lossless symmetry operations on square images and symmetrisation wrappers.

Strong-lensing images have no preferred sky orientation (rotation) and no preferred
handedness (reflection). The dihedral group D4 (4 rotations x optional flip) acts on a
square pixel grid WITHOUT interpolation, so D4 averaging gives exact invariance.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

GroupElement = tuple  # (k quarter turns, flip: bool)

GROUPS = {
    "C1": [(0, False)],
    "C2": [(0, False), (2, False)],
    "C4": [(k, False) for k in range(4)],
    "D2": [(0, False), (2, False), (0, True), (2, True)],
    "D4": [(k, f) for f in (False, True) for k in range(4)],
}


def apply_g(x: torch.Tensor, g: GroupElement) -> torch.Tensor:
    """Flip (horizontal) then rotate by k quarter turns. x: (..., H, W), square."""
    k, flip = g
    if flip:
        x = torch.flip(x, dims=[-1])
    return torch.rot90(x, k, dims=[-2, -1])


def invert_g(y: torch.Tensor, g: GroupElement) -> torch.Tensor:
    """Inverse of apply_g."""
    k, flip = g
    y = torch.rot90(y, -k, dims=[-2, -1])
    return torch.flip(y, dims=[-1]) if flip else y


def disc_mask(size: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """1 inside the inscribed disc, 0 outside; (size, size)."""
    c = (size - 1) / 2.0
    yy, xx = torch.meshgrid(torch.arange(size, device=device), torch.arange(size, device=device), indexing="ij")
    return (((yy - c) ** 2 + (xx - c) ** 2) <= (size / 2.0) ** 2).to(dtype)


def rotate_disc_batch(x: torch.Tensor, angles_deg: torch.Tensor, fill: float = 0.0, mode: str = "bilinear") -> torch.Tensor:
    """Rotate each image about the centre by its own angle (counter-clockwise, like torch.rot90 for 90 deg).

    Content outside the inscribed disc is replaced by `fill` before and after, so corners (which cannot be
    rotated losslessly) never leak into the comparison. x: (B, C, H, W) square; angles_deg: (B,).
    """
    B, C, H, W = x.shape
    assert H == W, "square images only"
    m = disc_mask(H, x.device, x.dtype)
    x = x * m + fill * (1 - m)
    a = torch.deg2rad(angles_deg.to(x.device, x.dtype))
    theta = torch.zeros(B, 2, 3, device=x.device, dtype=x.dtype)
    theta[:, 0, 0], theta[:, 0, 1] = a.cos(), -a.sin()
    theta[:, 1, 0], theta[:, 1, 1] = a.sin(), a.cos()
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    out = F.grid_sample(x - fill, grid, mode=mode, padding_mode="zeros", align_corners=False) + fill
    return out * m + fill * (1 - m)


def rotate_disc(x: torch.Tensor, angle_deg: float, fill: float = 0.0, mode: str = "bilinear") -> torch.Tensor:
    """Rotate all images by the same angle (see rotate_disc_batch)."""
    return rotate_disc_batch(x, torch.full((x.shape[0],), float(angle_deg)), fill, mode)


class FrameAveraged(nn.Module):
    """Exactly group-invariant wrapper: average a backbone's output over the group.

    f_sym(x) = mean_g f(g . x). Any backbone (pretrained or not) becomes invariant to the
    group by construction, at G times the inference cost. Use `reduce='probs'` to average
    probabilities (returns log-probabilities) or 'logits' to average logits.
    """

    def __init__(self, model: nn.Module, group: str = "D4", reduce: str = "logits"):
        super().__init__()
        assert reduce in ("logits", "probs")
        self.model, self.group, self.reduce = model, group, reduce
        self.elements = GROUPS[group]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        xs = torch.cat([apply_g(x, g) for g in self.elements], dim=0)
        out = self.model(xs).view(len(self.elements), B, -1)
        if self.reduce == "logits":
            return out.mean(0)
        return torch.log(out.softmax(-1).mean(0).clamp_min(1e-12))
