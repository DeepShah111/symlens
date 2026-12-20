"""LensModel = preprocessing (disc mask, resize, channel construction, standardisation) + backbone.

Everything symmetric about the image centre happens inside the module, so D4 averaging and rotation
tests can be applied directly to raw (B, 1, H, W) images.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from .symmetry import disc_mask
from .physics import physics_channels


class LensModel(nn.Module):
    def __init__(self, backbone: nn.Module, size: int, channels: str = "gray3", mask: bool = True):
        super().__init__()
        assert channels in ("gray1", "gray3", "physics")
        self.backbone, self.size, self.channels, self.mask = backbone, size, channels, mask
        c = 1 if channels == "gray1" else 3
        self.register_buffer("bg", torch.zeros(()))      # background level used to fill outside the disc
        self.register_buffer("mean", torch.zeros(1, c, 1, 1))
        self.register_buffer("std", torch.ones(1, c, 1, 1))

    def prep(self, x: torch.Tensor) -> torch.Tensor:
        if self.mask:
            m = disc_mask(x.shape[-1], x.device, x.dtype)
            x = x * m + self.bg.to(x.dtype) * (1 - m)
        if x.shape[-1] != self.size:
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False,
                              antialias=x.shape[-1] > self.size)
        if self.channels == "physics":
            x = physics_channels(x)
        elif self.channels == "gray3":
            x = x.expand(-1, 3, -1, -1)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone((self.prep(x) - self.mean) / self.std)

    @torch.no_grad()
    def estimate_background(self, X: torch.Tensor) -> float:
        """Median pixel value in a thin ring just inside the disc edge (where there is no lens light)."""
        H = X.shape[-1]
        c = (H - 1) / 2.0
        yy, xx = torch.meshgrid(torch.arange(H), torch.arange(H), indexing="ij")
        r = torch.sqrt((yy - c) ** 2 + (xx - c) ** 2)
        ring = (r >= 0.88 * H / 2) & (r <= 0.98 * H / 2)
        return float(X[:, 0][:, ring].median())

    @torch.no_grad()
    def fit_stats(self, X: torch.Tensor, bs: int = 128) -> None:
        dev = self.mean.device
        self.bg.fill_(self.estimate_background(X) if self.mask else 0.0)
        s, s2, n = 0, 0, 0
        for i in range(0, len(X), bs):
            p = self.prep(X[i:i + bs].to(dev)).float()
            s = s + p.sum((0, 2, 3)); s2 = s2 + (p ** 2).sum((0, 2, 3)); n += p.shape[0] * p.shape[2] * p.shape[3]
        mean = s / n
        std = (s2 / n - mean ** 2).clamp_min(1e-12).sqrt()
        self.mean.copy_(mean.view(1, -1, 1, 1)); self.std.copy_(std.view(1, -1, 1, 1))


def build_model(backbone: str, channels: str, size: int, pretrained: bool = True, drop: float = 0.1,
                widths=(8, 16, 16), num_classes: int = 3) -> LensModel:
    if backbone.startswith("equivariant"):
        from .models import EquivariantNet
        size = size if size % 2 == 1 else size + 1          # odd grid => exact equivariance
        d4 = backbone == "equivariant_d4"
        net = EquivariantNet(num_classes, n_rot=4 if d4 else 8, reflections=d4, widths=tuple(widths), drop=0.0)
        return LensModel(net, size, "gray1")
    in_c = 1 if channels == "gray1" else 3
    net = timm.create_model(backbone, pretrained=pretrained, in_chans=in_c, num_classes=num_classes, drop_rate=drop)
    return LensModel(net, size, channels)
