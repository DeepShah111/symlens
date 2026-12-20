"""Physics-structured inputs.

A lens image = smooth, (nearly) rotation-symmetric deflector + perturbations from substructure.
The azimuthal mean about the lens centre isolates the smooth part (rotation-INVARIANT);
the residual carries the perturbations (rotation-COVARIANT). Feeding [raw, smooth, residual]
to a pretrained RGB backbone is a physically meaningful alternative to repeating one
grayscale channel three times.
"""
from __future__ import annotations
import torch


def azimuthal_mean(x: torch.Tensor) -> torch.Tensor:
    """Mean over rings of 1-pixel width around the image centre. x: (B, C, H, W) square.

    Exactly invariant under D4 for any square size (the ring index map is D4-symmetric).
    """
    B, C, H, W = x.shape
    assert H == W
    c = (H - 1) / 2.0
    yy, xx = torch.meshgrid(torch.arange(H, device=x.device), torch.arange(W, device=x.device), indexing="ij")
    ring = torch.round(torch.sqrt((yy - c) ** 2 + (xx - c) ** 2)).long().flatten()   # (H*W,)
    nb = int(ring.max().item()) + 1
    flat = x.reshape(B * C, H * W)
    sums = torch.zeros(B * C, nb, device=x.device, dtype=x.dtype).index_add_(1, ring, flat)
    counts = torch.bincount(ring, minlength=nb).to(x.dtype).clamp_min(1)
    return (sums / counts)[:, ring].reshape(B, C, H, W)


def physics_channels(x: torch.Tensor) -> torch.Tensor:
    """(B, 1, H, W) -> (B, 3, H, W): [raw, azimuthal mean, residual]."""
    assert x.shape[1] == 1
    smooth = azimuthal_mean(x)
    return torch.cat([x, smooth, x - smooth], dim=1)


def angular_harmonics(residual: torch.Tensor, n_modes: int = 8, r_min: float = 3.0) -> torch.Tensor:
    """Rotation-invariant features: amplitude of angular Fourier mode m of the residual.

    Samples each ring bilinearly at n_ang points (n_ang a multiple of 4, so a 90-degree rotation
    is an exact cyclic shift of the samples); |FFT| is shift-invariant. Returns (B, n_modes):
    the mean over rings of |A_m(r)|, m = 1..n_modes. Exactly invariant to right-angle rotations,
    approximately invariant to other angles.
    """
    import math
    import torch.nn.functional as F
    B, C, H, W = residual.shape
    assert H == W and C == 1
    r_max = H / 2.0 - 1
    radii = list(range(int(r_min), int(r_max)))
    feats = torch.zeros(B, n_modes, device=residual.device)
    for r in radii:
        n_ang = 4 * max(4, int(math.ceil(2 * math.pi * r / 4)))
        th = torch.arange(n_ang, device=residual.device, dtype=residual.dtype) * (2 * math.pi / n_ang)
        grid = torch.stack([2 * r * torch.cos(th) / W, 2 * r * torch.sin(th) / H], dim=-1)   # (n_ang, 2)
        grid = grid.view(1, 1, n_ang, 2).expand(B, -1, -1, -1)
        ring = F.grid_sample(residual, grid, mode="bilinear", padding_mode="border",
                             align_corners=False)[:, 0, 0]                                    # (B, n_ang)
        spec = torch.fft.rfft(ring, dim=-1).abs() / n_ang
        m_hi = min(n_modes, spec.shape[-1] - 1)
        feats[:, :m_hi] += spec[:, 1:m_hi + 1]
    return feats / max(len(radii), 1)
