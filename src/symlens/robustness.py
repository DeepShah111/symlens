"""Orientation-robustness metrics (the benchmark side of SymLens).

* orientation_response_curve : accuracy and agreement-with-upright vs rotation angle
* rotation_consistency       : RCS = fraction of images whose predicted class is identical
                               under every group element; plus mean total-variation distance
* osi                        : Orientation Sensitivity Index = 1 - mean agreement with upright
* explanation_equivariance   : do saliency maps rotate with the image?
"""
from __future__ import annotations
import numpy as np
import torch
from .symmetry import GROUPS, apply_g, invert_g, rotate_disc


@torch.no_grad()
def probs_over_group(model, x: torch.Tensor, group: str = "D4", bs: int = 64) -> torch.Tensor:
    """(G, B, C) class probabilities for every group element (chunked over the batch)."""
    model.eval()
    outs = []
    for g in GROUPS[group]:
        outs.append(torch.cat([model(apply_g(x[i:i + bs], g)).float().softmax(-1) for i in range(0, len(x), bs)]))
    return torch.stack(outs, 0)


def rotation_consistency(probs_g: torch.Tensor) -> dict:
    """probs_g: (G, B, C), element 0 must be the identity."""
    preds = probs_g.argmax(-1)                                   # (G, B)
    same = (preds == preds[0:1]).all(0).float().mean().item()
    tv = 0.5 * (probs_g - probs_g[0:1]).abs().sum(-1).mean().item()
    flips = (preds[1:] != preds[0:1]).float().mean().item()
    return {"rcs": same, "mean_tv": tv, "flip_rate": flips}


@torch.no_grad()
def orientation_response_curve(model, x: torch.Tensor, y: torch.Tensor, angles, fill: float = 0.0, bs: int = 64) -> dict:
    """Accuracy and agreement with the upright prediction as a function of rotation angle.

    Rotation uses a disc mask + bilinear interpolation for non-right angles; the upright
    reference is masked identically so interpolation is not mistaken for model error.
    """
    model.eval()
    pred = lambda ang: torch.cat([model(rotate_disc(x[i:i + bs], ang, fill)).float().argmax(-1)
                                  for i in range(0, len(x), bs)])
    ref = pred(0.0)
    acc, agree = [], []
    for a in angles:
        p = pred(float(a))
        acc.append((p == y).float().mean().item())
        agree.append((p == ref).float().mean().item())
    return {"angles": list(angles), "acc": acc, "agree": agree}


def osi(curve: dict) -> float:
    """1 - mean agreement with the upright prediction over the non-zero angles (0 = perfectly stable)."""
    ag = [a for ang, a in zip(curve["angles"], curve["agree"]) if ang % 360 != 0]
    return 1.0 - float(np.mean(ag))


def explanation_equivariance(map_fn, x: torch.Tensor, g=(1, False)) -> float:
    """Mean Pearson correlation between map(x) and g^-1 map(g x). 1.0 = explanation rotates with the image."""
    m0 = map_fn(x).flatten(1)
    mg = invert_g(map_fn(apply_g(x, g)), g).flatten(1)
    m0 = m0 - m0.mean(1, keepdim=True)
    mg = mg - mg.mean(1, keepdim=True)
    corr = (m0 * mg).sum(1) / (m0.norm(dim=1) * mg.norm(dim=1)).clamp_min(1e-12)
    return corr.mean().item()
