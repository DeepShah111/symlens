"""Faithful explainability: Grad-CAM for CNNs and attention rollout for ViTs.

Attention rollout computes each layer's real attention from the learned query/key
projections (the v1 hook used the raw input as both, which is wrong).
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


def gradcam(model: nn.Module, target_layer: nn.Module, x: torch.Tensor, class_idx=None) -> torch.Tensor:
    """(B, H, W) Grad-CAM maps in [0, 1] for the predicted (or given) class."""
    model.eval()
    store = {}
    h = target_layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    try:
        x = x.clone().requires_grad_(True)
        logits = model(x)
    finally:
        h.remove()
    if class_idx is None:
        class_idx = logits.argmax(-1)
    elif isinstance(class_idx, int):
        class_idx = torch.full((x.shape[0],), class_idx, device=x.device)
    score = logits.gather(1, class_idx.view(-1, 1)).sum()
    acts = store["a"]
    grads = torch.autograd.grad(score, acts)[0]
    w = grads.mean((2, 3), keepdim=True)
    cam = F.relu((w * acts).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    flat = cam.flatten(1)
    mn, mx = flat.min(1, keepdim=True)[0], flat.max(1, keepdim=True)[0]
    return ((flat - mn) / (mx - mn).clamp_min(1e-12)).view_as(cam).detach()


def input_gradient_saliency(model: nn.Module, x: torch.Tensor, class_idx=None) -> torch.Tensor:
    """(B, H, W) |d logit / d input|, for models without a convolutional feature map to hook."""
    model.eval()
    x = x.clone().requires_grad_(True)
    logits = model(x)
    if class_idx is None:
        class_idx = logits.argmax(-1)
    score = logits.gather(1, class_idx.view(-1, 1)).sum()
    g = torch.autograd.grad(score, x)[0].abs().amax(1)
    flat = g.flatten(1)
    return (flat / flat.amax(1, keepdim=True).clamp_min(1e-12)).view_as(g).detach()


def _head_mean_attention(module: nn.MultiheadAttention, x: torch.Tensor) -> torch.Tensor:
    B, S, D = x.shape
    H = module.num_heads
    d = D // H
    qkv = F.linear(x, module.in_proj_weight, module.in_proj_bias)
    q, k, _ = qkv.chunk(3, dim=-1)
    q = q.reshape(B, S, H, d).transpose(1, 2)
    k = k.reshape(B, S, H, d).transpose(1, 2)
    return torch.softmax(q @ k.transpose(-2, -1) / d ** 0.5, dim=-1).mean(1)      # (B, S, S)


@torch.no_grad()
def attention_rollout(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Attention rollout (Abnar & Zuidema) for a torchvision-style ViT with a class token.

    Returns (B, g, g) CLS-to-patch maps in [0, 1].
    """
    model.eval()
    mhas = [m for m in model.modules() if isinstance(m, nn.MultiheadAttention)]
    atts = []
    hooks = [m.register_forward_hook(lambda mod, inp, out: atts.append(_head_mean_attention(mod, inp[0]))) for m in mhas]
    try:
        model(x)
    finally:
        for h in hooks:
            h.remove()
    B, S, _ = atts[0].shape
    eye = torch.eye(S, device=x.device).unsqueeze(0)
    roll = eye.expand(B, -1, -1)
    for a in atts:
        a = 0.5 * a + 0.5 * eye
        a = a / a.sum(-1, keepdim=True)
        roll = a @ roll
    cls = roll[:, 0, 1:]
    g = int(round(cls.shape[-1] ** 0.5))
    cls = cls.reshape(B, g, g)
    flat = cls.flatten(1)
    mn, mx = flat.min(1, keepdim=True)[0], flat.max(1, keepdim=True)[0]
    return ((flat - mn) / (mx - mn).clamp_min(1e-12)).view(B, g, g)
