"""Minimal, safe training loop: AdamW + cosine schedule + label smoothing; never overwrites a run."""
from __future__ import annotations
import math, os, random
import numpy as np
import torch
import torch.nn as nn
from .symmetry import GROUPS, apply_g


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def random_d4_batch(x: torch.Tensor) -> torch.Tensor:
    """Independent random D4 element per sample (lossless augmentation)."""
    els = GROUPS["D4"]
    out = torch.empty_like(x)
    idx = torch.randint(len(els), (x.shape[0],))
    for i, j in enumerate(idx.tolist()):
        out[i] = apply_g(x[i], els[j])
    return out


def fit(model: nn.Module, x: torch.Tensor, y: torch.Tensor, epochs: int = 10, bs: int = 32,
        lr: float = 2e-3, wd: float = 1e-4, augment_d4: bool = False, seed: int = 0,
        smoothing: float = 0.05, save_path: str | None = None) -> list:
    if save_path and os.path.exists(save_path):
        raise FileExistsError(f"{save_path} exists; choose a new run name")
    seed_everything(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * math.ceil(len(y) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    crit = nn.CrossEntropyLoss(label_smoothing=smoothing)
    hist = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(y))
        tot, correct = 0.0, 0
        for i in range(0, len(y), bs):
            idx = perm[i:i + bs]
            xb, yb = x[idx], y[idx]
            if augment_d4:
                xb = random_d4_batch(xb)
            logits = model(xb)
            loss = crit(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(idx); correct += (logits.argmax(-1) == yb).sum().item()
        hist.append({"epoch": ep + 1, "loss": tot / len(y), "train_acc": correct / len(y)})
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        torch.save(model.state_dict(), save_path)
    return hist


@torch.no_grad()
def predict_probs(model: nn.Module, x: torch.Tensor, bs: int = 128) -> torch.Tensor:
    model.eval()
    return torch.cat([model(x[i:i + bs]).softmax(-1) for i in range(0, len(x), bs)])
