"""Evaluation metrics with exact definitions."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def fpr_at_tpr(y_bin: np.ndarray, score: np.ndarray, tpr_target: float = 0.9) -> float:
    """Smallest false-positive rate whose true-positive rate is >= target (exact, no interpolation)."""
    fpr, tpr, _ = roc_curve(y_bin, score)
    return float(fpr[np.argmax(tpr >= tpr_target)])


def per_class_report(probs: np.ndarray, y: np.ndarray, names=("no_sub", "cdm", "vortex"), tpr_target=0.9) -> dict:
    out = {"acc": float((probs.argmax(1) == y).mean()), "n": int(len(y)), "n_correct": int((probs.argmax(1) == y).sum())}
    aucs, fprs = [], []
    for c, name in enumerate(names):
        yb = (y == c).astype(int)
        aucs.append(roc_auc_score(yb, probs[:, c]))
        fprs.append(fpr_at_tpr(yb, probs[:, c], tpr_target))
        out[f"auc_{name}"], out[f"fpr{int(tpr_target*100)}_{name}"] = float(aucs[-1]), float(fprs[-1])
    out["macro_auc"], out[f"macro_fpr{int(tpr_target*100)}"] = float(np.mean(aucs)), float(np.mean(fprs))
    return out


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)
