"""Split-conformal prediction sets: with probability >= 1 - alpha the true class is in the set
(marginal coverage, assuming calibration and test data are exchangeable)."""
from __future__ import annotations
import numpy as np


def conformal_threshold(probs_cal: np.ndarray, y_cal: np.ndarray, alpha: float = 0.1) -> float:
    n = len(y_cal)
    scores = 1.0 - probs_cal[np.arange(n), y_cal]                # LAC score
    q = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, q, method="higher"))


def prediction_sets(probs: np.ndarray, qhat: float) -> np.ndarray:
    """Boolean (N, C): class c is in the set if 1 - p_c <= qhat."""
    return (1.0 - probs) <= qhat


def coverage_and_size(sets: np.ndarray, y: np.ndarray) -> dict:
    cov = sets[np.arange(len(y)), y].mean()
    return {"coverage": float(cov), "mean_set_size": float(sets.sum(1).mean()),
            "empty_rate": float((sets.sum(1) == 0).mean())}
