"""Data audit: does the ORIENTATION of an image carry label information?

Three separate classifiers, each cross-validated:
  angle_only      : uses only the elongation AXIS ANGLE (cos 2theta, sin 2theta)        -> pure orientation
  elongation_only : uses only how elongated the image is (rotation-INVARIANT)            -> legitimate physical cue
  both            : elongation-weighted angle plus elongation
Also reports whether axis angles are uniformly distributed (Rayleigh test on doubled angles).
"""
from __future__ import annotations
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

NAMES = ("no_sub", "cdm", "vortex")


def orientation_parts(X: torch.Tensor):
    """(e, theta): elongation and axis angle from intensity second moments about the image centre."""
    N, _, H, W = X.shape
    c = (H - 1) / 2.0
    yy, xx = torch.meshgrid(torch.arange(H, dtype=torch.float32) - c, torch.arange(W, dtype=torch.float32) - c, indexing="ij")
    r = torch.sqrt(xx ** 2 + yy ** 2)
    ring = (r >= 0.88 * H / 2) & (r <= 0.98 * H / 2)
    bg = X[:, 0][:, ring].median(dim=1).values.view(N, 1, 1)
    I = (X[:, 0] - bg).clamp_min(0) * (r <= H / 2)
    tot = I.sum((1, 2)).clamp_min(1e-9)
    mxx, myy, mxy = [(I * q).sum((1, 2)) / tot for q in (xx ** 2, yy ** 2, xx * yy)]
    e = torch.sqrt((mxx - myy) ** 2 + 4 * mxy ** 2) / (mxx + myy).clamp_min(1e-9)
    th = 0.5 * torch.atan2(2 * mxy, mxx - myy)
    return e.numpy(), th.numpy()


def orientation_features(X: torch.Tensor) -> np.ndarray:
    e, th = orientation_parts(X)
    return np.stack([e * np.cos(2 * th), e * np.sin(2 * th), e], 1)


def _cv(f, y, seed):
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    s = cross_val_score(LogisticRegression(max_iter=2000), f, y, cv=cv)
    return float(s.mean()), float(s.std())


def audit(X: torch.Tensor, y: torch.Tensor, seed: int = 0) -> dict:
    e, th = orientation_parts(X)
    yy = y.numpy()
    ang = np.stack([np.cos(2 * th), np.sin(2 * th)], 1)
    both = np.stack([e * np.cos(2 * th), e * np.sin(2 * th), e], 1)
    out = {"chance": 1 / 3}
    for name, f in (("angle_only", ang), ("elongation_only", e[:, None]), ("both", both)):
        m, s = _cv(f, yy, seed)
        out[f"{name}_cv_acc"], out[f"{name}_std"] = m, s
    out["orientation_only_cv_acc"] = out["both_cv_acc"]          # backwards compatible key
    z = np.exp(2j * th).mean()
    R, n = float(abs(z)), len(th)
    out["axis_uniformity"] = {"mean_resultant_length": R, "rayleigh_p": float(min(1.0, np.exp(-n * R ** 2))),
                              "preferred_axis_deg": float((0.5 * np.degrees(np.angle(z))) % 180)}
    per_class = {}
    for c, nme in enumerate(NAMES):
        m = yy == c
        zc = np.exp(2j * th[m]).mean()
        per_class[nme] = {"mean_elongation": float(e[m].mean()), "preferred_axis_deg": float((0.5 * np.degrees(np.angle(zc))) % 180),
                          "axis_concentration": float(abs(zc))}
    out["per_class"] = per_class
    return out
