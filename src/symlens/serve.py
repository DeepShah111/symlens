"""Inference helpers for the demo: load a trained config's fold models and analyse one image."""
from __future__ import annotations
import glob, json, os
import numpy as np
import torch
from .explain import gradcam, input_gradient_saliency
from .lensmodel import build_model
from .symmetry import GROUPS, apply_g, rotate_disc
from .uq import prediction_sets

ANGLES = list(range(0, 360, 15))


def load_ensemble(runs_dir: str, config: str, device=None):
    device = device or torch.device("cpu")
    cfg = json.load(open(os.path.join(runs_dir, config, "config.json")))
    models, qhat = [], []
    for pt in sorted(glob.glob(os.path.join(runs_dir, config, "f*_s*.pt"))):
        m = build_model(cfg["backbone"], cfg["channels"], cfg["size"], pretrained=False, widths=tuple(cfg["widths"]))
        m.load_state_dict(torch.load(pt, map_location="cpu"))
        models.append(m.to(device).eval())
        r = json.load(open(pt[:-3] + ".json"))["results"]["sym"]
        qhat.append(r["qhat"])
    assert models, f"no .pt files in {runs_dir}/{config}"
    return models, float(np.mean(qhat)), cfg


@torch.no_grad()
def _probs(models, x, sym: bool):
    out = []
    for m in models:
        if sym:
            out.append(torch.stack([m(apply_g(x, g)).softmax(-1) for g in GROUPS["D4"]]).mean(0))
        else:
            out.append(m(x).softmax(-1))
    return torch.stack(out).mean(0)[0].cpu().numpy()


def _target_layer(model):
    bb = model.backbone
    if hasattr(bb, "layer4"):
        return bb.layer4
    if hasattr(bb, "stages"):
        return bb.stages[-1]
    return None


def analyze(models, qhat: float, img: np.ndarray, device=None, angles=None) -> dict:
    """img: 2-D float array in [0, 1] (square)."""
    device = device or torch.device("cpu")
    angles = list(angles) if angles is not None else ANGLES
    x = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32))[None, None].to(device)
    p_plain, p_sym = _probs(models, x, False), _probs(models, x, True)
    sets = prediction_sets(p_sym[None], qhat)[0]
    curve = {"plain": [], "sym": []}
    pred = int(p_sym.argmax())
    with torch.no_grad():
        for a in angles:
            xr = rotate_disc(x, float(a), fill=float(models[0].bg))
            curve["plain"].append(float(_probs(models, xr, False)[pred]))
            curve["sym"].append(float(_probs(models, xr, True)[pred]))
    m0 = models[0]
    layer = _target_layer(m0)
    heat = (gradcam(m0, layer, x, class_idx=pred) if layer is not None else input_gradient_saliency(m0, x, class_idx=pred))[0].cpu().numpy()
    with torch.no_grad():
        chans = m0.prep(x)[0].cpu().numpy()
    return {"p_plain": p_plain, "p_sym": p_sym, "pred": pred, "set": np.where(sets)[0].tolist(),
            "curve": curve, "angles": angles, "heat": heat, "channels": chans}
