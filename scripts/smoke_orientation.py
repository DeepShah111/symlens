"""Smoke experiment on SYNTHETIC lens-like images (pipeline check only, not a scientific result)."""
import json, time, sys
import numpy as np, torch, torch.nn as nn
from symlens.synthetic import make_dataset
from symlens.train import fit, predict_probs
from symlens.symmetry import FrameAveraged
from symlens.models import EquivariantNet
from symlens.robustness import probs_over_group, rotation_consistency, orientation_response_curve, osi

def tiny_cnn():
    return nn.Sequential(nn.Conv2d(1, 16, 5, padding=2), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 3))

xtr, ytr = make_dataset(120, 65, seed=1)
xte, yte = make_dataset(60, 65, seed=2)
variants = {
    "plain CNN, no augmentation":        (tiny_cnn(), dict(augment_d4=False)),
    "plain CNN + D4 augmentation":       (tiny_cnn(), dict(augment_d4=True)),
    "plain CNN, D4 frame-averaged":      (FrameAveraged(tiny_cnn(), "D4", "logits"), dict(augment_d4=False)),
    "EquivariantNet D4 (escnn, odd 65)": (EquivariantNet(3, n_rot=4, reflections=True, widths=(6, 12, 12)), dict(augment_d4=False)),
}
angles = list(range(0, 360, 15))
rows = {}
for name, (model, kw) in variants.items():
    t0 = time.time()
    fit(model, xtr, ytr, epochs=int(sys.argv[1]) if len(sys.argv) > 1 else 8, **kw)
    probs = predict_probs(model, xte)
    acc = (probs.argmax(-1) == yte).float().mean().item()
    rc = rotation_consistency(probs_over_group(model, xte, "D4"))
    curve = orientation_response_curve(model, xte, yte, angles, fill=-0.5)
    rows[name] = dict(acc=acc, rcs=rc["rcs"], flip_rate=rc["flip_rate"], mean_tv=rc["mean_tv"], osi=osi(curve),
                      acc_at_45=curve["acc"][3], seconds=round(time.time() - t0))
    print(json.dumps({name: rows[name]}))
