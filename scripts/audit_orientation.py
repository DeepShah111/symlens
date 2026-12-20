import argparse, os, json, torch
from symlens.audit import audit

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); a = ap.parse_args()
d = torch.load(os.path.join(a.data, "arrays.pt"))
r = audit(d["X"], d["y"])
print(json.dumps(r, indent=1))
print()
print(f"Angle-only classifier:       {r['angle_only_cv_acc']:.3f} +- {r['angle_only_std']:.3f}   (chance 0.333)")
print(f"Elongation-only classifier:  {r['elongation_only_cv_acc']:.3f} +- {r['elongation_only_std']:.3f}   (elongation is rotation-invariant)")
u = r["axis_uniformity"]
print(f"Axis angles uniform?  mean resultant length {u['mean_resultant_length']:.3f}, Rayleigh p = {u['rayleigh_p']:.2g}, preferred axis {u['preferred_axis_deg']:.0f} deg")
print()
print("How to read it:")
print(" - angle-only near 0.33  -> the axis angle does NOT reveal the class (no orientation label leak).")
print(" - angle-only well above 0.40 -> orientation leaks the label (a shortcut).")
print(" - elongation-only above 0.40 -> class differences in elongation are a legitimate, rotation-invariant cue.")
print(" - small Rayleigh p -> images share a preferred axis: models trained without rotation augmentation can fail on rotated images")
print("   (a distribution shift), even if orientation says nothing about the class.")
