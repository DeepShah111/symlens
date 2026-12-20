"""Extract dataset.zip, validate metadata, cache all images as one tensor file."""
import argparse, os, torch
from symlens.data import prepare, load_arrays

ap = argparse.ArgumentParser()
ap.add_argument("--zip", required=True); ap.add_argument("--csv", required=True)
ap.add_argument("--out", default="data")
a = ap.parse_args()
root, df = prepare(a.zip, a.csv, a.out)
X, y = load_arrays(df, root)
torch.save({"X": X, "y": y, "classes": ["no_sub", "cdm", "vortex"]}, os.path.join(a.out, "arrays.pt"))
print(f"images {tuple(X.shape)}  labels {torch.bincount(y).tolist()}  pixel range [{X.min():.3f}, {X.max():.3f}]  mean {X.mean():.3f}")
