import argparse, os, torch
from symlens.report import summarize

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data"); ap.add_argument("--runs", default="runs"); ap.add_argument("--out", default="report")
ap.add_argument("--baseline", default="v1_baseline")
a = ap.parse_args()
y = torch.load(os.path.join(a.data, "arrays.pt"))["y"].numpy()
s = summarize(a.runs, y, a.out, a.baseline)
print("\n".join(s["statements"])); print("\nwritten to", a.out)
