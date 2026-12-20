import argparse, os, torch
from symlens.experiment import presets, run_benchmark

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data"); ap.add_argument("--out", default="runs")
ap.add_argument("--preset", default="quick", choices=["debug", "quick", "extra", "full"])
ap.add_argument("--folds", type=int, default=5); ap.add_argument("--only-folds", type=int, nargs="*")
ap.add_argument("--seeds", type=int, nargs="*", default=[0])
ap.add_argument("--only", nargs="*", help="run only these config names")
ap.add_argument("--force", action="store_true")
a = ap.parse_args()
d = torch.load(os.path.join(a.data, "arrays.pt"))
cfgs = [c for c in presets(a.preset) if not a.only or c.name in a.only]
print("device:", "cuda" if torch.cuda.is_available() else "cpu", "| configs:", [c.name for c in cfgs])
run_benchmark(cfgs, d["X"], d["y"], a.out, n_folds=a.folds, seeds=a.seeds, only_folds=a.only_folds, force=a.force)
