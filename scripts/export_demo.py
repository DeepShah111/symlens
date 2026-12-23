"""Package fold-0 weights and held-out samples into demo/ for the live app."""
import json, os, sys
import numpy as np, torch
from PIL import Image
from symlens.data import CLASS_NAMES, load_arrays, prepare

zip_path, csv_path, runs = sys.argv[1:4]
os.makedirs("demo/samples", exist_ok=True)
for name in ["v1_baseline", "resnet18_d4", "convnext_phys_d4"]:
    d = f"{runs}/{name}"
    sd = torch.load(f"{d}/f0_s0.pt", map_location="cpu")
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in sd.items()}, f"demo/{name}.pt")
    r = json.load(open(f"{d}/f0_s0.json"))["results"]
    json.dump({"config": json.load(open(f"{d}/config.json")), "qhat": {m: r[m]["qhat"] for m in ("plain", "sym")}},
              open(f"demo/{name}.json", "w"))
    print(name, round(os.path.getsize(f"demo/{name}.pt") / 1e6), "MB")
root, df = prepare(zip_path, csv_path, "/content/data")
X, y = load_arrays(df, root)
test = np.load(f"{runs}/v1_baseline/f0_s0.npz")["test_idx"]
rng = np.random.default_rng(0)
for c, name in enumerate(CLASS_NAMES):
    for n, i in enumerate(rng.choice(test[y.numpy()[test] == c], 5, replace=False)):
        Image.fromarray((X[i, 0].numpy() * 255).round().astype(np.uint8)).save(f"demo/samples/{name}_{n}.png")
print("demo folder ready")
