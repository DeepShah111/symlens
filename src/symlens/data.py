"""Real-data loading (dataset.zip + metadata.csv) and leakage-free cross-validation folds."""
from __future__ import annotations
import os, zipfile
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedKFold, train_test_split

CLASS_MAP = {"no_sub": 0, "cdm": 1, "vortex": 2}
CLASS_NAMES = ["no_sub", "cdm", "vortex"]


def prepare(zip_path: str, csv_path: str, out_dir: str = "data") -> tuple[str, pd.DataFrame]:
    """Extract the zip once (marker file), read metadata, and locate the image root."""
    img_dir = os.path.join(out_dir, "images")
    marker = os.path.join(img_dir, ".extracted_ok")
    if not os.path.exists(marker):
        os.makedirs(img_dir, exist_ok=True)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(img_dir)
        open(marker, "w").close()
    df = pd.read_csv(csv_path)
    assert {"class", "filename"} <= set(df.columns), f"metadata needs 'class' and 'filename'; has {list(df.columns)}"
    bad = set(df["class"]) - set(CLASS_MAP)
    assert not bad, f"unknown classes in metadata: {bad}"
    return resolve_root(img_dir, df), df


def resolve_root(img_dir: str, df: pd.DataFrame) -> str:
    """The zip may contain a top-level folder; find the directory where class/filename exists."""
    row = df.iloc[0]
    cands = [img_dir] + [os.path.join(img_dir, d) for d in sorted(os.listdir(img_dir))
                         if os.path.isdir(os.path.join(img_dir, d))]
    for c in cands:
        if os.path.exists(os.path.join(c, row["class"], row["filename"])):
            return c
    raise FileNotFoundError(f"cannot find {row['class']}/{row['filename']} under {img_dir}")


def load_arrays(df: pd.DataFrame, root: str, size: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """All images as one float tensor (N, 1, S, S) in [0, 1] plus integer labels. Fails loudly on bad files."""
    imgs, ys = [], []
    for _, r in df.iterrows():
        im = Image.open(os.path.join(root, r["class"], r["filename"])).convert("L")
        if size is None:
            size = max(im.size)
        if im.size != (size, size):
            im = im.resize((size, size), Image.BILINEAR)
        imgs.append(np.asarray(im, dtype=np.float32) / 255.0)
        ys.append(CLASS_MAP[r["class"]])
    return torch.from_numpy(np.stack(imgs))[:, None], torch.tensor(ys)


def make_folds(y, n_folds: int = 5, seed: int = 42, val_frac: float = 0.15):
    """List of (train_idx, val_idx, test_idx). Test folds partition the data; val is carved from train.
    Same folds for every experiment so comparisons are paired."""
    y = np.asarray(y)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = []
    for tr, te in skf.split(np.zeros(len(y)), y):
        tr2, va = train_test_split(tr, test_size=val_frac, random_state=seed, stratify=y[tr])
        folds.append((np.sort(tr2), np.sort(va), np.sort(te)))
    return folds
