import os, json, zipfile
import numpy as np, pandas as pd, torch, pytest
from PIL import Image
from symlens.synthetic import make_image, NAMES
from symlens.data import prepare, load_arrays, make_folds
from symlens.aug import Augmenter, random_d4
from symlens.symmetry import rotate_disc_batch, rotate_disc, apply_g, GROUPS, FrameAveraged
from symlens.lensmodel import build_model
from symlens.experiment import presets, run_benchmark


def _make_zip(tmp_path, n_per_class=24, size=65):
    rng = np.random.default_rng(0)
    src = tmp_path / "src"; rows = []
    for c, name in enumerate(NAMES):
        (src / name).mkdir(parents=True)
        for i in range(n_per_class):
            img = np.clip(make_image(c, size, rng), 0, 1)
            fn = f"{name}_{i}.png"
            Image.fromarray((img * 255).astype(np.uint8), mode="L").save(src / name / fn)
            rows.append({"class": name, "filename": fn})
    pd.DataFrame(rows).to_csv(tmp_path / "metadata.csv", index=False)
    with zipfile.ZipFile(tmp_path / "dataset.zip", "w") as z:
        for name in NAMES:
            for f in (src / name).iterdir():
                z.write(f, f"dataset/{name}/{f.name}")        # note the top-level folder
    return str(tmp_path / "dataset.zip"), str(tmp_path / "metadata.csv")


def test_prepare_handles_top_level_folder_and_folds_do_not_leak(tmp_path):
    zp, cp = _make_zip(tmp_path)
    root, df = prepare(zp, cp, str(tmp_path / "data"))
    X, y = load_arrays(df, root)
    assert X.shape == (72, 1, 65, 65) and torch.bincount(y).tolist() == [24, 24, 24]
    folds = make_folds(y.numpy(), 3)
    all_test = np.concatenate([te for _, _, te in folds])
    assert sorted(all_test.tolist()) == list(range(72))            # test folds partition the data
    for tr, va, te in folds:
        assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
        assert abs(np.bincount(y[te].numpy()) - len(te) / 3).max() <= 1   # stratified


def test_rotate_batch_matches_single_and_aug_modes():
    x = torch.rand(6, 1, 33, 33)
    a = rotate_disc_batch(x, torch.full((6,), 37.0))
    assert (a - rotate_disc(x, 37.0)).abs().max() < 1e-6
    assert Augmenter("none")(x) is x
    d = Augmenter("d4")(x)
    for i in range(6):                                  # every output is some D4 element of its input
        assert any(torch.equal(d[i], apply_g(x[i], g)) for g in GROUPS["D4"])
    assert Augmenter("full")(x).shape == x.shape


def test_lensmodel_d4_exact_through_preprocessing():
    torch.manual_seed(0)
    for ch in ("gray3", "physics"):
        m = build_model("resnet18", ch, 40, pretrained=False)
        m.fit_stats(torch.rand(20, 1, 65, 65))
        f = FrameAveraged(m, "D4", "probs").eval()
        x = torch.rand(3, 1, 65, 65)
        ref = f(x)
        for g in GROUPS["D4"][1:]:
            assert (ref - f(apply_g(x, g))).abs().max() < 1e-4, (ch, g)     # resize+physics channels commute with D4


def test_benchmark_end_to_end_and_resumable(tmp_path):
    zp, cp = _make_zip(tmp_path)
    root, df = prepare(zp, cp, str(tmp_path / "data"))
    X, y = load_arrays(df, root)
    out = str(tmp_path / "runs")
    logs = []
    cfgs = presets("debug")[:2]
    run_benchmark(cfgs, X, y, out, n_folds=3, only_folds=[0, 1], log=logs.append, device=torch.device("cpu"))
    for c in cfgs:
        for f in (0, 1):
            r = json.load(open(f"{out}/{c.name}/f{f}_s0.json"))
            for mode in ("plain", "sym"):
                m = r["results"][mode]
                assert 0 <= m["acc"] <= 1 and len(m["curve_agree"]) == 24 and 0 <= m["conf_coverage"] <= 1
            assert r["results"]["sym"]["rcs"] == 1.0 and r["results"]["sym"]["mean_tv"] < 1e-5   # exact invariance
            assert os.path.exists(f"{out}/{c.name}/f{f}_s0.npz")
    n = len(logs)
    run_benchmark(cfgs, X, y, out, n_folds=3, only_folds=[0, 1], log=logs.append, device=torch.device("cpu"))
    assert all("skip" in l for l in logs[n:])             # resumable



def test_background_fill_estimated_and_used():
    from symlens.synthetic import make_image
    rng = np.random.default_rng(0)
    X = torch.from_numpy(np.stack([make_image(1, 65, rng) * 0.3 + 0.6 for _ in range(20)]))[:, None].float()
    m = build_model("resnet18", "gray3", 32, pretrained=False)
    m.fit_stats(X)
    assert abs(float(m.bg) - 0.6) < 0.05
    p = m.prep(X[:2])
    corner = p[:, 0, 0, 0]                                   # prep() is pre-standardisation
    assert (corner - m.bg).abs().max() < 1e-4            # outside the disc = background level, not black
    assert Augmenter("full", fill=float(m.bg))(X[:4]).shape == X[:4].shape


def test_orientation_audit_separates_angle_from_elongation():
    from symlens.audit import audit
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:65, :65] - 32.0
    def blob(phi, sx=14.0, sy=6.0):
        u = xx * np.cos(phi) + yy * np.sin(phi); v = -xx * np.sin(phi) + yy * np.cos(phi)
        return np.exp(-(u ** 2 / (2 * sx ** 2) + v ** 2 / (2 * sy ** 2))) + rng.normal(0, 0.01, (65, 65))
    ys = torch.tensor([c for c in range(3) for _ in range(40)])
    t = lambda L: torch.from_numpy(np.stack(L).astype(np.float32))[:, None]
    # A) class determines the angle (shortcut): angle_only high
    base = [0.0, np.pi / 3, 2 * np.pi / 3]
    A = audit(t([blob(base[c] + rng.normal(0, 0.1)) for c in range(3) for _ in range(40)]), ys)
    assert A["angle_only_cv_acc"] > 0.9
    # B) random angles, same elongation for all: nothing predicts the class
    B = audit(t([blob(rng.uniform(0, np.pi)) for _ in range(120)]), ys)
    assert B["angle_only_cv_acc"] < 0.5 and B["elongation_only_cv_acc"] < 0.5
    assert B["axis_uniformity"]["rayleigh_p"] > 0.01                              # uniform angles
    # C) class differs in elongation only, angles random: elongation_only high, angle_only low
    sy = [4.0, 8.0, 12.0]
    C = audit(t([blob(rng.uniform(0, np.pi), 14.0, sy[c]) for c in range(3) for _ in range(40)]), ys)
    assert C["elongation_only_cv_acc"] > 0.85 and C["angle_only_cv_acc"] < 0.5
    # D) all classes share one preferred axis: Rayleigh flags non-uniform angles
    D = audit(t([blob(0.8 + rng.normal(0, 0.15)) for _ in range(120)]), ys)
    assert D["axis_uniformity"]["rayleigh_p"] < 1e-6
