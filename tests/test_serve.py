import numpy as np, torch
from symlens.synthetic import make_dataset
from symlens.experiment import presets, run_benchmark
from symlens.serve import load_ensemble, analyze


def test_serve_roundtrip_on_trained_debug_model(tmp_path):
    x, y = make_dataset(20, 65, seed=3)
    x = ((x * 0.2 + 0.1).clamp(0, 1))
    out = str(tmp_path / "runs")
    cfg = presets("debug")[1]                                   # physics channels + full aug
    run_benchmark([cfg], x, y, out, n_folds=3, only_folds=[0], log=lambda *_: None, device=torch.device("cpu"))
    models, qhat, c = load_ensemble(out, cfg.name)
    r = analyze(models, qhat, x[0, 0].numpy())
    assert r["channels"].shape[0] == 3 and r["heat"].shape == (65, 65)
    assert len(r["curve"]["sym"]) == 24 and abs(r["p_sym"].sum() - 1) < 1e-4
    assert all(0 <= i < 3 for i in r["set"])
    r2 = analyze(models, qhat, x[0, 0].numpy(), angles=[0, 90, 180, 270])
    assert len(r2["curve"]["sym"]) == 4 and r2["angles"] == [0, 90, 180, 270]
    # symmetrised probabilities are invariant to right-angle rotations of the input
    r90 = analyze(models, qhat, np.rot90(x[0, 0].numpy(), 1).copy())
    assert np.abs(r["p_sym"] - r90["p_sym"]).max() < 1e-4
