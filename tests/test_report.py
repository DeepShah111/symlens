import json, os
import numpy as np
from symlens.report import mcnemar, bootstrap_ci, summarize, _mauc, oof_probs


def _fake_runs(tmp_path, n=90, folds=3):
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], n // 3)
    idx = rng.permutation(n)
    parts = np.array_split(idx, folds)
    for name, sharp in (("v1_baseline", 0.8), ("better", 2.0)):
        d = tmp_path / name; d.mkdir(parents=True)
        for f, te in enumerate(parts):
            res = {}
            for mode in ("plain", "sym"):
                logits = rng.normal(0, 1, (len(te), 3)); logits[np.arange(len(te)), y[te]] += sharp
                p = np.exp(logits); p /= p.sum(1, keepdims=True)
                np.savez(d / f"f{f}_s0.npz", test_idx=te, **{f"probs_{m}": p for m in ("plain", "sym")})
                res[mode] = dict(acc=float((p.argmax(1) == y[te]).mean()), macro_auc=0.8, auc_cdm=0.7, fpr90_cdm=0.3, ece=0.05,
                                 rcs=0.9 if mode == "plain" else 1.0, osi=0.1, conf_coverage=0.9, conf_mean_set_size=1.3,
                                 curve_agree=[1.0] * 24, curve_acc=[0.8] * 24, qhat=0.5)
            json.dump({"config": name, "fold": f, "seed": 0, "seconds": 1, "results": res}, open(d / f"f{f}_s0.json", "w"))
    return y


def test_mcnemar_counts_and_pvalue():
    a = np.array([1, 1, 1, 0, 0, 1, 0, 1], bool); b = np.array([1, 0, 1, 1, 1, 1, 0, 1], bool)
    r = mcnemar(a, b)
    assert (r["a_only"], r["b_only"]) == (1, 2) and 0 < r["p"] <= 1
    assert mcnemar(a, a)["p"] == 1.0


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(1)
    y = np.repeat([0, 1, 2], 100)
    l = rng.normal(0, 1, (300, 3)); l[np.arange(300), y] += 1.5
    p = np.exp(l); p /= p.sum(1, keepdims=True)
    lo, hi = bootstrap_ci(y, p, _mauc, n_boot=300)
    assert lo < _mauc(y, p) < hi and hi - lo < 0.1


def test_summarize_writes_everything_and_detects_better_model(tmp_path):
    runs = tmp_path / "runs"
    y = _fake_runs(runs)
    s = summarize(str(runs), y, str(tmp_path / "report"))
    for f in ("RESULTS.md", "summary.json", "oof_table.csv", "fold_table.csv", "orientation_curves.png", "auc_ci.png", "confusion_best.png"):
        assert os.path.exists(tmp_path / "report" / f), f
    assert s["best"]["config"] == "better"
    assert any("Uncorrected paired McNemar" in l and "do not call the" in l for l in s["statements"])
    assert not any("is statistically significant" in l for l in s["statements"])
    p, mask = oof_probs(str(runs), "better", "plain", len(y))
    assert mask.all()


def test_paired_comparisons_and_holm(tmp_path):
    from symlens.report import paired_comparisons, holm, oof_probs
    runs = tmp_path / "runs"
    y = _fake_runs(runs)
    oof = {(c, m): oof_probs(str(runs), c, m, len(y)) for c in ("v1_baseline", "better") for m in ("plain", "sym")}
    tab = paired_comparisons(oof, y, pairs=[("better", "sym", "v1_baseline", "plain", "demo pair"),
                                            ("better", "sym", "missing_cfg", "plain", "skipped")])
    assert len(tab) == 1                                       # pair with missing config is skipped
    r = tab.iloc[0]
    assert r.acc_diff > 0 and r.only_this_right > r.only_ref_right and 0 <= r.p_holm <= 1
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]       # standard Holm step-down values
    s = summarize(str(runs), y, str(tmp_path / "rep"), pairs=[("better", "sym", "v1_baseline", "plain", "demo pair")])
    txt = open(tmp_path / "rep" / "RESULTS.md").read()
    assert "Selected paired comparisons" in txt and "AFTER the first benchmark run" in txt
    assert any("demo pair" in l for l in s["statements"])
