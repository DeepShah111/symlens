import numpy as np
from symlens.uq import conformal_threshold, prediction_sets, coverage_and_size
from symlens.metrics import fpr_at_tpr, per_class_report, expected_calibration_error

def _fake_probs(n, rng, sharp=2.0):
    y = rng.integers(0, 3, n)
    logits = rng.normal(0, 1, (n, 3)); logits[np.arange(n), y] += sharp
    p = np.exp(logits); p /= p.sum(1, keepdims=True)
    return p, y

def test_conformal_coverage_holds_on_average():
    rng = np.random.default_rng(0)
    covs = []
    for _ in range(200):
        pc, yc = _fake_probs(300, rng); pt, yt = _fake_probs(300, rng)
        q = conformal_threshold(pc, yc, alpha=0.1)
        covs.append(coverage_and_size(prediction_sets(pt, q), yt)["coverage"])
    assert np.mean(covs) >= 0.895        # target 0.90, finite-sample guarantee >= 1 - alpha

def test_fpr_at_tpr_exact_definition_with_plateau():
    y = np.r_[np.ones(10), np.zeros(10)]
    s = np.r_[np.linspace(1.0, 0.55, 10), np.linspace(0.5, 0.0, 10)]     # perfectly separable
    assert fpr_at_tpr(y, s, 0.9) == 0.0
    s2 = s.copy(); s2[0] = -1                    # one positive buried: TPR 0.9 needs 9 positives
    assert fpr_at_tpr(y, s2, 0.9) == 0.0

def test_report_and_ece_run():
    rng = np.random.default_rng(1)
    p, y = _fake_probs(225, rng)
    r = per_class_report(p, y)
    assert 0.5 < r["macro_auc"] <= 1 and r["n"] == 225
    assert 0 <= expected_calibration_error(p, y) <= 1
