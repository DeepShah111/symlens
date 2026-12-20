"""Aggregate benchmark runs into tables, figures and resume-safe statements.

Every number is computed from saved results. Nothing is typed by hand.
"""
from __future__ import annotations
import glob, json, os
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, roc_auc_score

from .data import CLASS_NAMES

METRICS = ["acc", "macro_auc", "auc_cdm", "fpr90_cdm", "ece", "rcs", "osi", "conf_coverage", "conf_mean_set_size"]


def load_runs(runs_dir: str) -> pd.DataFrame:
    rows = []
    for p in sorted(glob.glob(os.path.join(runs_dir, "*", "f*_s*.json"))):
        r = json.load(open(p))
        for mode, m in r["results"].items():
            rows.append({"config": r["config"], "fold": r["fold"], "seed": r["seed"], "mode": mode,
                         "seconds": r["seconds"], **{k: m[k] for k in METRICS},
                         "curve_agree": m["curve_agree"], "curve_acc": m["curve_acc"], "qhat": m["qhat"]})
    return pd.DataFrame(rows)


def oof_probs(runs_dir: str, config: str, mode: str, n: int):
    """Out-of-fold probabilities (N, 3), averaged over seeds; mask of images covered."""
    s, c = np.zeros((n, 3)), np.zeros(n)
    for p in glob.glob(os.path.join(runs_dir, config, "f*_s*.npz")):
        z = np.load(p)
        s[z["test_idx"]] += z[f"probs_{mode}"]; c[z["test_idx"]] += 1
    mask = c > 0
    s[mask] /= c[mask, None]
    return s, mask


def bootstrap_ci(y, probs, fn, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 3:
            continue
        vals.append(fn(y[i], probs[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _acc(y, p): return float((p.argmax(1) == y).mean())
def _mauc(y, p): return float(roc_auc_score(y, p, multi_class="ovr", average="macro"))
def _cdm(y, p): return float(roc_auc_score((y == 1).astype(int), p[:, 1]))


def mcnemar(ok_a: np.ndarray, ok_b: np.ndarray) -> dict:
    """a vs b on the same images. b_only = images a gets wrong and b right (and vice versa)."""
    a_only = int((ok_a & ~ok_b).sum()); b_only = int((~ok_a & ok_b).sum())
    n = a_only + b_only
    return {"a_only": a_only, "b_only": b_only, "p": 1.0 if n == 0 else float(binomtest(a_only, n, 0.5).pvalue)}


KEY_PAIRS = [
    # (config, mode, reference config, reference mode, what it isolates). Chosen after seeing the first run: exploratory.
    ("convnext_gray_none", "plain", "v1_baseline", "plain", "Architecture alone: ConvNeXt-T vs ResNet-18, no augmentation, upright inference"),
    ("convnext_gray_d4", "sym", "convnext_gray_none", "plain", "D4 augmentation + symmetrised inference vs none (ConvNeXt, gray channels)"),
    ("convnext_phys_d4", "sym", "convnext_gray_d4", "sym", "Physics channels vs gray channels (ConvNeXt, D4 aug, symmetrised)"),
    ("resnet18_phys_d4", "sym", "resnet18_d4", "sym", "Physics channels vs gray channels (ResNet-18, D4 aug, symmetrised)"),
    ("convnext_phys_d4", "sym", "convnext_phys_d4", "plain", "Symmetrised vs plain inference (same trained models)"),
    ("convnext_phys_d4", "sym", "v1_baseline", "plain", "Best configuration vs baseline"),
]


def paired_bootstrap_diff(y, pa, pb, fn, n_boot=1000, seed=0):
    """Mean and 95% CI of fn(b) - fn(a), resampling images jointly (paired)."""
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 3:
            continue
        d.append(fn(y[i], pb[i]) - fn(y[i], pa[i]))
    return float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, run)
    return adj.tolist()


def paired_comparisons(oof: dict, y: np.ndarray, pairs=None) -> pd.DataFrame:
    rows = []
    for c, m, rc, rm, text in (pairs or KEY_PAIRS):
        if (c, m) not in oof or (rc, rm) not in oof:
            continue
        (p, mk), (q, mq) = oof[(c, m)], oof[(rc, rm)]
        both = mk & mq
        yy, pp, qq = y[both], p[both], q[both]
        t = mcnemar(qq.argmax(1) == yy, pp.argmax(1) == yy)          # a = reference, b = this config
        da, dlo, dhi = paired_bootstrap_diff(yy, qq, pp, _acc)
        ua, ulo, uhi = paired_bootstrap_diff(yy, qq, pp, _mauc)
        rows.append({"comparison": text, "this": f"{c} ({m})", "reference": f"{rc} ({rm})", "n": int(both.sum()),
                     "acc_diff": da, "acc_diff_ci": f"{dlo:+.3f} to {dhi:+.3f}", "auc_diff": ua,
                     "auc_diff_ci": f"{ulo:+.3f} to {uhi:+.3f}", "only_this_right": t["b_only"],
                     "only_ref_right": t["a_only"], "p": t["p"]})
    df = pd.DataFrame(rows)
    if len(df):
        df["p_holm"] = holm(df["p"].tolist())
    return df


def md_table(df: pd.DataFrame, floatfmt="{:.3f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)


def summarize(runs_dir: str, y: np.ndarray, out_dir: str, baseline: str = "v1_baseline", pairs=None) -> dict:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    df = load_runs(runs_dir)
    assert len(df), f"no results in {runs_dir}"
    configs = list(dict.fromkeys(df["config"]))
    baseline = baseline if baseline in configs else configs[0]
    n = len(y)

    # ---- fold-level table (mean +- std over folds x seeds)
    g = df.groupby(["config", "mode"])
    mean, std = g[METRICS].mean(), g[METRICS].std().fillna(0)
    tab = pd.DataFrame({"runs": g.size()})
    for m in METRICS:
        tab[m] = [f"{a:.3f} +- {b:.3f}" for a, b in zip(mean[m], std[m])]
    tab = tab.reset_index()
    tab.to_csv(os.path.join(out_dir, "fold_table.csv"), index=False)

    # ---- OOF analysis with bootstrap CIs and paired tests
    oof, rows = {}, []
    for c in configs:
        for mode in ("plain", "sym"):
            p, mask = oof_probs(runs_dir, c, mode, n)
            if mask.sum() < 30:
                continue
            oof[(c, mode)] = (p, mask)
    for (c, mode), (p, mask) in oof.items():
        yy, pp = y[mask], p[mask]
        lo, hi = bootstrap_ci(yy, pp, _mauc)
        alo, ahi = bootstrap_ci(yy, pp, _acc)
        clo, chi = bootstrap_ci(yy, pp, _cdm)
        row = {"config": c, "mode": mode, "n": int(mask.sum()), "acc": _acc(yy, pp), "acc_ci": f"{alo:.3f}-{ahi:.3f}",
               "macro_auc": _mauc(yy, pp), "auc_ci": f"{lo:.3f}-{hi:.3f}", "auc_cdm": _cdm(yy, pp), "cdm_ci": f"{clo:.3f}-{chi:.3f}"}
        if (baseline, "plain") in oof and (c, mode) != (baseline, "plain"):
            pb, mb = oof[(baseline, "plain")]
            both = mask & mb
            t = mcnemar(pb[both].argmax(1) == y[both], p[both].argmax(1) == y[both])
            row.update({"baseline_only_right": t["a_only"], "this_only_right": t["b_only"], "mcnemar_p": t["p"]})
        rows.append(row)
    if not rows:
        raise ValueError('need at least 30 out-of-fold images per config; run more folds')
    oof_tab = pd.DataFrame(rows)
    oof_tab.to_csv(os.path.join(out_dir, "oof_table.csv"), index=False)
    best = oof_tab.sort_values("macro_auc", ascending=False).iloc[0]
    pair_tab = paired_comparisons(oof, y, pairs)
    pair_tab.to_csv(os.path.join(out_dir, "paired_comparisons.csv"), index=False)

    # ---- figures
    ang = list(range(0, 360, 15))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, c in enumerate(configs):
        for mode, ls in (("plain", "-"), ("sym", "--")):
            s = df[(df.config == c) & (df["mode"] == mode)]
            if len(s):
                ax.plot(ang, np.mean(np.stack(s["curve_agree"]), 0), ls, color=f"C{i}", label=f"{c} ({mode})")
    ax.set_xlabel("rotation angle (deg)"); ax.set_ylabel("agreement with upright prediction")
    ax.set_title("Orientation response curve (solid: plain, dashed: D4-symmetrised)"); ax.set_ylim(0.3, 1.02)
    ax.legend(fontsize=6, ncol=2); fig.tight_layout(); fig.savefig(os.path.join(out_dir, "orientation_curves.png"), dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, c in enumerate(configs):
        for mode, ls in (("plain", "-"), ("sym", "--")):
            s_ = df[(df.config == c) & (df["mode"] == mode)]
            if len(s_):
                ax.plot(ang, np.mean(np.stack(s_["curve_acc"]), 0), ls, color=f"C{i}", label=f"{c} ({mode})")
    ax.set_xlabel("rotation angle (deg)"); ax.set_ylabel("accuracy on rotated test images"); ax.set_ylim(0.2, 1.0)
    ax.set_title("Accuracy vs rotation angle (solid: plain, dashed: D4-symmetrised)"); ax.legend(fontsize=6, ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "accuracy_vs_angle.png"), dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    t2 = oof_tab.sort_values("macro_auc")
    lo = [float(s.split("-")[0]) for s in t2["auc_ci"]]; hi = [float(s.split("-")[1]) for s in t2["auc_ci"]]
    lab = [f"{c} ({m})" for c, m in zip(t2.config, t2["mode"])]
    ax.barh(lab, t2["macro_auc"], xerr=[t2["macro_auc"] - lo, np.array(hi) - t2["macro_auc"]], color="C0", alpha=.8)
    ax.set_xlim(max(0.4, min(lo) - 0.05), 1.0); ax.set_xlabel("out-of-fold macro AUC (95% bootstrap CI)")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "auc_ci.png"), dpi=160); plt.close(fig)

    pb, mb = oof[(best.config, best["mode"])]
    cm = confusion_matrix(y[mb], pb[mb].argmax(1))
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    ax.set_xticks(range(3)); ax.set_xticklabels(CLASS_NAMES); ax.set_yticks(range(3)); ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"{best.config} ({best['mode']})", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "confusion_best.png"), dpi=160); plt.close(fig)

    # ---- statements generated from the data only
    def row(c, m):
        r = oof_tab[(oof_tab.config == c) & (oof_tab["mode"] == m)]
        return r.iloc[0] if len(r) else None
    base, lines = row(baseline, "plain"), []
    if base is not None:
        lines.append(f"Baseline ({baseline}, plain): out-of-fold macro AUC {base.macro_auc:.3f} (95% CI {base.auc_ci}), accuracy {base.acc:.3f} on {int(base.n)} images.")
        if (best.config, best["mode"]) != (baseline, "plain"):
            lines.append(f"Best configuration by out-of-fold macro AUC: {best.config} ({best['mode']}): {best.macro_auc:.3f} (95% CI {best.auc_ci}), "
                         f"accuracy {best.acc:.3f}. Uncorrected paired McNemar p = {best.mcnemar_p:.3g} vs the baseline "
                         f"({int(best.this_only_right)} images only the best gets right, {int(best.baseline_only_right)} only the baseline). "
                         f"This p-value is NOT adjusted for picking the best of {len(oof_tab)} configuration/mode variants, so do not call the "
                         f"difference statistically significant; see the Holm-adjusted comparison table for the corrected value.")
    for c in configs:
        a, b = df[(df.config == c) & (df["mode"] == "plain")], df[(df.config == c) & (df["mode"] == "sym")]
        if len(a) and len(b):
            lines.append(f"{c}: rotation-consistency (D4) {a.rcs.mean():.3f} plain -> {b.rcs.mean():.3f} symmetrised; "
                         f"orientation-sensitivity index {a.osi.mean():.3f} -> {b.osi.mean():.3f}; accuracy {a.acc.mean():.3f} -> {b.acc.mean():.3f}.")
    bs = df[(df.config == best.config) & (df["mode"] == best["mode"])]
    lines.append(f"Conformal prediction (alpha = 0.10) for {best.config} ({best['mode']}): coverage {bs.conf_coverage.mean():.3f}, mean set size {bs.conf_mean_set_size.mean():.2f}.")

    for _, r in pair_tab.iterrows():
        lo_, hi_ = (float(v) for v in r.auc_diff_ci.replace(" to ", " ").split())
        auc_flag = "AUC-difference CI excludes 0 (not multiplicity-adjusted)" if (lo_ > 0 or hi_ < 0) else "AUC-difference CI includes 0"
        verdict = (f"accuracy difference supported (Holm p = {r.p_holm:.3f}); {auc_flag}" if r.p_holm < 0.05
                   else f"accuracy difference not established (Holm p = {r.p_holm:.3f}); {auc_flag}")
        lines.append(f"{r.comparison}: accuracy diff {r.acc_diff:+.3f} (95% CI {r.acc_diff_ci}), macro-AUC diff {r.auc_diff:+.3f} "
                     f"(95% CI {r.auc_diff_ci}); {int(r.only_this_right)} vs {int(r.only_ref_right)} images only one gets right; {verdict}.")
    md = ["# Results (auto-generated; every number comes from runs/)", "",
          f"Images: {n}. Folds x seeds per config: {int(df.groupby('config').size().min() // 2)} (plain and symmetrised modes share each trained model).", "",
          "## Out-of-fold results with bootstrap CIs and paired tests", "", md_table(oof_tab), "",
          "_The mcnemar_p, baseline_only_right and this_only_right columns compare each row with the baseline (plain); they are uncorrected for the number of rows. Use the Holm-adjusted table below for any claim._", "",
          "## Selected paired comparisons (chosen AFTER the first benchmark run, so exploratory; paired bootstrap CIs; Holm-adjusted p over this table only)", "",
          (md_table(pair_tab) if len(pair_tab) else "(none of the pre-specified pairs have results yet)"), "",
          "## Fold-level mean +- std", "", md_table(tab, "{:.3f}"), "",
          "## Statements generated from the data", ""] + [f"- {l}" for l in lines] + ["",
          "## Figures", "", "![orientation](orientation_curves.png)", "", "![accuracy vs angle](accuracy_vs_angle.png)", "", "![auc](auc_ci.png)", "", "![cm](confusion_best.png)", "",
          "## Caveats", "",
          "- The best configuration was selected on the same cross-validation, so its score is slightly optimistic; confirm on fresh data.",
          "- Folds share the same images across configs, so comparisons are paired; differences of a few images are within noise.",
          "- Simulated data. Do not describe these results as real-sky performance."]
    open(os.path.join(out_dir, "RESULTS.md"), "w").write("\n".join(md))
    summary = {"baseline": baseline, "best": {k: (v.item() if hasattr(v, "item") else v) for k, v in best.items()}, "statements": lines}
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=1, default=str)
    return summary
