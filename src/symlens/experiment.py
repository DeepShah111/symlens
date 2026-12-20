"""Cross-validated benchmark runner. Resumable: finished (config, fold, seed) results are skipped."""
from __future__ import annotations
import copy, dataclasses, json, math, os, time
from dataclasses import dataclass, field
import numpy as np
import torch
import torch.nn as nn

from .aug import Augmenter
from .data import make_folds
from .lensmodel import build_model
from .metrics import expected_calibration_error, per_class_report
from .robustness import orientation_response_curve, osi, probs_over_group, rotation_consistency
from .symmetry import GROUPS, FrameAveraged, apply_g
from .train import seed_everything
from .uq import conformal_threshold, coverage_and_size, prediction_sets

ANGLES = list(range(0, 360, 15))


@dataclass
class Config:
    name: str
    backbone: str = "resnet18"
    pretrained: bool = True
    channels: str = "gray3"          # gray1 | gray3 | physics
    size: int = 224
    aug: str = "none"                # none | d4 | full
    epochs: int = 15
    lr: float = 5e-4
    wd: float = 0.05
    bs: int = 32
    smoothing: float = 0.05
    drop: float = 0.1
    train_sym: bool = False          # train THROUGH the D4-averaged model (8x cost)
    amp: bool = True
    widths: tuple = (8, 16, 16)


def presets(name: str) -> list[Config]:
    if name == "debug":      # CPU smoke test only
        kw = dict(pretrained=False, size=48, epochs=2, bs=32, amp=False)
        return [Config("dbg_base", **kw), Config("dbg_phys_full", channels="physics", aug="full", **kw),
                Config("dbg_eq", backbone="equivariant_d4", size=49, epochs=2, lr=5e-3, wd=1e-4,
                       pretrained=False, amp=False, widths=(4, 8))]
    quick = [
        Config("v1_baseline", "resnet18", channels="gray3", aug="none"),
        Config("resnet18_d4", "resnet18", aug="d4"),
        Config("resnet18_full", "resnet18", aug="full"),
        Config("resnet18_phys_full", "resnet18", channels="physics", aug="full"),
        Config("resnet18_phys_d4", "resnet18", channels="physics", aug="d4"),
        Config("convnext_phys_d4", "convnext_tiny", channels="physics", aug="d4", lr=2e-4, epochs=15),
        Config("convnext_phys_full", "convnext_tiny", channels="physics", aug="full", lr=2e-4, epochs=15),
        Config("equivariant_d4", "equivariant_d4", size=129, aug="d4", epochs=30, lr=5e-3, wd=1e-4, amp=False,
               widths=(8, 16, 16)),
    ]
    if name == "extra":      # controls for the ConvNeXt result: is it the architecture, the augmentation, or the channels?
        return [Config("convnext_gray_d4", "convnext_tiny", channels="gray3", aug="d4", lr=2e-4, epochs=15),
                Config("convnext_gray_none", "convnext_tiny", channels="gray3", aug="none", lr=2e-4, epochs=15)]
    if name == "quick":
        return quick
    if name == "full":
        return quick + [
            Config("resnet18_phys_full_symtrain", "resnet18", channels="physics", aug="full", train_sym=True),
            Config("resnet50_phys_full", "resnet50", channels="physics", aug="full", lr=3e-4),
            Config("convnext_gray_full", "convnext_tiny", channels="gray3", aug="full", lr=2e-4),
            Config("equivariant_c8", "equivariant_c8", size=129, aug="full", epochs=40, lr=5e-3, wd=1e-4, amp=False),
        ]
    raise ValueError(name)


def _autocast(cfg, device):
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=cfg.amp and device.type == "cuda")


@torch.no_grad()
def predict(model, X, device, mode="plain", bs=64, amp=False) -> np.ndarray:
    model.eval()
    ac = torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda")
    out = []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs].to(device)
        with ac:
            if mode == "plain":
                p = model(xb).float().softmax(-1)
            else:
                p = torch.stack([model(apply_g(xb, g)).float().softmax(-1) for g in GROUPS["D4"]]).mean(0)
        out.append(p.cpu())
    return torch.cat(out).numpy()


def train_fold(cfg: Config, X, y, tr, va, device, seed: int):
    seed_everything(seed)
    model = build_model(cfg.backbone, cfg.channels, cfg.size, cfg.pretrained, cfg.drop, cfg.widths).to(device)
    model.fit_stats(X[tr])
    Xg, yg = X[tr].to(device), y[tr].to(device)
    Xv, yv = X[va].to(device), y[va].to(device)
    aug = Augmenter(cfg.aug, fill=float(model.bg))
    net = FrameAveraged(model, "D4", "logits") if cfg.train_sym else model
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    spe = math.ceil(len(tr) / cfg.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * spe, pct_start=0.2)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")
    crit = nn.CrossEntropyLoss(label_smoothing=cfg.smoothing)
    best, best_state, hist = 1e9, None, []
    for ep in range(cfg.epochs):
        model.train()
        perm = torch.randperm(len(tr), device=device)
        tl, tc = 0.0, 0
        for i in range(0, len(tr), cfg.bs):
            idx = perm[i:i + cfg.bs]
            if len(idx) < 2:
                continue
            xb, yb = aug(Xg[idx]), yg[idx]
            with _autocast(cfg, device):
                logits = net(xb)
                loss = crit(logits.float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * len(idx); tc += (logits.argmax(-1) == yb).sum().item()
        model.eval()
        with torch.no_grad(), _autocast(cfg, device):
            vl = nn.functional.cross_entropy(torch.cat([model(Xv[j:j + 64]).float() for j in range(0, len(Xv), 64)]), yv).item()
        hist.append({"epoch": ep + 1, "train_loss": tl / len(tr), "train_acc": tc / len(tr), "val_loss": vl})
        if vl < best:
            best, best_state = vl, copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    model.load_state_dict(best_state)
    return model.eval(), hist


def evaluate_fold(cfg: Config, model, X, y, va, te, device) -> tuple[dict, dict]:
    res, oof = {}, {}
    ytest = y[te].numpy()
    wrappers = {"plain": model, "sym": FrameAveraged(model, "D4", "probs").eval()}
    for mode, wrap in wrappers.items():
        p_te = predict(model, X[te], device, mode, amp=False)
        p_va = predict(model, X[va], device, mode, amp=False)
        r = per_class_report(p_te, ytest)
        r["ece"] = expected_calibration_error(p_te, ytest)
        qhat = conformal_threshold(p_va, y[va].numpy(), alpha=0.1)
        r.update({f"conf_{k}": v for k, v in coverage_and_size(prediction_sets(p_te, qhat), ytest).items()})
        r["qhat"] = qhat
        with torch.no_grad():                      # fp32 on purpose: keeps D4 averaging exact
            xt, yt = X[te].to(device), y[te].to(device)
            rc = rotation_consistency(probs_over_group(wrap, xt, "D4", bs=32))
            curve = orientation_response_curve(wrap, xt, yt, ANGLES, fill=float(model.bg), bs=32)
        r.update({"rcs": rc["rcs"], "flip_rate": rc["flip_rate"], "mean_tv": rc["mean_tv"], "osi": osi(curve),
                  "curve_agree": curve["agree"], "curve_acc": curve["acc"]})
        res[mode] = r
        oof[mode] = p_te
    return res, oof


def run_benchmark(configs, X, y, out_dir, n_folds=5, seeds=(0,), device=None, only_folds=None, force=False,
                  save_models=True, log=print):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds = make_folds(y.numpy(), n_folds)
    os.makedirs(out_dir, exist_ok=True)
    for cfg in configs:
        cdir = os.path.join(out_dir, cfg.name)
        os.makedirs(cdir, exist_ok=True)
        json.dump(dataclasses.asdict(cfg), open(os.path.join(cdir, "config.json"), "w"), indent=1)
        for f, (tr, va, te) in enumerate(folds):
            if only_folds is not None and f not in only_folds:
                continue
            for seed in seeds:
                tag = os.path.join(cdir, f"f{f}_s{seed}")
                if os.path.exists(tag + ".json") and not force:
                    log(f"skip {cfg.name} fold {f} seed {seed} (done)"); continue
                t0 = time.time()
                try:
                    model, hist = train_fold(cfg, X, y, tr, va, device, seed)
                except ImportError as e:
                    log(f"SKIP {cfg.name}: {e}"); break
                res, oof = evaluate_fold(cfg, model, X, y, va, te, device)
                np.savez(tag + ".npz", test_idx=te, **{f"probs_{m}": p for m, p in oof.items()})
                if save_models:
                    torch.save(model.state_dict(), tag + ".pt")
                json.dump({"config": cfg.name, "fold": f, "seed": seed, "seconds": round(time.time() - t0),
                           "best_epoch": int(np.argmin([h["val_loss"] for h in hist])) + 1, "history": hist,
                           "results": res}, open(tag + ".json", "w"))
                log(f"{cfg.name} f{f} s{seed}: plain acc {res['plain']['acc']:.3f} auc {res['plain']['macro_auc']:.3f} | "
                    f"sym acc {res['sym']['acc']:.3f} auc {res['sym']['macro_auc']:.3f} | "
                    f"RCS {res['plain']['rcs']:.3f}->{res['sym']['rcs']:.3f} | {time.time() - t0:.0f}s")
