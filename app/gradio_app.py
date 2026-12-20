"""Gradio demo. Usage: python app/gradio_app.py --runs runs --config resnet18_phys_full"""
import argparse, os, sys
import numpy as np
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from symlens.serve import analyze, load_ensemble, ANGLES
from symlens.data import CLASS_NAMES


def build(runs, config, samples_dir=None, n_models=2, angle_step=30):
    import gradio as gr
    models, qhat, cfg = load_ensemble(runs, config)
    models = models[:n_models]
    angles = list(range(0, 360, angle_step))

    def run(img):
        if img is None:
            return None, "Upload a lens image.", None, None, None
        g = np.asarray(Image.fromarray(img).convert("L"), dtype=np.float32) / 255.0
        if g.shape[0] != g.shape[1]:
            s = max(g.shape); g = np.asarray(Image.fromarray(g).resize((s, s)), dtype=np.float32)
        r = analyze(models, qhat, g, angles=angles)
        label = {CLASS_NAMES[i]: float(r["p_sym"][i]) for i in range(3)}
        cset = ", ".join(CLASS_NAMES[i] for i in r["set"]) or "(empty: unusual image)"
        txt = (f"Prediction (D4-symmetrised ensemble of {len(models)} models): **{CLASS_NAMES[r['pred']]}**\n\n"
               f"90% conformal set: **{{{cset}}}**  (calibrated per single model; ensemble coverage is approximate)\n\n"
               f"Plain vs symmetrised top-class probability: {r['p_plain'][r['pred']]:.2f} vs {r['p_sym'][r['pred']]:.2f}")
        f1, ax = plt.subplots(figsize=(5, 3)); ax.plot(r["angles"], r["curve"]["plain"], label="plain"); ax.plot(r["angles"], r["curve"]["sym"], "--", label="D4-symmetrised")
        ax.set_xlabel("rotation (deg)"); ax.set_ylabel("P(predicted class)"); ax.set_ylim(0, 1.02); ax.legend(); f1.tight_layout()
        f2, axs = plt.subplots(1, 3, figsize=(7, 2.4))
        for k, a in enumerate(axs):
            a.imshow(r["channels"][min(k, r["channels"].shape[0] - 1)], cmap="magma"); a.axis("off")
        axs[0].set_title("raw", fontsize=8); axs[1].set_title("smooth (azimuthal mean)" if r["channels"].shape[0] == 3 else "", fontsize=8)
        axs[2].set_title("residual" if r["channels"].shape[0] == 3 else "", fontsize=8); f2.tight_layout()
        f3, a3 = plt.subplots(figsize=(3, 3)); a3.imshow(g, cmap="gray"); a3.imshow(r["heat"], cmap="jet", alpha=0.4)
        a3.axis("off"); a3.set_title("Grad-CAM / saliency", fontsize=8); f3.tight_layout()
        return label, txt, f1, f2, f3

    with gr.Blocks(title="SymLens") as demo:
        gr.Markdown("# SymLens: dark-matter morphology with symmetry-aware inference\n"
                    "Simulated lensing images only. Numbers shown are model outputs, not real-sky measurements.")
        inp = gr.Image(type="numpy", label="Lens image")
        btn = gr.Button("Analyse")
        lab, txt = gr.Label(num_top_classes=3), gr.Markdown()
        with gr.Row():
            p1, p2, p3 = gr.Plot(label="Orientation response"), gr.Plot(label="Physics channels"), gr.Plot(label="Explanation")
        btn.click(run, inp, [lab, txt, p1, p2, p3])
        if samples_dir and os.path.isdir(samples_dir):
            gr.Examples([os.path.join(samples_dir, f) for f in sorted(os.listdir(samples_dir))[:6]], inp)
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", default="runs"); ap.add_argument("--config", required=True)
    ap.add_argument("--samples", default="demo_samples"); ap.add_argument("--share", action="store_true")
    ap.add_argument("--n-models", type=int, default=2); ap.add_argument("--angle-step", type=int, default=30)
    a = ap.parse_args()
    build(a.runs, a.config, a.samples, a.n_models, a.angle_step).launch(share=a.share)
