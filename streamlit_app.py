import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import matplotlib, numpy as np, pandas as pd, streamlit as st, torch
from PIL import Image
from symlens.explain import gradcam
from symlens.lensmodel import build_model
from symlens.physics import azimuthal_mean
from symlens.serve import _probs, _target_layer
from symlens.symmetry import rotate_disc
from symlens.uq import prediction_sets

ROOT = os.path.dirname(os.path.abspath(__file__))
DEMO, REPORT = os.path.join(ROOT, "demo"), os.path.join(ROOT, "report")
NAMES = ["No substructure", "CDM subhalos", "Vortex"]
KEYS = ["no_sub", "cdm", "vortex"]
MODELS = {"Best: ConvNeXt-Tiny with physics channels": "convnext_phys_d4",
          "ResNet-18 trained with rotations and flips": "resnet18_d4",
          "Baseline: ResNet-18, no augmentation": "v1_baseline"}
st.set_page_config(page_title="SymLens: dark matter lens classifier", page_icon="🔭", layout="wide")

@st.cache_resource(show_spinner="Loading model")
def load(name):
    meta = json.load(open(f"{DEMO}/{name}.json"))
    c = meta["config"]
    m = build_model(c["backbone"], c["channels"], c["size"], pretrained=False, widths=tuple(c["widths"]))
    m.load_state_dict(torch.load(f"{DEMO}/{name}.pt", map_location="cpu"))
    return m.float().eval(), meta

def picture(a, cap, col):
    col.image((np.clip(a, 0, 1) * 255).astype(np.uint8), caption=cap, use_container_width=True)

def colour(a, cmap="magma"):
    a = (a - a.min()) / (a.max() - a.min() + 1e-8)
    return matplotlib.colormaps[cmap](a)[..., :3]

def read(file):
    im = Image.open(file).convert("L").resize((64, 64), Image.BILINEAR)
    return np.asarray(im, np.float32) / 255

def big(a, cap, col):
    im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    col.image(im.resize((384, 384), Image.BICUBIC), caption=cap, use_container_width=True)

@st.cache_data
def sketch(kind):
    """Exaggerated illustration of each class (not model input)."""
    yy, xx = np.mgrid[-1:1:384j, -1:1:384j]
    r, t = np.hypot(xx, yy), np.arctan2(yy, xx)
    ring = 0.65 + 0.0 * t
    if kind == "cdm":
        for a in (-2.3, -0.4, 1.4):
            ring = ring + 0.09 * np.exp(-(np.angle(np.exp(1j * (t - a))) / 0.16) ** 2)
    img = np.exp(-((r - ring) / 0.07) ** 2) + 0.7 * np.exp(-(r / 0.09) ** 2)
    if kind == "cdm":
        for a in (-2.3, -0.4, 1.4):
            img += 0.9 * np.exp(-((xx - 0.78 * np.cos(a)) ** 2 + (yy - 0.78 * np.sin(a)) ** 2) / 0.003)
    if kind == "vortex":
        line = np.exp(-((xx + yy - 0.55) / 0.045) ** 2) * (np.hypot(xx - 0.28, yy - 0.28) < 0.55)
        img = img * (1 - 0.6 * line) + 0.55 * line
    return colour(np.clip(img, 0, 1), "inferno")

st.title("SymLens")
st.markdown("#### What kind of dark matter structure is bending this light?")
classify, science, rotation, results, about = st.tabs(
    ["Classify", "The science", "Rotation test", "Results", "About"])

with science:
    st.subheader("The idea in three steps")
    for col, t, d in zip(st.columns(3), ["1. A far galaxy shines", "2. A nearer galaxy bends the light", "3. We see a ring"], [
            "Its light travels towards us.",
            "Its gravity, mostly from invisible dark matter, acts like a magnifying glass.",
            "This is an Einstein ring. Small distortions in it hint at what the dark matter is like."]):
        with col.container(border=True):
            st.markdown(f"**{t}**")
            st.write(d)
    st.subheader("What the three classes look like")
    st.caption("Illustrations with the effect greatly exaggerated, followed by a real sample from the simulated dataset.")
    for k, n, what, look in zip(KEYS, NAMES, [
            "The dark matter halo is smooth.",
            "The halo holds small, round clumps of dark matter (cold dark matter theory).",
            "The halo holds a thin, line-like defect (some axion dark matter theories)."], [
            "An even, unbroken ring.",
            "Small local bumps in the ring, near each clump.",
            "A streak-like disturbance along a line."]):
        with st.container(border=True):
            st.markdown(f"### {n}")
            st.write(f"**What it means:** {what}  \n**What to look for:** {look}")
            a, b, c = st.columns(3)
            a.image(sketch(k), caption="Illustration", use_container_width=True)
            files = sorted(glob.glob(f"{DEMO}/samples/{k}_*.png"))
            if files:
                img = read(files[0])
                res = img - azimuthal_mean(torch.from_numpy(img.copy())[None, None])[0, 0].numpy()
                big(colour(img, "inferno"), "Real sample, in colour", b)
                big(colour(res, "coolwarm"), "Same sample, smooth ring removed", c)
    st.info("In real samples the differences are very faint and hard to judge by eye. "
            "That is why a model is used.")

if not glob.glob(f"{DEMO}/*.pt"):
    st.error("Model files are missing. Add the demo folder to the repository.")
    st.stop()

with classify:
    left, right = st.columns([1, 2], gap="large")
    with left:
        label = st.selectbox("Model", list(MODELS))
        source = st.radio("Image", ["Sample image", "Upload my own"], horizontal=True)
        truth = None
        if source == "Sample image":
            k = st.selectbox("True class of the sample", KEYS, format_func=lambda k: NAMES[KEYS.index(k)])
            files = sorted(glob.glob(f"{DEMO}/samples/{k}_*.png"))
            i = st.selectbox("Sample number", range(len(files)), format_func=lambda i: str(i + 1))
            file, truth = files[i], KEYS.index(k)
        else:
            file = st.file_uploader("Lens image (PNG or JPG)", type=["png", "jpg", "jpeg"])
            st.caption("Only images like the simulated training set give meaningful answers.")
        sym = st.toggle("Average over 8 rotations and flips", value=MODELS[label] != "v1_baseline",
                        key=f"sym_{MODELS[label]}")
        if file is not None:
            img = read(file)
            x = torch.from_numpy(img.copy())[None, None]
            with st.container(border=True):
                st.markdown("**Image going into the model**")
                big(colour(img, "inferno"), NAMES[truth] + f", sample {i + 1}" if truth is not None else "Your upload", st)
                st.caption("Shown in colour for readability. The model receives the grayscale values.")
    if file is None:
        right.info("Upload an image or choose a sample.")
    else:
        model, meta = load(MODELS[label])
        p = _probs([model], x, sym)
        pred = int(p.argmax())
        inset = np.where(prediction_sets(p[None], meta["qhat"]["sym" if sym else "plain"])[0])[0]
        heat = gradcam(model, _target_layer(model), x, class_idx=pred)[0].cpu().numpy()
        with right:
            with st.container(border=True):
                st.markdown("#### 1. Result")
                a, b = st.columns([2, 1])
                a.metric("Prediction", NAMES[pred])
                b.metric("Model score", f"{p[pred]:.1%}")
                if truth is not None:
                    (st.success if pred == truth else st.error)(
                        "Correct." if pred == truth else f"Wrong. The true class is {NAMES[truth]}.")
            with st.container(border=True):
                st.markdown("#### 2. Score for each class")
                for n, v in zip(NAMES, p):
                    st.progress(float(v), text=f"{n}: {v:.1%}")
                st.write("**90% conformal set:** " + (", ".join(NAMES[j] for j in inset) or "empty"))
                st.caption("Designed to include the true class about 90% of the time on similar data.")
            with st.container(border=True):
                st.markdown("#### 3. Where the model looked")
                a, b, c = st.columns(3)
                big(np.stack([img] * 3, -1), "Input", a)
                big(colour(heat, "jet"), "Grad-CAM heatmap", b)
                big(0.55 * np.stack([img] * 3, -1) + 0.45 * colour(heat, "jet"), "Overlay", c)
                st.caption("Red areas influenced the prediction most.")
            if MODELS[label] == "convnext_phys_d4":
                with st.container(border=True):
                    st.markdown("#### 4. What this model sees")
                    with torch.no_grad():
                        ch = model.prep(x)[0].numpy()
                    for col, c, n in zip(st.columns(3), ch, ["Raw image", "Smooth ring", "Residual"]):
                        picture(colour(c, "gray"), n, col)

with rotation:
    st.write("A lens has no preferred direction on the sky, so rotating the image should not change the answer. "
             "This test uses the image chosen on the Classify tab.")
    if file is not None:
        angle = st.slider("Rotate by (degrees)", 0, 345, 90, 15)
        base, bm = load("v1_baseline")
        best, gm = load("convnext_phys_d4")
        for col, n, m, s in zip(st.columns(2), ["Baseline", "Best, averaged"], [base, best], [False, True]):
            xr = rotate_disc(x, float(angle), fill=float(m.bg))
            q = _probs([m], xr, s)
            picture(xr[0, 0].numpy(), f"{n}: {NAMES[int(q.argmax())]} ({q.max():.0%})", col)
        if st.button("Plot the full turn"):
            with st.spinner("Testing 24 angles, this takes a little while"):
                ref = int(truth if truth is not None else _probs([best], x, True).argmax())
                rows = {a: [float(_probs([m], rotate_disc(x, float(a), fill=float(m.bg)), s)[ref])
                            for m, s in [(base, False), (best, True)]] for a in range(0, 360, 15)}
            st.line_chart(pd.DataFrame.from_dict(rows, orient="index", columns=["Baseline", "Best, averaged"]))
            st.caption(f"Probability given to '{NAMES[ref]}' at each angle.")

with results:
    st.write("5-fold cross-validation on 1,500 simulated images, one seed.")
    for col, n, v, was in zip(st.columns(3), ["Accuracy", "Macro AUC", "Unchanged under 8 orientations"],
                              ["86.9%", "0.965", "100%"], ["84.3%", "0.948", "23.6%"]):
        col.metric(n, v)
        col.caption(f"Baseline: {was}")
    st.write("The accuracy gain over the baseline is modest and not statistically established "
             "after correction (p = 0.065). 100% consistency follows from the averaging itself.")
    for f in ["accuracy_vs_angle.png", "auc_ci.png", "confusion_best.png", "orientation_curves.png"]:
        if os.path.exists(f"{REPORT}/{f}"):
            st.image(f"{REPORT}/{f}")
    for f, t in [("oof_table.csv", "All configurations"), ("paired_comparisons.csv", "Paired comparisons")]:
        if os.path.exists(f"{REPORT}/{f}"):
            with st.expander(t):
                st.dataframe(pd.read_csv(f"{REPORT}/{f}"), use_container_width=True)

with about:
    st.markdown("""
**Method.** Stratified 5-fold cross-validation, rotation and flip augmentation, physics input channels,
averaged inference, bootstrap confidence intervals, conformal prediction and Grad-CAM.

**Limits.** Simulated 64x64 images only. Not validated on real telescope data. The live app uses the models
from one fold, so its behaviour on single images can differ from the cross-validated averages.

[Source code on GitHub](https://github.com/DeepShah111/symlens)""")
