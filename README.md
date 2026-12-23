# SymLens

**[Try the live app](https://symlens.streamlit.app/)**: https://symlens.streamlit.app/ choose a lens image, classify it, see where the model looked and rotate it.

![Classify tab](docs/screenshots/classify.png)

Symmetry-aware classification of dark-matter substructure (no_sub / cdm / vortex) in **simulated**
strong-lensing images, with a cross-validated benchmark and an orientation-robustness suite.

Lensing images have no preferred sky orientation or handedness, so a classifier's answer should not change
when the image is rotated or flipped. This project measures how much standard models violate that, and tests
simple ways to fix it: symmetry-aware augmentation, exact symmetrisation at inference, and physics-structured
input channels.

All numbers below come from `report/RESULTS.md` (5-fold cross-validation, 1,500 simulated 64x64 images,
**single seed**).

## The live app

| Tab | What you can do |
|---|---|
| Classify | Pick one of three models and a held-out sample (or upload an image); see class scores, a 90% conformal set and a Grad-CAM heatmap |
| The science | Learn what lensing is and what the three classes mean |
| Rotation test | Rotate the image and compare the baseline with the symmetry-aware model |
| Results | Browse the cross-validation figures and tables |

![Grad-CAM view](docs/screenshots/heatmap.png)

![Class explanations](docs/screenshots/science.png)

The illustrations in the app exaggerate each effect. The app runs models from a single fold, so individual
answers can differ from the cross-validated averages below. Grad-CAM is a coarse guide to where the model looked,
not proof of its reasoning.

## Headline result

| Model | Accuracy | Macro AUC (95% CI) | Predictions unchanged under all 8 rotations/flips |
|---|---|---|---|
| ResNet-18, no augmentation (baseline) | 0.843 | 0.948 (0.939-0.956) | 23.6% |
| ConvNeXt-Tiny + physics channels + D4 augmentation, D4-symmetrised inference | **0.869** | **0.965** (0.959-0.972) | 100% (exact by construction) |

Paired differences (best vs baseline): macro AUC **+0.018** (95% CI +0.010 to +0.027), accuracy +0.025
(95% CI +0.006 to +0.046). After Holm correction for the 6 comparisons in the report the accuracy difference is
**not established** (p = 0.065), and the best configuration was selected on the same cross-validation, so treat the
gain as modest and confirm it on fresh data.

![AUC with 95% CIs](report/auc_ci.png)

## What the experiments show

* **A standard model is orientation-fragile.** The baseline keeps the same prediction under all 8 rotations/flips on only
  23.6% of test images, and its accuracy falls from 0.843 to 0.464 when predictions are averaged over orientations.
  Its accuracy collapses near 90 and 270 degrees (figure below).
* **D4 augmentation keeps accuracy roughly flat across rotation angles**, including angles that are not multiples of 90.
* **Symmetrised inference helps the best model:** accuracy +0.019 (95% CI +0.007 to +0.033), same trained weights
  (Holm p = 0.035). Cost: 8x inference.
* **Physics channels help ConvNeXt but not ResNet-18.** Input channels [raw, azimuthal mean, residual] instead of three
  copies of the gray image: ConvNeXt accuracy +0.025 (95% CI +0.009 to +0.041, Holm p = 0.016); ResNet-18 +0.006
  (95% CI -0.009 to +0.020, not established).
* **Architecture alone does not raise upright accuracy:** ConvNeXt vs ResNet-18, no augmentation: -0.015
  (95% CI -0.035 to +0.004).
* **Full-angle augmentation (continuous rotation, flux, noise) lowered accuracy** for both architectures
  (ResNet-18 0.771, ConvNeXt 0.823 vs 0.810 and 0.869 with D4 only), while improving agreement at off-grid angles.
* **Errors are CDM vs vortex.** For the best model, no_sub is classified perfectly (500/500); 173 of the 197 errors are
  cdm/vortex confusions and 24 are cdm predicted as no_sub.
* **Uncertainty:** split-conformal prediction sets reach 0.908 coverage at a 90% target (mean set size 1.09).
  Symmetrising slightly worsens calibration (ECE 0.050 to 0.064).

![Accuracy vs rotation angle](report/accuracy_vs_angle.png)

![Confusion matrix of the best model](report/confusion_best.png)

## Data audit

Axis directions of the lens images are far from uniform (Rayleigh p about 6e-28, preferred axis about 127 degrees), but the
axis angle alone predicts the class at only 0.369 vs 0.333 chance. So the baseline's fragility is mainly a
**distribution shift** (it has only seen one orientation range), not label leakage. Rotation-invariant elongation
alone predicts the class at 0.451; I cannot tell whether that reflects real substructure or a simulation artifact.

## Limitations

* Simulated data only (1,500 images, 64x64), one seed, one dataset. Do not read these as real-sky results.
* The best configuration was chosen on the same cross-validation, and the paired comparisons were chosen after the first
  run (exploratory). Holm correction covers only the six comparisons in the table.
* Symmetrised inference costs 8x compute, and its probabilities are slightly less calibrated.
* The physics-channel benefit appeared for ConvNeXt only; I did not test the interaction formally.
* An exactly gridded E(2)-equivariant CNN (escnn) is implemented and unit-tested, but it was not benchmarked because
  escnn did not install in the Colab environment used.

## What is implemented

| Piece | Module |
|---|---|
| Leakage-free stratified K-fold with validation split, paired across configs | `data.py` |
| GPU augmentation: none / D4 / full-angle (+ flux, noise), background-aware masking | `aug.py`, `lensmodel.py` |
| Exact D4 symmetrisation of any backbone (also through resize and channel construction) | `symmetry.py` |
| Physics channels and angular-harmonic features | `physics.py` |
| Orientation benchmark: response curve, sensitivity index, rotation-consistency score | `robustness.py` |
| Split-conformal prediction sets, exact FPR@TPR, ECE | `uq.py`, `metrics.py` |
| Correct Grad-CAM and attention rollout (checked against PyTorch attention) | `explain.py` |
| Orientation audit (angle vs elongation, Rayleigh test) | `audit.py` |
| Resumable runner, report with bootstrap CIs, McNemar tests and Holm correction | `experiment.py`, `report.py` |
| Streamlit web app (with a scheduled GitHub Actions keep-awake job) | `streamlit_app.py`, `serve.py` |

## Reproduce

```bash
pip install -e ".[dev]" scipy matplotlib
python scripts/prepare_data.py --zip dataset.zip --csv metadata.csv --out data
python scripts/audit_orientation.py --data data
python scripts/run_benchmark.py --preset quick --data data --out runs      # about 1.5 h on a T4; resumable
python scripts/run_benchmark.py --preset extra --data data --out runs      # two ConvNeXt controls
python scripts/make_report.py --data data --runs runs --out report
pytest -q
```
The dataset is not included. It expects `dataset.zip` (class folders `no_sub/`, `cdm/`, `vortex/`) and `metadata.csv`
with columns `class` and `filename`. The training weights are not committed; `demo/` holds the
half-precision copies and sample images that the app needs.

To run the app locally:

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```
