# SymLens blueprint: from "augmentation helped" to a symmetry-first project

## 1. Thesis
Lensing has no preferred sky orientation or handedness, so the label must be invariant to the dihedral
group acting on the image. v1 handled this by augmentation and by a from-scratch equivariant net.
v2 treats symmetry as a first-class design axis with three layers: **(a) input** (physics-structured,
rotation-aware channels), **(b) model** (exact symmetrisation of any pretrained backbone, or an exactly
gridded equivariant net), **(c) evaluation** (a benchmark that measures orientation robustness directly,
instead of one TTA accuracy number).

## 2. Unique features
| # | Feature | Why it is physical | Status |
|---|---|---|---|
| F1 | **Symmetrised transfer learning**: average any pretrained backbone over D4 (`FrameAveraged`). Exact invariance, keeps ImageNet/SSL accuracy | label is D4-invariant | built, tested exact |
| F2 | **Exact-grid equivariant net**: odd input size + anti-aliased pooling; D4 or C8 | removes the grid error that made v1 inexact (v1 at 128x128: logits moved ~0.05 under 90 deg; at 129: 1e-7) | built, tested |
| F3 | **Physics-structured channels** [raw, azimuthal mean, residual] instead of 3 copies of one gray channel | smooth deflector vs perturbations | built, tested |
| F4 | **Angular-harmonic invariants** of the residual | substructure breaks circular symmetry at specific angular scales | built, tested |
| F5 | **Orientation benchmark**: response curve, OSI, rotation-consistency score (RCS) | quantifies what the README only asserted | built |
| F6 | **Explanation-equivariance score** plus corrected Grad-CAM and rollout | a trustworthy explanation should rotate with the image | built (faithfulness tests planned) |
| F7 | **Conformal prediction sets** with coverage guarantee, plus risk-coverage curves | triage of millions of lenses needs calibrated abstention | built, tested |
| F8 | **Instrument-realistic augmentation and stress tests**: PSF, Poisson + Gaussian noise, pixel scale (replaces generic blur/jitter) | survey differences (Euclid, Rubin, HST-like) | planned |
| F9 | **Principal-axis canonicalisation** (align to lens ellipticity axis, resolve 180 deg / flip by averaging) | cheaper than 8-fold averaging | planned |
| F10 | **Symmetry-aware self-supervised pretraining** on unlabeled lenses (D4 / continuous-rotation views) | little labelled data | planned |
| F11 | **Rotation-consistency regulariser** (KL between predictions under g) for non-invariant backbones | soft symmetry at no inference cost | planned |
| F12 | **Cross-simulation robustness** (train on one DeepLense simulation set, test on another) if available | domain shift | planned |
| F13 | **Rigorous protocol**: repeated stratified K-fold, >=3 seeds, test touched once, paired McNemar | 225-image splits cannot rank models | planned |

## 3. Model zoo and how "best" gets decided
I cannot name the best model without GPU experiments on the real data; the harness decides.
Tiers: A) timm CNNs (ConvNeXt-Tiny, ResNet-50, EfficientNetV2-S); B) ViT-S (DeiT-S / DINOv2-S/14); C) exact-grid
equivariant D4/C8 from scratch (and after SSL pretraining); D) ensembles of the winners (5 seeds). Each is run as
{no aug, D4 aug, D4 aug + full-angle aug} x {plain, FrameAveraged} x {replicated gray, physics channels}.
Selection: mean macro-AUC and CDM-AUC across folds with intervals; ties broken by RCS, then cost.
Pre-registered hypotheses: H1 symmetrised pretrained beats scratch equivariant at ~1.5k images; H2 physics channels beat
replicated gray on pretrained backbones; H3 symmetrisation and augmentation are complementary at 45 deg; H4 conformal sets reach nominal coverage.

## 4. What the smoke tests already show (SYNTHETIC data, one seed, 180 test images; pipeline check only)
| Variant | Acc | RCS (D4) | OSI (15-deg grid) | Note |
|---|---|---|---|---|
| plain CNN, no aug | 95.0% | 0.944 | 0.179 | acc at 45 deg 75% |
| plain CNN + D4 aug | 92.8% | 0.944 | 0.023 | acc at 45 deg 90.6% |
| plain CNN, D4 frame-averaged | 90.0% | 1.000 (TV 1e-8) | 0.191 | exact on D4, NOT at 45 deg; 8x cost |
| EquivariantNet D4 (escnn, odd size) | 97.5% (different, smaller run) | 1.000 | - | trains fine with lr 5e-3, 25 epochs |
Accuracy differences here are within noise (1 image = 0.56 points). The informative facts are structural:
exact invariance on D4 is real and measurable; **D4 averaging does not protect against 45-degree rotations**, so F1
should be combined with full-angle augmentation (H3) or a C8/C16 frame; and the equivariant net is trainable.

## 5. Roadmap (today = 13 Nov 2026)
| When | Work |
|---|---|
| Nov, weeks 1-2 | Real-data loader with stratified K-fold; restore/regenerate baselines under the new protocol; model-zoo harness |
| Nov-Dec | F1/F3/F4 ablations on real data; equivariant net tuning; F8 augmentation and stress tests |
| Dec | F10 SSL pretraining if enough unlabeled images; F7 conformal + F5/F6 reports; fixed explainability figures |
| Jan 2027 | Demo on HF Space (weights on the Hub), docs, short technical report; first contributions to ML4SCI/DeepLense (issues, small PRs) |
| Feb 2027 | GSoC org list expected; read ML4SCI ideas and rules; talk to mentors |
| Mar 2027 | Proposal in your own words; submit well before the deadline |

## 6. GSoC status (checked 13 Nov 2026)
* GSoC 2026 is over (contributors announced 30 Apr 2026; work ended around September; extended projects to 2 Nov).
* **GSoC 2027 dates are not published yet.** 2026 pattern: org applications 19 Jan-3 Feb, orgs announced 19 Feb, contributor proposals 16-31 Mar, results 30 Apr. Expect something similar; confirm on the official timeline.
* ML4SCI participated in 2026 as an umbrella org and DeepLense is one of its projects; participation in 2027 is not confirmed until the org list (expected mid/late Feb 2027). Contact: ml4-sci@cern.ch (from their site).
* Eligibility per third-party guides: 18+, student or open-source beginner. Check Google's official contributor rules yourself, including limits on repeat participation.
* ML4SCI asks applicants to complete a per-project evaluation test; 2026 evaluation work was submitted as pull requests to the ML4SCI/DeepLense repository. The 2027 process may differ.
* Several organisations restrict AI-written proposals. Write your proposal yourself and check ML4SCI's policy.

## 7. Limits
No real-data results yet; GPU runs needed for model selection; escnn dihedral kernels need scikit-learn <1.6 (tested 1.4.2); the synthetic images are not physical lensing simulations.
