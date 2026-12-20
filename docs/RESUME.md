# Using this project for data-science applications (honest version)

## Rules
1. Quote only numbers from `report/RESULTS.md` or `report/summary.json`. The report generates sentences from the data; start from those.
2. Say "simulated gravitational-lensing images". Never imply real-sky performance.
3. If a difference is not significant in the report (McNemar p >= 0.05), say "comparable", not "better".
4. The best configuration was chosen on the same cross-validation: call the score a cross-validated estimate.

## Bullet skeletons (fill the braces from the report; delete any bullet whose claim the data does not support)
* Built a reproducible PyTorch benchmark for 3-class dark-matter substructure classification on {N} simulated lensing images: stratified 5-fold CV, {K} configurations, bootstrap CIs and paired McNemar tests; best model {config} reached out-of-fold macro AUC {auc} (95% CI {ci}) vs {base_auc} for a pretrained-ResNet baseline.
* Exploited the physical rotation/reflection symmetry of lensing: exact D4 symmetrisation of pretrained backbones raised rotation-consistency from {rcs_plain} to {rcs_sym} (orientation-sensitivity index {osi_plain} to {osi_sym}) {at a change in accuracy of {delta}}.
* Added physics-structured inputs (azimuthal-mean / residual channels) and an exactly gridded E(2)-equivariant CNN; unit tests verify invariance to 1e-4.
* Quantified uncertainty with split-conformal prediction sets ({coverage} coverage at alpha = 0.10, mean set size {size}) and expected calibration error {ece}.
* Engineering: {n_tests} unit tests (run pytest to get the count), resumable runs, leakage-free folds, auto-generated report, Gradio demo.

## Interview story (2 minutes)
Problem and why symmetry matters; the v1 mistakes I found in my own work (inexact equivariance on an even grid, a wrong attention-rollout hook, confounded augmentation, validation-selected results) and how the new protocol fixes them; the benchmark design (paired folds, CIs, McNemar); the key finding from your own report; the limits (simulated data, small dataset, selection on CV).

## What not to claim
Real-sky performance; "state of the art"; anything about GSoC results; any number not in the report.
