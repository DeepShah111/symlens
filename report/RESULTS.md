# Results (auto-generated; every number comes from runs/)

Images: 1500. Folds x seeds per config: 5 (plain and symmetrised modes share each trained model).

## Out-of-fold results with bootstrap CIs and paired tests

| config | mode | n | acc | acc_ci | macro_auc | auc_ci | auc_cdm | cdm_ci | baseline_only_right | this_only_right | mcnemar_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| convnext_gray_d4 | plain | 1500 | 0.827 | 0.808-0.846 | 0.941 | 0.931-0.949 | 0.899 | 0.883-0.914 | 151.000 | 126.000 | 0.149 |
| convnext_gray_d4 | sym | 1500 | 0.843 | 0.825-0.862 | 0.954 | 0.947-0.961 | 0.919 | 0.907-0.933 | 127.000 | 127.000 | 1.000 |
| convnext_gray_none | plain | 1500 | 0.829 | 0.809-0.847 | 0.941 | 0.931-0.951 | 0.897 | 0.878-0.913 | 121.000 | 99.000 | 0.157 |
| convnext_gray_none | sym | 1500 | 0.783 | 0.763-0.804 | 0.922 | 0.912-0.931 | 0.855 | 0.837-0.874 | 211.000 | 121.000 | 0.000 |
| convnext_phys_d4 | plain | 1500 | 0.849 | 0.832-0.867 | 0.956 | 0.949-0.963 | 0.926 | 0.914-0.938 | 129.000 | 138.000 | 0.625 |
| convnext_phys_d4 | sym | 1500 | 0.869 | 0.853-0.884 | 0.965 | 0.959-0.972 | 0.941 | 0.930-0.952 | 100.000 | 138.000 | 0.016 |
| convnext_phys_full | plain | 1500 | 0.815 | 0.794-0.833 | 0.935 | 0.925-0.944 | 0.884 | 0.866-0.902 | 149.000 | 106.000 | 0.008 |
| convnext_phys_full | sym | 1500 | 0.823 | 0.804-0.841 | 0.942 | 0.934-0.951 | 0.898 | 0.881-0.913 | 145.000 | 115.000 | 0.072 |
| resnet18_d4 | plain | 1500 | 0.811 | 0.791-0.829 | 0.929 | 0.919-0.938 | 0.874 | 0.855-0.891 | 138.000 | 90.000 | 0.002 |
| resnet18_d4 | sym | 1500 | 0.810 | 0.791-0.829 | 0.939 | 0.930-0.947 | 0.887 | 0.870-0.903 | 136.000 | 86.000 | 0.001 |
| resnet18_full | plain | 1500 | 0.765 | 0.743-0.785 | 0.898 | 0.886-0.909 | 0.828 | 0.804-0.847 | 192.000 | 75.000 | 0.000 |
| resnet18_full | sym | 1500 | 0.771 | 0.748-0.791 | 0.908 | 0.896-0.918 | 0.838 | 0.816-0.858 | 186.000 | 77.000 | 0.000 |
| resnet18_phys_d4 | plain | 1500 | 0.793 | 0.773-0.813 | 0.924 | 0.913-0.933 | 0.865 | 0.844-0.882 | 165.000 | 90.000 | 0.000 |
| resnet18_phys_d4 | sym | 1500 | 0.816 | 0.796-0.834 | 0.935 | 0.925-0.944 | 0.881 | 0.862-0.898 | 126.000 | 85.000 | 0.006 |
| resnet18_phys_full | plain | 1500 | 0.757 | 0.735-0.778 | 0.900 | 0.888-0.911 | 0.827 | 0.805-0.848 | 202.000 | 73.000 | 0.000 |
| resnet18_phys_full | sym | 1500 | 0.771 | 0.749-0.791 | 0.907 | 0.896-0.918 | 0.835 | 0.813-0.853 | 183.000 | 75.000 | 0.000 |
| v1_baseline | plain | 1500 | 0.843 | 0.825-0.861 | 0.948 | 0.939-0.956 | 0.904 | 0.887-0.919 | nan | nan | nan |
| v1_baseline | sym | 1500 | 0.464 | 0.440-0.489 | 0.897 | 0.886-0.909 | 0.793 | 0.771-0.817 | 661.000 | 92.000 | 0.000 |

_The mcnemar_p, baseline_only_right and this_only_right columns compare each row with the baseline (plain); they are uncorrected for the number of rows. Use the Holm-adjusted table below for any claim._

## Selected paired comparisons (chosen AFTER the first benchmark run, so exploratory; paired bootstrap CIs; Holm-adjusted p over this table only)

| comparison | this | reference | n | acc_diff | acc_diff_ci | auc_diff | auc_diff_ci | only_this_right | only_ref_right | p | p_holm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Architecture alone: ConvNeXt-T vs ResNet-18, no augmentation, upright inference | convnext_gray_none (plain) | v1_baseline (plain) | 1500 | -0.015 | -0.035 to +0.004 | -0.006 | -0.015 to +0.003 | 99 | 121 | 0.157 | 0.470 |
| D4 augmentation + symmetrised inference vs none (ConvNeXt, gray channels) | convnext_gray_d4 (sym) | convnext_gray_none (plain) | 1500 | 0.016 | -0.005 to +0.035 | 0.013 | +0.004 to +0.022 | 126 | 104 | 0.166 | 0.470 |
| Physics channels vs gray channels (ConvNeXt, D4 aug, symmetrised) | convnext_phys_d4 (sym) | convnext_gray_d4 (sym) | 1500 | 0.025 | +0.009 to +0.041 | 0.012 | +0.006 to +0.017 | 96 | 58 | 0.003 | 0.016 |
| Physics channels vs gray channels (ResNet-18, D4 aug, symmetrised) | resnet18_phys_d4 (sym) | resnet18_d4 (sym) | 1500 | 0.006 | -0.009 to +0.020 | -0.004 | -0.009 to +0.001 | 73 | 64 | 0.494 | 0.494 |
| Symmetrised vs plain inference (same trained models) | convnext_phys_d4 (sym) | convnext_phys_d4 (plain) | 1500 | 0.019 | +0.007 to +0.033 | 0.009 | +0.006 to +0.013 | 69 | 40 | 0.007 | 0.035 |
| Best configuration vs baseline | convnext_phys_d4 (sym) | v1_baseline (plain) | 1500 | 0.025 | +0.006 to +0.046 | 0.018 | +0.010 to +0.027 | 138 | 100 | 0.016 | 0.065 |

## Fold-level mean +- std

| config | mode | runs | acc | macro_auc | auc_cdm | fpr90_cdm | ece | rcs | osi | conf_coverage | conf_mean_set_size |
|---|---|---|---|---|---|---|---|---|---|---|---|
| convnext_gray_d4 | plain | 5 | 0.827 +- 0.014 | 0.942 +- 0.005 | 0.901 +- 0.014 | 0.253 +- 0.047 | 0.047 +- 0.014 | 0.760 +- 0.024 | 0.128 +- 0.019 | 0.899 +- 0.024 | 1.160 +- 0.070 |
| convnext_gray_d4 | sym | 5 | 0.843 +- 0.026 | 0.955 +- 0.008 | 0.921 +- 0.015 | 0.235 +- 0.058 | 0.071 +- 0.010 | 1.000 +- 0.000 | 0.079 +- 0.008 | 0.911 +- 0.028 | 1.161 +- 0.055 |
| convnext_gray_none | plain | 5 | 0.829 +- 0.039 | 0.942 +- 0.016 | 0.898 +- 0.027 | 0.255 +- 0.083 | 0.046 +- 0.014 | 0.321 +- 0.054 | 0.296 +- 0.038 | 0.893 +- 0.033 | 1.139 +- 0.063 |
| convnext_gray_none | sym | 5 | 0.783 +- 0.049 | 0.924 +- 0.022 | 0.857 +- 0.049 | 0.383 +- 0.126 | 0.067 +- 0.022 | 1.000 +- 0.000 | 0.105 +- 0.015 | 0.889 +- 0.026 | 1.245 +- 0.077 |
| convnext_phys_d4 | plain | 5 | 0.849 +- 0.030 | 0.956 +- 0.017 | 0.926 +- 0.032 | 0.216 +- 0.125 | 0.050 +- 0.015 | 0.757 +- 0.056 | 0.120 +- 0.015 | 0.899 +- 0.008 | 1.110 +- 0.065 |
| convnext_phys_d4 | sym | 5 | 0.869 +- 0.034 | 0.965 +- 0.017 | 0.940 +- 0.031 | 0.163 +- 0.115 | 0.064 +- 0.010 | 1.000 +- 0.000 | 0.062 +- 0.011 | 0.908 +- 0.015 | 1.087 +- 0.065 |
| convnext_phys_full | plain | 5 | 0.815 +- 0.021 | 0.936 +- 0.012 | 0.887 +- 0.020 | 0.285 +- 0.053 | 0.058 +- 0.013 | 0.805 +- 0.018 | 0.088 +- 0.010 | 0.916 +- 0.029 | 1.257 +- 0.084 |
| convnext_phys_full | sym | 5 | 0.823 +- 0.029 | 0.944 +- 0.011 | 0.900 +- 0.020 | 0.251 +- 0.081 | 0.071 +- 0.009 | 1.000 +- 0.000 | 0.036 +- 0.004 | 0.927 +- 0.016 | 1.239 +- 0.031 |
| resnet18_d4 | plain | 5 | 0.811 +- 0.021 | 0.931 +- 0.011 | 0.876 +- 0.021 | 0.335 +- 0.104 | 0.058 +- 0.009 | 0.736 +- 0.033 | 0.144 +- 0.014 | 0.901 +- 0.038 | 1.251 +- 0.074 |
| resnet18_d4 | sym | 5 | 0.810 +- 0.023 | 0.939 +- 0.010 | 0.888 +- 0.021 | 0.302 +- 0.079 | 0.077 +- 0.013 | 1.000 +- 0.000 | 0.081 +- 0.014 | 0.907 +- 0.038 | 1.212 +- 0.078 |
| resnet18_full | plain | 5 | 0.765 +- 0.022 | 0.901 +- 0.008 | 0.831 +- 0.019 | 0.459 +- 0.042 | 0.062 +- 0.005 | 0.759 +- 0.026 | 0.111 +- 0.022 | 0.902 +- 0.025 | 1.391 +- 0.080 |
| resnet18_full | sym | 5 | 0.771 +- 0.020 | 0.910 +- 0.007 | 0.842 +- 0.015 | 0.436 +- 0.036 | 0.082 +- 0.010 | 1.000 +- 0.000 | 0.052 +- 0.012 | 0.919 +- 0.014 | 1.405 +- 0.073 |
| resnet18_phys_d4 | plain | 5 | 0.793 +- 0.020 | 0.925 +- 0.009 | 0.868 +- 0.019 | 0.323 +- 0.074 | 0.063 +- 0.008 | 0.719 +- 0.041 | 0.161 +- 0.024 | 0.913 +- 0.023 | 1.300 +- 0.055 |
| resnet18_phys_d4 | sym | 5 | 0.816 +- 0.019 | 0.936 +- 0.010 | 0.883 +- 0.020 | 0.302 +- 0.062 | 0.079 +- 0.019 | 1.000 +- 0.000 | 0.073 +- 0.012 | 0.921 +- 0.017 | 1.289 +- 0.050 |
| resnet18_phys_full | plain | 5 | 0.757 +- 0.024 | 0.902 +- 0.007 | 0.830 +- 0.015 | 0.505 +- 0.058 | 0.063 +- 0.021 | 0.728 +- 0.020 | 0.114 +- 0.010 | 0.915 +- 0.028 | 1.481 +- 0.084 |
| resnet18_phys_full | sym | 5 | 0.771 +- 0.018 | 0.909 +- 0.009 | 0.838 +- 0.018 | 0.444 +- 0.047 | 0.090 +- 0.013 | 1.000 +- 0.000 | 0.043 +- 0.006 | 0.914 +- 0.018 | 1.417 +- 0.071 |
| v1_baseline | plain | 5 | 0.843 +- 0.014 | 0.948 +- 0.007 | 0.905 +- 0.014 | 0.255 +- 0.022 | 0.043 +- 0.010 | 0.236 +- 0.028 | 0.478 +- 0.036 | 0.897 +- 0.036 | 1.135 +- 0.066 |
| v1_baseline | sym | 5 | 0.464 +- 0.044 | 0.902 +- 0.005 | 0.798 +- 0.024 | 0.580 +- 0.065 | 0.241 +- 0.063 | 1.000 +- 0.000 | 0.122 +- 0.039 | 0.903 +- 0.013 | 1.775 +- 0.049 |

## Statements generated from the data

- Baseline (v1_baseline, plain): out-of-fold macro AUC 0.948 (95% CI 0.939-0.956), accuracy 0.843 on 1500 images.
- Best configuration by out-of-fold macro AUC: convnext_phys_d4 (sym): 0.965 (95% CI 0.959-0.972), accuracy 0.869. Uncorrected paired McNemar p = 0.0163 vs the baseline (138 images only the best gets right, 100 only the baseline). This p-value is NOT adjusted for picking the best of 18 configuration/mode variants, so do not call the difference statistically significant; see the Holm-adjusted comparison table for the corrected value.
- convnext_gray_d4: rotation-consistency (D4) 0.760 plain -> 1.000 symmetrised; orientation-sensitivity index 0.128 -> 0.079; accuracy 0.827 -> 0.843.
- convnext_gray_none: rotation-consistency (D4) 0.321 plain -> 1.000 symmetrised; orientation-sensitivity index 0.296 -> 0.105; accuracy 0.829 -> 0.783.
- convnext_phys_d4: rotation-consistency (D4) 0.757 plain -> 1.000 symmetrised; orientation-sensitivity index 0.120 -> 0.062; accuracy 0.849 -> 0.869.
- convnext_phys_full: rotation-consistency (D4) 0.805 plain -> 1.000 symmetrised; orientation-sensitivity index 0.088 -> 0.036; accuracy 0.815 -> 0.823.
- resnet18_d4: rotation-consistency (D4) 0.736 plain -> 1.000 symmetrised; orientation-sensitivity index 0.144 -> 0.081; accuracy 0.811 -> 0.810.
- resnet18_full: rotation-consistency (D4) 0.759 plain -> 1.000 symmetrised; orientation-sensitivity index 0.111 -> 0.052; accuracy 0.765 -> 0.771.
- resnet18_phys_d4: rotation-consistency (D4) 0.719 plain -> 1.000 symmetrised; orientation-sensitivity index 0.161 -> 0.073; accuracy 0.793 -> 0.816.
- resnet18_phys_full: rotation-consistency (D4) 0.728 plain -> 1.000 symmetrised; orientation-sensitivity index 0.114 -> 0.043; accuracy 0.757 -> 0.771.
- v1_baseline: rotation-consistency (D4) 0.236 plain -> 1.000 symmetrised; orientation-sensitivity index 0.478 -> 0.122; accuracy 0.843 -> 0.464.
- Conformal prediction (alpha = 0.10) for convnext_phys_d4 (sym): coverage 0.908, mean set size 1.09.
- Architecture alone: ConvNeXt-T vs ResNet-18, no augmentation, upright inference: accuracy diff -0.015 (95% CI -0.035 to +0.004), macro-AUC diff -0.006 (95% CI -0.015 to +0.003); 99 vs 121 images only one gets right; accuracy difference not established (Holm p = 0.470); AUC-difference CI includes 0.
- D4 augmentation + symmetrised inference vs none (ConvNeXt, gray channels): accuracy diff +0.016 (95% CI -0.005 to +0.035), macro-AUC diff +0.013 (95% CI +0.004 to +0.022); 126 vs 104 images only one gets right; accuracy difference not established (Holm p = 0.470); AUC-difference CI excludes 0 (not multiplicity-adjusted).
- Physics channels vs gray channels (ConvNeXt, D4 aug, symmetrised): accuracy diff +0.025 (95% CI +0.009 to +0.041), macro-AUC diff +0.012 (95% CI +0.006 to +0.017); 96 vs 58 images only one gets right; accuracy difference supported (Holm p = 0.016); AUC-difference CI excludes 0 (not multiplicity-adjusted).
- Physics channels vs gray channels (ResNet-18, D4 aug, symmetrised): accuracy diff +0.006 (95% CI -0.009 to +0.020), macro-AUC diff -0.004 (95% CI -0.009 to +0.001); 73 vs 64 images only one gets right; accuracy difference not established (Holm p = 0.494); AUC-difference CI includes 0.
- Symmetrised vs plain inference (same trained models): accuracy diff +0.019 (95% CI +0.007 to +0.033), macro-AUC diff +0.009 (95% CI +0.006 to +0.013); 69 vs 40 images only one gets right; accuracy difference supported (Holm p = 0.035); AUC-difference CI excludes 0 (not multiplicity-adjusted).
- Best configuration vs baseline: accuracy diff +0.025 (95% CI +0.006 to +0.046), macro-AUC diff +0.018 (95% CI +0.010 to +0.027); 138 vs 100 images only one gets right; accuracy difference not established (Holm p = 0.065); AUC-difference CI excludes 0 (not multiplicity-adjusted).

## Figures

![orientation](orientation_curves.png)

![accuracy vs angle](accuracy_vs_angle.png)

![auc](auc_ci.png)

![cm](confusion_best.png)

## Caveats

- The best configuration was selected on the same cross-validation, so its score is slightly optimistic; confirm on fresh data.
- Folds share the same images across configs, so comparisons are paired; differences of a few images are within noise.
- Simulated data. Do not describe these results as real-sky performance.