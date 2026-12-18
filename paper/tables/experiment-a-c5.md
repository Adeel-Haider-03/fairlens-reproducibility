# Postprocessing versus the fitted parent

Experiment A contrast C5 measures how predictions changed after calibrated equalized odds (CEO) or threshold optimization (TO). Each postprocessor was fitted on its parent's validation scores. Each comparison uses that same fitted parent's held-out predictions on split `s0`, at prediction seed 3000. B and RW denote baseline and reweighted models, LR is logistic regression, RF is a random forest, NN is the neural-network control, and ADB is adversarial debiasing.

Differences are postprocessor minus parent in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor postprocessing. Brackets show pointwise 95% combined bootstrap intervals using paired training seeds and a shared test resample. A valid-only row uses the seeds for which both methods produced predictions. Each link includes the fixed-test results, secondary endpoints and counts by stage.

CEO returns sampled outcome scores. TO returns probabilities of a favorable decision, so its Brier-score differences are undefined.

## German Credit

200 held-out observations. Of 360 attempted postprocessor fits, 32 failed. Blocked postprocessor prediction requests at seed 3000 totaled 32.

| Comparison | Matched seeds | Balanced accuracy Δ (pp) | Equalized-odds gap Δ (pp) |
| --- | ---: | ---: | ---: |
| [CEO(B-LR) − B-LR](german-a-c5-ceo-b-lr.md) | 30 / 30 | -4.29 [-9.29, +0.36] | +20.45 [-11.89, +29.55] |
| [TO(B-LR) − B-LR](german-a-c5-to-b-lr.md) | 30 / 30 | -2.86 [-6.07, -0.12] | +8.52 [-21.51, +25.00] |
| [CEO(RW-LR) − RW-LR](german-a-c5-ceo-rw-lr.md) | 30 / 30 | -2.98 [-7.50, +1.19] | -3.41 [-22.69, +19.97] |
| [TO(RW-LR) − RW-LR](german-a-c5-to-rw-lr.md) | 30 / 30 | -2.86 [-6.31, +0.00] | +1.70 [-9.94, +18.81] |
| [CEO(B-RF) − B-RF](german-a-c5-ceo-b-rf.md) | 13 / 30 (valid-only) | -6.77 [-11.75, -1.94] | +28.50 [+14.42, +38.81] |
| [TO(B-RF) − B-RF](german-a-c5-to-b-rf.md) | 30 / 30 | -1.86 [-4.85, +1.16] | -10.60 [-27.69, +18.50] |
| [CEO(RW-RF) − RW-RF](german-a-c5-ceo-rw-rf.md) | 16 / 30 (valid-only) | -7.05 [-11.96, -2.26] | +29.40 [+14.91, +39.88] |
| [TO(RW-RF) − RW-RF](german-a-c5-to-rw-rf.md) | 30 / 30 | -2.11 [-4.83, +0.64] | -10.18 [-27.48, +17.45] |
| [CEO(NN) − NN](german-a-c5-ceo-nn.md) | 30 / 30 | -3.25 [-7.04, +0.10] | +9.78 [-4.70, +18.44] |
| [TO(NN) − NN](german-a-c5-to-nn.md) | 30 / 30 | -3.48 [-6.64, -0.50] | +6.90 [-23.51, +25.70] |
| [CEO(ADB) − ADB](german-a-c5-ceo-adb.md) | 29 / 30 (valid-only) | -2.71 [-5.45, -0.38] | +6.23 [-2.90, +12.60] |
| [TO(ADB) − ADB](german-a-c5-to-adb.md) | 30 / 30 | -2.20 [-5.18, +0.84] | -8.25 [-27.18, +8.79] |

## COMPAS

1,443 held-out observations. Of 360 attempted postprocessor fits, 0 failed. Blocked postprocessor prediction requests at seed 3000 totaled 0.

| Comparison | Matched seeds | Balanced accuracy Δ (pp) | Equalized-odds gap Δ (pp) |
| --- | ---: | ---: | ---: |
| [CEO(B-LR) − B-LR](compas-a-c5-ceo-b-lr.md) | 30 / 30 | -0.79 [-1.60, -0.02] | +10.82 [+6.70, +15.46] |
| [TO(B-LR) − B-LR](compas-a-c5-to-b-lr.md) | 30 / 30 | -1.75 [-3.05, -0.46] | -15.15 [-19.23, -4.97] |
| [CEO(RW-LR) − RW-LR](compas-a-c5-ceo-rw-lr.md) | 30 / 30 | -0.05 [-0.62, +0.50] | +0.28 [-4.38, +5.67] |
| [TO(RW-LR) − RW-LR](compas-a-c5-to-rw-lr.md) | 30 / 30 | +0.02 [-0.95, +1.00] | -1.01 [-2.76, +1.89] |
| [CEO(B-RF) − B-RF](compas-a-c5-ceo-b-rf.md) | 30 / 30 | -0.09 [-0.70, +0.49] | +5.50 [+2.58, +8.51] |
| [TO(B-RF) − B-RF](compas-a-c5-to-b-rf.md) | 30 / 30 | -1.21 [-2.47, +0.04] | -5.52 [-9.83, +4.41] |
| [CEO(RW-RF) − RW-RF](compas-a-c5-ceo-rw-rf.md) | 30 / 30 | -0.01 [-0.47, +0.44] | +3.40 [-2.39, +5.22] |
| [TO(RW-RF) − RW-RF](compas-a-c5-to-rw-rf.md) | 30 / 30 | -1.87 [-3.35, -0.43] | -1.29 [-6.51, +3.87] |
| [CEO(NN) − NN](compas-a-c5-ceo-nn.md) | 30 / 30 | -0.48 [-1.10, +0.11] | +7.01 [+3.85, +10.55] |
| [TO(NN) − NN](compas-a-c5-to-nn.md) | 30 / 30 | -1.60 [-2.87, -0.34] | -16.70 [-22.15, -7.01] |
| [CEO(ADB) − ADB](compas-a-c5-ceo-adb.md) | 30 / 30 | -1.18 [-2.07, -0.41] | +9.09 [+4.53, +13.48] |
| [TO(ADB) − ADB](compas-a-c5-to-adb.md) | 30 / 30 | -0.64 [-1.97, +0.71] | -18.09 [-24.17, -8.93] |

## Taiwan Credit

6,000 held-out observations. Of 360 attempted postprocessor fits, 0 failed. Blocked postprocessor prediction requests at seed 3000 totaled 0.

| Comparison | Matched seeds | Balanced accuracy Δ (pp) | Equalized-odds gap Δ (pp) |
| --- | ---: | ---: | ---: |
| [CEO(B-LR) − B-LR](taiwan-a-c5-ceo-b-lr.md) | 30 / 30 | -2.99 [-3.67, -2.35] | +11.70 [+9.18, +13.83] |
| [TO(B-LR) − B-LR](taiwan-a-c5-to-b-lr.md) | 30 / 30 | +4.94 [+3.95, +5.96] | -2.66 [-7.00, +5.02] |
| [CEO(RW-LR) − RW-LR](taiwan-a-c5-ceo-rw-lr.md) | 30 / 30 | -2.09 [-2.65, -1.55] | +4.32 [-4.44, +8.91] |
| [TO(RW-LR) − RW-LR](taiwan-a-c5-to-rw-lr.md) | 30 / 30 | +5.26 [+4.23, +6.30] | -0.63 [-3.41, +3.26] |
| [CEO(B-RF) − B-RF](taiwan-a-c5-ceo-b-rf.md) | 30 / 30 | -3.23 [-3.91, -2.56] | +13.68 [+8.60, +15.53] |
| [TO(B-RF) − B-RF](taiwan-a-c5-to-b-rf.md) | 30 / 30 | -0.51 [-0.95, -0.07] | -1.05 [-3.53, +3.04] |
| [CEO(RW-RF) − RW-RF](taiwan-a-c5-ceo-rw-rf.md) | 30 / 30 | -3.16 [-3.85, -2.50] | +13.36 [+7.59, +15.21] |
| [TO(RW-RF) − RW-RF](taiwan-a-c5-to-rw-rf.md) | 30 / 30 | +0.05 [-0.37, +0.48] | -0.74 [-3.04, +2.81] |
| [CEO(NN) − NN](taiwan-a-c5-ceo-nn.md) | 30 / 30 | -3.24 [-3.94, -2.58] | +13.12 [+5.63, +15.05] |
| [TO(NN) − NN](taiwan-a-c5-to-nn.md) | 30 / 30 | -0.55 [-1.14, -0.01] | +0.48 [-2.83, +2.73] |
| [CEO(ADB) − ADB](taiwan-a-c5-ceo-adb.md) | 30 / 30 | -2.85 [-3.55, -2.20] | +10.61 [+4.92, +13.33] |
| [TO(ADB) − ADB](taiwan-a-c5-to-adb.md) | 30 / 30 | -0.48 [-1.03, +0.09] | -2.23 [-4.30, +0.71] |

## Adult Census

9,769 held-out observations. The combined view resamples 9,758 entities, keeping identical records together. Of 360 attempted postprocessor fits, 0 failed. Blocked postprocessor prediction requests at seed 3000 totaled 0.

| Comparison | Matched seeds | Balanced accuracy Δ (pp) | Equalized-odds gap Δ (pp) |
| --- | ---: | ---: | ---: |
| [CEO(B-LR) − B-LR](adult-a-c5-ceo-b-lr.md) | 30 / 30 | -1.15 [-1.44, -0.87] | +29.63 [+23.61, +35.65] |
| [TO(B-LR) − B-LR](adult-a-c5-to-b-lr.md) | 30 / 30 | +0.32 [+0.01, +0.62] | -14.40 [-18.61, -3.14] |
| [CEO(RW-LR) − RW-LR](adult-a-c5-ceo-rw-lr.md) | 30 / 30 | -1.28 [-1.58, -0.98] | +32.54 [+23.00, +36.83] |
| [TO(RW-LR) − RW-LR](adult-a-c5-to-rw-lr.md) | 30 / 30 | +1.39 [+0.89, +1.91] | -0.64 [-4.68, +4.31] |
| [CEO(B-RF) − B-RF](adult-a-c5-ceo-b-rf.md) | 30 / 30 | -1.32 [-1.61, -1.05] | +32.93 [+27.01, +38.21] |
| [TO(B-RF) − B-RF](adult-a-c5-to-b-rf.md) | 30 / 30 | -1.71 [-2.21, -1.25] | -6.69 [-11.33, +2.44] |
| [CEO(RW-RF) − RW-RF](adult-a-c5-ceo-rw-rf.md) | 30 / 30 | -1.33 [-1.62, -1.05] | +33.04 [+27.11, +38.18] |
| [TO(RW-RF) − RW-RF](adult-a-c5-to-rw-rf.md) | 30 / 30 | -1.99 [-2.52, -1.50] | -6.75 [-10.89, +1.99] |
| [CEO(NN) − NN](adult-a-c5-ceo-nn.md) | 30 / 30 | -1.25 [-1.53, -0.97] | +31.19 [+25.45, +36.95] |
| [TO(NN) − NN](adult-a-c5-to-nn.md) | 30 / 30 | -1.34 [-1.86, -0.84] | -9.03 [-15.75, +2.35] |
| [CEO(ADB) − ADB](adult-a-c5-ceo-adb.md) | 30 / 30 | -1.46 [-1.75, -1.17] | +16.83 [+6.37, +27.04] |
| [TO(ADB) − ADB](adult-a-c5-to-adb.md) | 30 / 30 | -0.28 [-0.83, +0.25] | -8.74 [-11.20, -1.43] |

Regenerate all 48 comparisons from the repository root.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --all-c5
```
