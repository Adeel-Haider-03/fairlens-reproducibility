# Calibrated equalized odds versus threshold optimization

Experiment A contrast C6 compares calibrated equalized odds (CEO) with threshold optimization (TO). Within each training seed, both postprocessors used the same fitted parent's validation scores. Their decisions are compared on the same held-out observations from split `s0` at prediction seed 3000. B and RW denote baseline and reweighted models, LR is logistic regression, RF is a random forest, NN is the neural-network control, and ADB is adversarial debiasing.

Each difference is CEO minus TO, in percentage points. Positive balanced accuracy favors CEO. A positive equalized-odds gap means TO had the smaller gap. Brackets give pointwise 95% combined bootstrap intervals from resampling paired seeds and a shared set of test observations. Rows marked valid-only summarize the seeds where both postprocessors produced predictions.

Each comparison links to fixed-test intervals, secondary endpoints, the shared parent records and failure counts for both arms. TO returns favorable-decision probabilities, so paired Brier-score differences are undefined.

## German Credit

200 held-out observations. Of 360 attempted postprocessor fits, 32 failed. Blocked postprocessor prediction requests at seed 3000 totaled 32.

| Comparison | Matched seeds | Balanced accuracy Δ (pp) | Equalized-odds gap Δ (pp) |
| --- | ---: | ---: | ---: |
| [CEO(B-LR) − TO(B-LR)](german-a-c6-b-lr.md) | 30 / 30 | -1.43 [-7.14, +4.17] | +11.93 [-25.25, +40.91] |
| [CEO(RW-LR) − TO(RW-LR)](german-a-c6-rw-lr.md) | 30 / 30 | -0.12 [-5.71, +5.36] | -5.11 [-24.66, +20.45] |
| [CEO(B-RF) − TO(B-RF)](german-a-c6-b-rf.md) | 13 / 30 (valid-only) | -4.99 [-10.76, +0.83] | +36.73 [-0.26, +55.50] |
| [CEO(RW-RF) − TO(RW-RF)](german-a-c6-rw-rf.md) | 16 / 30 (valid-only) | -5.02 [-10.66, +0.63] | +38.17 [+1.08, +56.05] |
| [CEO(NN) − TO(NN)](german-a-c6-nn.md) | 30 / 30 | +0.22 [-4.49, +4.78] | +2.89 [-25.23, +34.04] |
| [CEO(ADB) − TO(ADB)](german-a-c6-adb.md) | 29 / 30 (valid-only) | -0.24 [-4.47, +3.82] | +11.97 [-9.75, +32.65] |

## COMPAS

1,443 held-out observations. Of 360 attempted postprocessor fits, 0 failed. Blocked postprocessor prediction requests at seed 3000 totaled 0.

| Comparison | Matched seeds | Balanced accuracy Δ (pp) | Equalized-odds gap Δ (pp) |
| --- | ---: | ---: | ---: |
| [CEO(B-LR) − TO(B-LR)](compas-a-c6-b-lr.md) | 30 / 30 | +0.96 [-0.51, +2.43] | +25.98 [+15.87, +30.93] |
| [CEO(RW-LR) − TO(RW-LR)](compas-a-c6-rw-lr.md) | 30 / 30 | -0.07 [-1.18, +1.03] | +1.29 [-3.91, +6.52] |
| [CEO(B-RF) − TO(B-RF)](compas-a-c6-b-rf.md) | 30 / 30 | +1.12 [-0.25, +2.49] | +11.01 [+0.21, +15.83] |
| [CEO(RW-RF) − TO(RW-RF)](compas-a-c6-rw-rf.md) | 30 / 30 | +1.86 [+0.39, +3.39] | +4.68 [-4.58, +10.08] |
| [CEO(NN) − TO(NN)](compas-a-c6-nn.md) | 30 / 30 | +1.13 [-0.22, +2.51] | +23.71 [+14.10, +29.46] |
| [CEO(ADB) − TO(ADB)](compas-a-c6-adb.md) | 30 / 30 | -0.54 [-2.36, +1.13] | +27.18 [+18.04, +33.22] |

## Taiwan Credit

6,000 held-out observations. Of 360 attempted postprocessor fits, 0 failed. Blocked postprocessor prediction requests at seed 3000 totaled 0.

| Comparison | Matched seeds | Balanced accuracy Δ (pp) | Equalized-odds gap Δ (pp) |
| --- | ---: | ---: | ---: |
| [CEO(B-LR) − TO(B-LR)](taiwan-a-c6-b-lr.md) | 30 / 30 | -7.93 [-9.06, -6.84] | +14.36 [+5.73, +18.40] |
| [CEO(RW-LR) − TO(RW-LR)](taiwan-a-c6-rw-lr.md) | 30 / 30 | -7.35 [-8.51, -6.26] | +4.95 [-3.40, +8.54] |
| [CEO(B-RF) − TO(B-RF)](taiwan-a-c6-b-rf.md) | 30 / 30 | -2.72 [-3.52, -1.95] | +14.72 [+5.80, +17.75] |
| [CEO(RW-RF) − TO(RW-RF)](taiwan-a-c6-rw-rf.md) | 30 / 30 | -3.22 [-4.01, -2.44] | +14.10 [+5.05, +17.11] |
| [CEO(NN) − TO(NN)](taiwan-a-c6-nn.md) | 30 / 30 | -2.70 [-3.53, -1.86] | +12.64 [+3.35, +16.63] |
| [CEO(ADB) − TO(ADB)](taiwan-a-c6-adb.md) | 30 / 30 | -2.38 [-3.26, -1.51] | +12.84 [+5.05, +16.65] |

## Adult Census

9,769 held-out observations. The combined view resamples 9,758 entities, keeping identical records together. Of 360 attempted postprocessor fits, 0 failed. Blocked postprocessor prediction requests at seed 3000 totaled 0.

| Comparison | Matched seeds | Balanced accuracy Δ (pp) | Equalized-odds gap Δ (pp) |
| --- | ---: | ---: | ---: |
| [CEO(B-LR) − TO(B-LR)](adult-a-c6-b-lr.md) | 30 / 30 | -1.47 [-1.83, -1.11] | +44.03 [+34.54, +47.69] |
| [CEO(RW-LR) − TO(RW-LR)](adult-a-c6-rw-lr.md) | 30 / 30 | -2.67 [-3.23, -2.12] | +33.17 [+22.96, +37.73] |
| [CEO(B-RF) − TO(B-RF)](adult-a-c6-b-rf.md) | 30 / 30 | +0.39 [-0.16, +0.96] | +39.62 [+29.98, +44.43] |
| [CEO(RW-RF) − TO(RW-RF)](adult-a-c6-rw-rf.md) | 30 / 30 | +0.66 [+0.10, +1.27] | +39.79 [+30.32, +44.35] |
| [CEO(NN) − TO(NN)](adult-a-c6-nn.md) | 30 / 30 | +0.09 [-0.45, +0.66] | +40.22 [+30.37, +46.02] |
| [CEO(ADB) − TO(ADB)](adult-a-c6-adb.md) | 30 / 30 | -1.18 [-1.79, -0.55] | +25.56 [+15.47, +31.40] |

Regenerate all 24 comparisons from the repository root.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --all-c6
```
