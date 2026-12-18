# Reweighing versus baseline across four datasets

Experiment A compares each reweighted model with its baseline on split `s0`, at prediction seed 3000, across 30 planned training seeds. Each estimate is the mean paired difference in percentage points. Positive balanced accuracy and negative equalized-odds gap favor reweighing.

Brackets show pointwise 95% combined bootstrap intervals across paired seeds and a common resample of the held-out observations. Each model links to both the combined and fixed-test results, replicate counts and full-precision evidence. The fixed-test view holds the test observations constant.

## German Credit

200 held-out observations.

| Model | Matched seeds | Balanced accuracy Δ (pp) | Equalized-odds gap Δ (pp) |
| --- | ---: | ---: | ---: |
| [Logistic regression](german-a-c1-lr.md) | 30 / 30 | -0.83 [-3.81, +2.02] | +4.55 [-21.02, +21.02] |
| [Random forest](german-a-c1-rf.md) | 30 / 30 | +0.22 [-1.08, +1.54] | -1.55 [-5.75, +2.42] |
| [XGBoost](german-a-c1-xgboost.md) | 30 / 30 | +2.50 [-1.90, +7.26] | +7.03 [-16.18, +23.86] |
| [LightGBM](german-a-c1-lightgbm.md) | 30 / 30 | -0.48 [-5.60, +4.40] | -6.25 [-22.84, +9.09] |
| [TabNet](german-a-c1-tabnet.md) | 30 / 30 | +0.71 [-2.27, +3.80] | -2.55 [-8.04, +4.97] |

## COMPAS

1,443 held-out observations.

| Model | Matched seeds | Balanced accuracy Δ (pp) | Equalized-odds gap Δ (pp) |
| --- | ---: | ---: | ---: |
| [Logistic regression](compas-a-c1-lr.md) | 30 / 30 | -1.85 [-3.22, -0.45] | -12.66 [-19.15, -2.59] |
| [Random forest](compas-a-c1-rf.md) | 30 / 30 | +0.19 [-0.37, +0.74] | -4.04 [-5.53, +3.41] |
| [XGBoost](compas-a-c1-xgboost.md) | 30 / 30 | -0.78 [-2.11, +0.54] | -10.72 [-14.61, -1.88] |
| [LightGBM](compas-a-c1-lightgbm.md) | 30 / 30 | +0.08 [-1.20, +1.36] | -15.37 [-20.87, -0.93] |
| [TabNet](compas-a-c1-tabnet.md) | 30 / 30 | -0.03 [-0.70, +0.66] | -10.07 [-12.94, -6.25] |

## Taiwan Credit

6,000 held-out observations.

| Model | Matched seeds | Balanced accuracy Δ (pp) | Equalized-odds gap Δ (pp) |
| --- | ---: | ---: | ---: |
| [Logistic regression](taiwan-a-c1-lr.md) | 30 / 30 | -0.37 [-0.83, +0.10] | -2.38 [-7.19, +4.96] |
| [Random forest](taiwan-a-c1-rf.md) | 30 / 30 | +0.03 [-0.18, +0.24] | -0.33 [-1.01, +0.52] |
| [XGBoost](taiwan-a-c1-xgboost.md) | 30 / 30 | -0.70 [-1.57, +0.17] | +1.03 [-3.26, +4.25] |
| [LightGBM](taiwan-a-c1-lightgbm.md) | 30 / 30 | +0.39 [-0.11, +0.89] | -0.33 [-2.83, +2.69] |
| [TabNet](taiwan-a-c1-tabnet.md) | 30 / 30 | +0.01 [-0.39, +0.40] | -0.03 [-1.12, +1.22] |

## Adult Census

9,769 held-out observations. The combined view resamples 9,758 entities, keeping duplicate records together.

| Model | Matched seeds | Balanced accuracy Δ (pp) | Equalized-odds gap Δ (pp) |
| --- | ---: | ---: | ---: |
| [Logistic regression](adult-a-c1-lr.md) | 30 / 30 | -0.23 [-0.58, +0.14] | -13.64 [-17.54, -2.58] |
| [Random forest](adult-a-c1-rf.md) | 30 / 30 | -0.03 [-0.16, +0.11] | -0.28 [-1.12, +0.57] |
| [XGBoost](adult-a-c1-xgboost.md) | 30 / 30 | +0.45 [-0.03, +0.93] | -9.92 [-13.94, -0.09] |
| [LightGBM](adult-a-c1-lightgbm.md) | 30 / 30 | -0.45 [-0.85, -0.04] | -10.22 [-13.65, -0.27] |
| [TabNet](adult-a-c1-tabnet.md) | 30 / 30 | -0.71 [-1.59, +0.23] | -7.31 [-12.87, +2.23] |

Regenerate all comparisons in the reference environment from the repository root.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --all-c1
```
