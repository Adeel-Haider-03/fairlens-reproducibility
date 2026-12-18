# Exponentiated Gradient versus baseline and reweighted classifiers

Experiment A contrast C4 compares the equalized-odds Exponentiated Gradient reduction (EG) with baseline (B) and reweighted (RW) classifiers in the same family. LR denotes logistic regression and RF denotes a random forest. All comparisons use split `s0` and prediction seed 3000. The EG forest and its comparator share a forest seed within each matched pair.

Differences are EG minus its comparator in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor EG. Brackets give pointwise 95% combined bootstrap intervals across paired training seeds and a common resample of the held-out observations. The linked tables give fixed-test results and the evidence for training-seed invariance. When both arms are invariant, the fixed-test difference is a single conditional value.

EG scores give the probability of a favorable decision. The Brier-score endpoint requires outcome probabilities, so its EG comparisons are undefined.

## German Credit

200 held-out observations.

| Comparison | Matched seeds | Balanced accuracy Δ (pp) | Equalized-odds gap Δ (pp) |
| --- | ---: | ---: | ---: |
| [EG-LR − B-LR](german-a-c4-eg-lr-b.md) | 30 / 30 | -2.26 [-6.90, +2.26] | +4.55 [-22.04, +22.73] |
| [EG-LR − RW-LR](german-a-c4-eg-lr-rw.md) | 30 / 30 | -1.43 [-5.83, +3.10] | +0.00 [-15.34, +16.28] |
| [EG-RF − B-RF](german-a-c4-eg-rf-b.md) | 30 / 30 | +0.29 [-0.35, +1.03] | -0.64 [-2.69, +2.25] |
| [EG-RF − RW-RF](german-a-c4-eg-rf-rw.md) | 30 / 30 | +0.07 [-1.22, +1.45] | +0.91 [-3.17, +6.00] |

## COMPAS

1,443 held-out observations.

| Comparison | Matched seeds | Balanced accuracy Δ (pp) | Equalized-odds gap Δ (pp) |
| --- | ---: | ---: | ---: |
| [EG-LR − B-LR](compas-a-c4-eg-lr-b.md) | 30 / 30 | -2.83 [-4.94, -0.65] | -14.01 [-22.14, -3.29] |
| [EG-LR − RW-LR](compas-a-c4-eg-lr-rw.md) | 30 / 30 | -0.98 [-2.80, +0.86] | -1.35 [-6.40, +3.74] |
| [EG-RF − B-RF](compas-a-c4-eg-rf-b.md) | 30 / 30 | +0.14 [-0.37, +0.69] | -2.40 [-4.15, +2.04] |
| [EG-RF − RW-RF](compas-a-c4-eg-rf-rw.md) | 30 / 30 | -0.04 [-0.40, +0.33] | +1.64 [-1.70, +2.75] |

## Taiwan Credit

6,000 held-out observations.

| Comparison | Matched seeds | Balanced accuracy Δ (pp) | Equalized-odds gap Δ (pp) |
| --- | ---: | ---: | ---: |
| [EG-LR − B-LR](taiwan-a-c4-eg-lr-b.md) | 30 / 30 | -0.14 [-0.43, +0.14] | -2.23 [-3.32, +1.03] |
| [EG-LR − RW-LR](taiwan-a-c4-eg-lr-rw.md) | 30 / 30 | +0.23 [-0.15, +0.61] | +0.15 [-4.47, +4.79] |
| [EG-RF − B-RF](taiwan-a-c4-eg-rf-b.md) | 30 / 30 | +0.38 [+0.22, +0.56] | -0.11 [-0.63, +0.50] |
| [EG-RF − RW-RF](taiwan-a-c4-eg-rf-rw.md) | 30 / 30 | +0.35 [+0.15, +0.56] | +0.22 [-0.50, +0.92] |

## Adult Census

9,769 held-out observations. The combined view resamples 9,758 entities, keeping identical records together.

| Comparison | Matched seeds | Balanced accuracy Δ (pp) | Equalized-odds gap Δ (pp) |
| --- | ---: | ---: | ---: |
| [EG-LR − B-LR](adult-a-c4-eg-lr-b.md) | 30 / 30 | -0.60 [-0.88, -0.32] | -4.80 [-7.39, -2.61] |
| [EG-LR − RW-LR](adult-a-c4-eg-lr-rw.md) | 30 / 30 | -0.37 [-0.73, -0.01] | +8.84 [-2.15, +12.79] |
| [EG-RF − B-RF](adult-a-c4-eg-rf-b.md) | 30 / 30 | -0.24 [-0.37, -0.11] | -0.03 [-0.67, +0.69] |
| [EG-RF − RW-RF](adult-a-c4-eg-rf-rw.md) | 30 / 30 | -0.21 [-0.36, -0.07] | +0.25 [-0.62, +1.17] |

Regenerate all 16 comparisons from the repository root.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --all-c4
```
