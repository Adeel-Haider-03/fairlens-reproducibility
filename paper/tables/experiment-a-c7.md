# Validation guard versus its candidate and fallback

The Experiment A guard can use calibrated equalized odds after adversarial debiasing (CEO(ADB)) or fall back to a reweighted random forest (RW-RF). It accepts the candidate when its validation accuracy reaches the majority-class rate, its balanced accuracy is at least 55%, its positive prediction rate is between 2% and 98% inclusive, and both validation groups meet the minimum size τ. At τ = 0 the three performance checks still apply.

The tables compare the selected predictions with each source on the same training seed and held-out observations from split `s0`, at prediction seed 3000. Differences are guard minus comparator, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor the guard. Brackets give pointwise 95% combined bootstrap intervals. Valid-only rows use the seeds where both the guard and its comparator produced predictions.

## Which model the guard selected

Each cell gives candidate selections / fallback selections for the same 30 training seeds. When the smaller validation group has fewer observations than τ, the support rule requires the fallback for every seed.

| Dataset | Smaller validation group | τ = 0 | τ = 25 | τ = 50 | τ = 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| German Credit | 38 | 25 / 5 | 25 / 5 | 0 / 30 | 0 / 30 |
| COMPAS | 491 | 29 / 1 | 29 / 1 | 29 / 1 | 29 / 1 |
| Taiwan Credit | 2377 | 30 / 0 | 30 / 0 | 30 / 0 | 30 / 0 |
| Adult Census | 1416 | 30 / 0 | 30 / 0 | 30 / 0 | 30 / 0 |

## German Credit

200 held-out observations. CEO(ADB) lacked a test prediction on 1 of 30 training seeds. The same source attempts are used at all four thresholds.

| Comparison | Matched seeds | Balanced accuracy Δ (pp) | Equalized-odds gap Δ (pp) |
| --- | ---: | ---: | ---: |
| [Guard[0] − CEO(ADB)](german-a-c7-guard-0-ceo.md) | 29 / 30 (valid-only) | -0.15 [-1.37, +0.90] | -5.07 [-13.11, +0.71] |
| [Guard[0] − RW-RF](german-a-c7-guard-0-rw-rf.md) | 30 / 30 | -4.81 [-9.01, -0.83] | +6.20 [-6.97, +18.92] |
| [Guard[25] − CEO(ADB)](german-a-c7-guard-25-ceo.md) | 29 / 30 (valid-only) | -0.15 [-1.37, +0.90] | -5.07 [-13.11, +0.71] |
| [Guard[25] − RW-RF](german-a-c7-guard-25-rw-rf.md) | 30 / 30 | -4.81 [-9.01, -0.83] | +6.20 [-6.97, +18.92] |
| [Guard[50] − CEO(ADB)](german-a-c7-guard-50-ceo.md) | 29 / 30 (valid-only) | +4.82 [+0.14, +9.56] | -11.49 [-27.38, +5.66] |
| [Guard[50] − RW-RF](german-a-c7-guard-50-rw-rf.md) | 30 / 30 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| [Guard[100] − CEO(ADB)](german-a-c7-guard-100-ceo.md) | 29 / 30 (valid-only) | +4.82 [+0.14, +9.56] | -11.49 [-27.38, +5.66] |
| [Guard[100] − RW-RF](german-a-c7-guard-100-rw-rf.md) | 30 / 30 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |

## COMPAS

1,443 held-out observations.

| Comparison | Matched seeds | Balanced accuracy Δ (pp) | Equalized-odds gap Δ (pp) |
| --- | ---: | ---: | ---: |
| [Guard[0] − CEO(ADB)](compas-a-c7-guard-0-ceo.md) | 30 / 30 | +0.46 [+0.00, +1.54] | -2.93 [-9.07, +0.00] |
| [Guard[0] − RW-RF](compas-a-c7-guard-0-rw-rf.md) | 30 / 30 | +2.09 [-0.15, +4.42] | +25.20 [+16.29, +31.21] |
| [Guard[25] − CEO(ADB)](compas-a-c7-guard-25-ceo.md) | 30 / 30 | +0.46 [+0.00, +1.54] | -2.93 [-9.07, +0.00] |
| [Guard[25] − RW-RF](compas-a-c7-guard-25-rw-rf.md) | 30 / 30 | +2.09 [-0.15, +4.42] | +25.20 [+16.29, +31.21] |
| [Guard[50] − CEO(ADB)](compas-a-c7-guard-50-ceo.md) | 30 / 30 | +0.46 [+0.00, +1.54] | -2.93 [-9.07, +0.00] |
| [Guard[50] − RW-RF](compas-a-c7-guard-50-rw-rf.md) | 30 / 30 | +2.09 [-0.15, +4.42] | +25.20 [+16.29, +31.21] |
| [Guard[100] − CEO(ADB)](compas-a-c7-guard-100-ceo.md) | 30 / 30 | +0.46 [+0.00, +1.54] | -2.93 [-9.07, +0.00] |
| [Guard[100] − RW-RF](compas-a-c7-guard-100-rw-rf.md) | 30 / 30 | +2.09 [-0.15, +4.42] | +25.20 [+16.29, +31.21] |

## Taiwan Credit

6,000 held-out observations.

| Comparison | Matched seeds | Balanced accuracy Δ (pp) | Equalized-odds gap Δ (pp) |
| --- | ---: | ---: | ---: |
| [Guard[0] − CEO(ADB)](taiwan-a-c7-guard-0-ceo.md) | 30 / 30 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| [Guard[0] − RW-RF](taiwan-a-c7-guard-0-rw-rf.md) | 30 / 30 | -3.13 [-4.08, -2.16] | +12.51 [+7.64, +15.25] |
| [Guard[25] − CEO(ADB)](taiwan-a-c7-guard-25-ceo.md) | 30 / 30 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| [Guard[25] − RW-RF](taiwan-a-c7-guard-25-rw-rf.md) | 30 / 30 | -3.13 [-4.08, -2.16] | +12.51 [+7.64, +15.25] |
| [Guard[50] − CEO(ADB)](taiwan-a-c7-guard-50-ceo.md) | 30 / 30 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| [Guard[50] − RW-RF](taiwan-a-c7-guard-50-rw-rf.md) | 30 / 30 | -3.13 [-4.08, -2.16] | +12.51 [+7.64, +15.25] |
| [Guard[100] − CEO(ADB)](taiwan-a-c7-guard-100-ceo.md) | 30 / 30 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| [Guard[100] − RW-RF](taiwan-a-c7-guard-100-rw-rf.md) | 30 / 30 | -3.13 [-4.08, -2.16] | +12.51 [+7.64, +15.25] |

## Adult Census

9,769 held-out observations. The combined view resamples 9,758 entities, keeping identical records together.

| Comparison | Matched seeds | Balanced accuracy Δ (pp) | Equalized-odds gap Δ (pp) |
| --- | ---: | ---: | ---: |
| [Guard[0] − CEO(ADB)](adult-a-c7-guard-0-ceo.md) | 30 / 30 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| [Guard[0] − RW-RF](adult-a-c7-guard-0-rw-rf.md) | 30 / 30 | -2.83 [-3.63, -2.02] | +19.28 [+11.91, +25.55] |
| [Guard[25] − CEO(ADB)](adult-a-c7-guard-25-ceo.md) | 30 / 30 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| [Guard[25] − RW-RF](adult-a-c7-guard-25-rw-rf.md) | 30 / 30 | -2.83 [-3.63, -2.02] | +19.28 [+11.91, +25.55] |
| [Guard[50] − CEO(ADB)](adult-a-c7-guard-50-ceo.md) | 30 / 30 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| [Guard[50] − RW-RF](adult-a-c7-guard-50-rw-rf.md) | 30 / 30 | -2.83 [-3.63, -2.02] | +19.28 [+11.91, +25.55] |
| [Guard[100] − CEO(ADB)](adult-a-c7-guard-100-ceo.md) | 30 / 30 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| [Guard[100] − RW-RF](adult-a-c7-guard-100-rw-rf.md) | 30 / 30 | -2.83 [-3.63, -2.02] | +19.28 [+11.91, +25.55] |

Regenerate all 32 comparisons from the repository root.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --all-c7
```
