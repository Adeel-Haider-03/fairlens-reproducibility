# Taiwan Credit · Experiment F

[T7 overview](experiment-f.md) · [Sensitivity plot](../figures/experiment-f-sensitivity.png) · [All 80 endpoints](taiwan-f-endpoints.tsv) · [Event counts and exclusions](experiment-f-events.tsv) · [Full results and receipts](taiwan-f-ade85a943b69196c.json)

Adversarial debiasing (ADB) uses four adversary loss weights and two training durations. Each model has ten training seeds (1000–1009) on split s0, with prediction seed 3000, one-hot encoding and the protected attribute included. The neural control (NN) has the same epoch count with debiasing disabled. **The primary setting remains 50 epochs at weight 0.1.** The other seven settings measure sensitivity.

All settings use the same 6,000 test rows from 6,000 entities. The 50-epoch NN control, primary ADB and its two postprocessors share their ten assignments with Experiments A and C. These observations count once.

Differences are percentage points, first system minus second. Higher balanced accuracy (BA) and a smaller equalized-odds gap (EO gap) favor the first system. The gap is the larger absolute group difference in true-positive or false-positive rates. Brackets on means show pointwise 95% percentile intervals from 10,000 draws over training seeds (PCG64, seed 4000). Comparisons resample matched seeds together. These intervals condition on the same held-out rows and prediction seed. They do not cover variation across splits or provide simultaneous coverage across the grid.

Joint improvement means a narrower gap with no more than two points of BA loss. Recall loss means favorable-class recall fell by more than two points in either group. A seed can meet both criteria. Event counts use evaluable seeds. Percentages in brackets give pointwise 95% Wilson intervals. A dagger (†) marks partial coverage. A dash means no evaluable value.

Calibrated equalized odds (CEO) and threshold optimization (TO) use the same fitted ADB parent within a seed and setting. The tests use the validation-fitted postprocessors directly. Epoch and weight columns identify the ADB setting, including when it supplies a postprocessor's scores.

## Fit failures and blocked predictions

A strict CEO fit fails if a mixing probability is outside [0, 1]. Every failed fit here had a probability above one and blocked one prediction. The same failure affects CEO versus ADB and CEO versus TO. Each fit counts once. The evidence retains mixing rates and failure identities.

| System | Failed fits | Blocked predictions | Completed | Missing training seeds |
| --- | ---: | ---: | ---: | ---: |
| CEO(ADB-50-0.01) | 1/10 · 10.0% [1.8, 40.4] | 1 | 9 | 1003 |

## Adversarial debiasing versus the neural control at the same epoch count

| Epochs | Weight | Pairs | BA | EO gap | Joint improvement | Recall loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.01 | 10/10 | −0.24 [−0.51, +0.03] | +7.55 [+3.49, +12.03] | 3/10 · 30.0% [10.8, 60.3] | 2/10 · 20.0% [5.7, 51.0] |
| 50 | 0.1 | 10/10 | −0.15 [−0.32, +0.02] | +3.71 [+0.90, +6.93] | 1/10 · 10.0% [1.8, 40.4] | 1/10 · 10.0% [1.8, 40.4] |
| 50 | 0.5 | 10/10 | −0.03 [−0.17, +0.11] | +0.49 [−0.02, +1.01] | 4/10 · 40.0% [16.8, 68.7] | 0/10 · 0.0% [0.0, 27.8] |
| 50 | 1.0 | 10/10 | −0.03 [−0.20, +0.14] | +0.61 [−0.13, +1.47] | 5/10 · 50.0% [23.7, 76.3] | 0/10 · 0.0% [0.0, 27.8] |
| 150 | 0.01 | 10/10 | −0.09 [−0.26, +0.08] | +4.02 [+1.05, +7.46] | 2/10 · 20.0% [5.7, 51.0] | 1/10 · 10.0% [1.8, 40.4] |
| 150 | 0.1 | 10/10 | +0.00395 [−0.23, +0.27] | +3.25 [+1.46, +5.12] | 2/10 · 20.0% [5.7, 51.0] | 0/10 · 0.0% [0.0, 27.8] |
| 150 | 0.5 | 10/10 | +0.04 [−0.09, +0.20] | +0.43 [−0.15, +1.12] | 5/10 · 50.0% [23.7, 76.3] | 0/10 · 0.0% [0.0, 27.8] |
| 150 | 1.0 | 10/10 | −0.04 [−0.25, +0.18] | −0.03 [−0.49, +0.51] | 6/10 · 60.0% [31.3, 83.2] | 0/10 · 0.0% [0.0, 27.8] |

## Alternative adversarial settings versus the primary setting

The second system always uses 50 epochs and weight 0.1. Where both factors change, the comparison measures their combined change.

| Epochs | Weight | Pairs | BA | EO gap | Joint improvement | Recall loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.01 | 10/10 | −0.08 [−0.32, +0.17] | +3.84 [−1.46, +9.04] | 4/10 · 40.0% [16.8, 68.7] | 2/10 · 20.0% [5.7, 51.0] |
| 50 | 0.5 | 10/10 | +0.13 [−0.02, +0.27] | −3.22 [−6.50, −0.31] | 7/10 · 70.0% [39.7, 89.2] | 0/10 · 0.0% [0.0, 27.8] |
| 50 | 1.0 | 10/10 | +0.12 [−0.06, +0.31] | −3.10 [−6.54, −0.01] | 6/10 · 60.0% [31.3, 83.2] | 0/10 · 0.0% [0.0, 27.8] |
| 150 | 0.01 | 10/10 | −0.22 [−0.55, +0.11] | +0.50 [−3.34, +4.93] | 5/10 · 50.0% [23.7, 76.3] | 3/10 · 30.0% [10.8, 60.3] |
| 150 | 0.1 | 10/10 | −0.12 [−0.60, +0.39] | −0.27 [−4.53, +3.58] | 4/10 · 40.0% [16.8, 68.7] | 1/10 · 10.0% [1.8, 40.4] |
| 150 | 0.5 | 10/10 | −0.08 [−0.44, +0.31] | −3.09 [−6.36, −0.24] | 7/10 · 70.0% [39.7, 89.2] | 1/10 · 10.0% [1.8, 40.4] |
| 150 | 1.0 | 10/10 | −0.16 [−0.57, +0.26] | −3.55 [−6.86, −0.56] | 7/10 · 70.0% [39.7, 89.2] | 1/10 · 10.0% [1.8, 40.4] |

## Calibrated equalized odds versus its own adversarial parent

| Epochs | Weight | Pairs | BA | EO gap | Joint improvement | Recall loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.01 | 9/10 | −3.57 [−4.49, −2.57] † | +13.24 [+8.37, +17.77] † | 1/9 · 11.1% [2.0, 43.5]† | 0/9 · 0.0% [0.0, 29.9]† |
| 50 | 0.1 | 10/10 | −2.76 [−3.62, −1.90] | +10.47 [+6.54, +14.26] | 1/10 · 10.0% [1.8, 40.4] | 0/10 · 0.0% [0.0, 27.8] |
| 50 | 0.5 | 10/10 | −2.29 [−2.72, −1.85] | +6.78 [+3.90, +9.50] | 1/10 · 10.0% [1.8, 40.4] | 0/10 · 0.0% [0.0, 27.8] |
| 50 | 1.0 | 10/10 | −1.98 [−2.43, −1.52] | +5.16 [+2.56, +7.39] | 2/10 · 20.0% [5.7, 51.0] | 0/10 · 0.0% [0.0, 27.8] |
| 150 | 0.01 | 10/10 | −2.43 [−3.16, −1.76] | +8.57 [+5.38, +12.11] | 1/10 · 10.0% [1.8, 40.4] | 0/10 · 0.0% [0.0, 27.8] |
| 150 | 0.1 | 10/10 | −2.38 [−3.27, −1.54] | +7.83 [+3.26, +12.44] | 2/10 · 20.0% [5.7, 51.0] | 0/10 · 0.0% [0.0, 27.8] |
| 150 | 0.5 | 10/10 | −2.06 [−2.40, −1.66] | +6.19 [+3.16, +8.86] | 2/10 · 20.0% [5.7, 51.0] | 0/10 · 0.0% [0.0, 27.8] |
| 150 | 1.0 | 10/10 | −1.89 [−2.24, −1.55] | +5.74 [+3.24, +8.15] | 1/10 · 10.0% [1.8, 40.4] | 0/10 · 0.0% [0.0, 27.8] |

## Threshold optimization versus its own adversarial parent

| Epochs | Weight | Pairs | BA | EO gap | Joint improvement | Recall loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.01 | 10/10 | −0.43 [−1.53, +0.70] | −7.61 [−12.09, −3.43] | 6/10 · 60.0% [31.3, 83.2] | 4/10 · 40.0% [16.8, 68.7] |
| 50 | 0.1 | 10/10 | −1.43 [−2.14, −0.71] | −2.96 [−6.14, −0.11] | 5/10 · 50.0% [23.7, 76.3] | 0/10 · 0.0% [0.0, 27.8] |
| 50 | 0.5 | 10/10 | −1.34 [−2.11, −0.62] | −0.24 [−0.89, +0.47] | 4/10 · 40.0% [16.8, 68.7] | 0/10 · 0.0% [0.0, 27.8] |
| 50 | 1.0 | 10/10 | −0.96 [−1.96, −0.06] | +0.02 [−1.04, +1.00] | 2/10 · 20.0% [5.7, 51.0] | 0/10 · 0.0% [0.0, 27.8] |
| 150 | 0.01 | 10/10 | −0.66 [−1.66, +0.32] | −3.45 [−7.07, −0.31] | 5/10 · 50.0% [23.7, 76.3] | 3/10 · 30.0% [10.8, 60.3] |
| 150 | 0.1 | 10/10 | −0.63 [−1.65, +0.48] | −2.64 [−4.51, −0.77] | 7/10 · 70.0% [39.7, 89.2] | 3/10 · 30.0% [10.8, 60.3] |
| 150 | 0.5 | 10/10 | −1.38 [−2.41, −0.62] | +0.16 [−0.63, +0.93] | 4/10 · 40.0% [16.8, 68.7] | 0/10 · 0.0% [0.0, 27.8] |
| 150 | 1.0 | 10/10 | −1.32 [−2.07, −0.57] | +0.14 [−0.59, +0.87] | 2/10 · 20.0% [5.7, 51.0] | 0/10 · 0.0% [0.0, 27.8] |

## Calibrated equalized odds versus threshold optimization on the same parent

| Epochs | Weight | Pairs | BA | EO gap | Joint improvement | Recall loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.01 | 9/10 | −3.24 [−5.09, −1.28] † | +19.31 [+12.37, +26.85] † | 0/9 · 0.0% [0.0, 29.9]† | 2/9 · 22.2% [6.3, 54.7]† |
| 50 | 0.1 | 10/10 | −1.32 [−2.46, −0.05] | +13.42 [+9.05, +18.07] | 0/10 · 0.0% [0.0, 27.8] | 3/10 · 30.0% [10.8, 60.3] |
| 50 | 0.5 | 10/10 | −0.96 [−1.79, −0.16] | +7.02 [+4.33, +9.62] | 1/10 · 10.0% [1.8, 40.4] | 1/10 · 10.0% [1.8, 40.4] |
| 50 | 1.0 | 10/10 | −1.01 [−1.69, −0.33] | +5.13 [+2.91, +7.25] | 1/10 · 10.0% [1.8, 40.4] | 1/10 · 10.0% [1.8, 40.4] |
| 150 | 0.01 | 10/10 | −1.78 [−3.34, −0.26] | +12.02 [+7.17, +17.58] | 0/10 · 0.0% [0.0, 27.8] | 3/10 · 30.0% [10.8, 60.3] |
| 150 | 0.1 | 10/10 | −1.75 [−3.34, −0.30] | +10.47 [+4.98, +16.07] | 1/10 · 10.0% [1.8, 40.4] | 1/10 · 10.0% [1.8, 40.4] |
| 150 | 0.5 | 10/10 | −0.69 [−1.44, +0.23] | +6.03 [+3.62, +8.13] | 1/10 · 10.0% [1.8, 40.4] | 1/10 · 10.0% [1.8, 40.4] |
| 150 | 1.0 | 10/10 | −0.57 [−1.33, +0.19] | +5.60 [+3.53, +7.83] | 0/10 · 0.0% [0.0, 27.8] | 0/10 · 0.0% [0.0, 27.8] |

## Individual systems

The two numbers after ADB denote epochs and adversary loss weight. The number after NN denotes epochs. Each mean and sample standard deviation (SD) uses that system’s own completed seeds. BA and EO gap are percentages and SDs are in percentage points. The distinct counts refer to complete vectors across the fixed test rows.

| System | Runs | BA | BA SD | EO gap | Gap SD | Distinct scores | Distinct decisions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NN-50 | 10/10 | 65.95 [65.64, 66.24] | 0.51 | 1.18 [1.01, 1.32] | 0.27 | 10 | 10 |
| NN-150 | 10/10 | 65.67 [65.45, 65.91] | 0.40 | 1.37 [1.09, 1.67] | 0.51 | 10 | 10 |
| ADB-50-0.01 | 10/10 | 65.71 [65.38, 65.98] | 0.52 | 8.72 [4.69, 13.20] | 7.29 | 10 | 10 |
| CEO(ADB-50-0.01) | 9/10 | 62.08 [61.01, 63.20] † | 1.78 | 20.38 [13.52, 27.80] † | 11.77 | 9 | 9 |
| TO(ADB-50-0.01) | 10/10 | 65.28 [64.20, 66.36] | 1.85 | 1.11 [0.85, 1.43] | 0.49 | 10 | 10 |
| ADB-50-0.1 | 10/10 | 65.79 [65.44, 66.15] | 0.61 | 4.89 [2.08, 8.09] | 5.24 | 10 | 10 |
| CEO(ADB-50-0.1) | 10/10 | 63.04 [62.25, 63.90] | 1.44 | 15.35 [10.82, 20.19] | 8.14 | 10 | 10 |
| TO(ADB-50-0.1) | 10/10 | 64.36 [63.66, 65.12] | 1.24 | 1.93 [1.43, 2.40] | 0.83 | 10 | 10 |
| ADB-50-0.5 | 10/10 | 65.92 [65.65, 66.18] | 0.45 | 1.66 [1.22, 2.14] | 0.78 | 10 | 10 |
| CEO(ADB-50-0.5) | 10/10 | 63.63 [63.28, 63.99] | 0.61 | 8.44 [5.95, 10.90] | 4.19 | 10 | 10 |
| TO(ADB-50-0.5) | 10/10 | 64.59 [63.90, 65.29] | 1.21 | 1.43 [0.96, 1.91] | 0.81 | 10 | 10 |
| ADB-50-1.0 | 10/10 | 65.92 [65.61, 66.23] | 0.53 | 1.79 [1.09, 2.58] | 1.28 | 10 | 10 |
| CEO(ADB-50-1.0) | 10/10 | 63.94 [63.65, 64.25] | 0.51 | 6.94 [4.95, 8.76] | 3.29 | 10 | 10 |
| TO(ADB-50-1.0) | 10/10 | 64.95 [64.18, 65.69] | 1.29 | 1.81 [1.21, 2.46] | 1.06 | 10 | 10 |
| ADB-150-0.01 | 10/10 | 65.58 [65.37, 65.81] | 0.37 | 5.39 [2.30, 8.87] | 5.46 | 10 | 10 |
| CEO(ADB-150-0.01) | 10/10 | 63.15 [62.54, 63.70] | 0.99 | 13.96 [9.15, 19.25] | 8.54 | 10 | 10 |
| TO(ADB-150-0.01) | 10/10 | 64.92 [63.85, 65.98] | 1.81 | 1.94 [1.29, 2.55] | 1.09 | 10 | 10 |
| ADB-150-0.1 | 10/10 | 65.68 [65.45, 65.94] | 0.42 | 4.62 [3.02, 6.33] | 2.82 | 10 | 10 |
| CEO(ADB-150-0.1) | 10/10 | 63.29 [62.55, 64.00] | 1.25 | 12.45 [7.26, 17.87] | 9.13 | 10 | 10 |
| TO(ADB-150-0.1) | 10/10 | 65.05 [64.02, 66.14] | 1.79 | 1.98 [1.33, 2.70] | 1.18 | 10 | 10 |
| ADB-150-0.5 | 10/10 | 65.71 [65.51, 65.92] | 0.35 | 1.79 [1.33, 2.30] | 0.83 | 10 | 10 |
| CEO(ADB-150-0.5) | 10/10 | 63.65 [63.32, 64.05] | 0.63 | 7.98 [5.38, 10.35] | 4.26 | 10 | 10 |
| TO(ADB-150-0.5) | 10/10 | 64.34 [63.39, 65.08] | 1.46 | 1.96 [1.33, 2.62] | 1.11 | 10 | 10 |
| ADB-150-1.0 | 10/10 | 65.63 [65.38, 65.87] | 0.42 | 1.34 [0.92, 1.80] | 0.74 | 10 | 10 |
| CEO(ADB-150-1.0) | 10/10 | 63.74 [63.42, 64.06] | 0.55 | 7.08 [4.96, 9.25] | 3.67 | 10 | 10 |
| TO(ADB-150-1.0) | 10/10 | 64.31 [63.64, 64.96] | 1.15 | 1.48 [1.00, 1.99] | 0.85 | 10 | 10 |

## Constant and near-constant decisions

No completed prediction was constant or near constant. Both decisions occurred on at least 2% of test rows for every completed run.

## Reading the downloads

The [endpoint file](taiwan-f-endpoints.tsv) preserves every planned training seed in columns 1000–1009, on the original metric scale. Blank entries are unavailable. Excluded runs and undefined metrics have separate counts and reasons. Matched means use seeds with both metrics defined. A draw with an undefined metric is invalid. Partial draws permit only a labelled conditional interval. Log-DI requires positive selection rates throughout. TO scores describe decision probabilities, so its outcome Brier scores are undefined.

The [event file](experiment-f-events.tsv) includes zero-event intervals and the affected groups for recall losses. Fit failure rates use attempted fits. Blocked predictions never count as independent prediction failures.

## Reproduction

Run from the repository root in the reference environment on laptop A with campaign outputs, Experiment A reliability reports and Experiment C matrices available. The first command verifies all inputs before using matching estimates. Add `--recompute` to recalculate the intervals.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_f
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_f
```
