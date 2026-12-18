# Adult Census · Experiment F

[T7 overview](experiment-f.md) · [Sensitivity plot](../figures/experiment-f-sensitivity.png) · [All 80 endpoints](adult-f-endpoints.tsv) · [Event counts and exclusions](experiment-f-events.tsv) · [Full results and receipts](adult-f-e1520371f681b01c.json)

Adversarial debiasing (ADB) uses four adversary loss weights and two training durations. Each model has ten training seeds (1000–1009) on split s0, with prediction seed 3000, one-hot encoding and the protected attribute included. The neural control (NN) has the same epoch count with debiasing disabled. **The primary setting remains 50 epochs at weight 0.1.** The other seven settings measure sensitivity.

All settings use the same 9,769 test rows from 9,758 entities. The 50-epoch NN control, primary ADB and its two postprocessors share their ten assignments with Experiments A and C. These observations count once.

Differences are percentage points, first system minus second. Higher balanced accuracy (BA) and a smaller equalized-odds gap (EO gap) favor the first system. The gap is the larger absolute group difference in true-positive or false-positive rates. Brackets on means show pointwise 95% percentile intervals from 10,000 draws over training seeds (PCG64, seed 4000). Comparisons resample matched seeds together. These intervals condition on the same held-out rows and prediction seed. They do not cover variation across splits or provide simultaneous coverage across the grid.

Joint improvement means a narrower gap with no more than two points of BA loss. Recall loss means favorable-class recall fell by more than two points in either group. A seed can meet both criteria. Event counts use evaluable seeds. Percentages in brackets give pointwise 95% Wilson intervals. A dagger (†) marks partial coverage. A dash means no evaluable value.

Calibrated equalized odds (CEO) and threshold optimization (TO) use the same fitted ADB parent within a seed and setting. The tests use the validation-fitted postprocessors directly. Epoch and weight columns identify the ADB setting, including when it supplies a postprocessor's scores.

## Fit failures and blocked predictions

All 260 fits and predictions completed.

## Adversarial debiasing versus the neural control at the same epoch count

| Epochs | Weight | Pairs | BA | EO gap | Joint improvement | Recall loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.01 | 10/10 | −0.48 [−0.66, −0.30] | −6.85 [−9.58, −3.58] | 9/10 · 90.0% [59.6, 98.2] | 8/10 · 80.0% [49.0, 94.3] |
| 50 | 0.1 | 10/10 | −1.18 [−1.62, −0.82] | −1.48 [−3.52, +0.55] | 5/10 · 50.0% [23.7, 76.3] | 10/10 · 100.0% [72.2, 100.0] |
| 50 | 0.5 | 10/10 | −2.06 [−2.59, −1.62] | +2.52 [+0.42, +4.53] | 1/10 · 10.0% [1.8, 40.4] | 10/10 · 100.0% [72.2, 100.0] |
| 50 | 1.0 | 10/10 | −2.49 [−3.10, −2.04] | +4.39 [+2.54, +6.13] | 1/10 · 10.0% [1.8, 40.4] | 10/10 · 100.0% [72.2, 100.0] |
| 150 | 0.01 | 10/10 | −1.77 [−2.41, −1.20] | −0.65 [−3.51, +1.96] | 3/10 · 30.0% [10.8, 60.3] | 10/10 · 100.0% [72.2, 100.0] |
| 150 | 0.1 | 10/10 | −2.58 [−3.13, −2.06] | +4.85 [+3.48, +6.27] | 0/10 · 0.0% [0.0, 27.8] | 10/10 · 100.0% [72.2, 100.0] |
| 150 | 0.5 | 10/10 | −3.17 [−3.82, −2.53] | +4.91 [+2.37, +7.49] | 0/10 · 0.0% [0.0, 27.8] | 10/10 · 100.0% [72.2, 100.0] |
| 150 | 1.0 | 10/10 | −2.98 [−4.13, −1.58] | +3.44 [−0.58, +7.25] | 2/10 · 20.0% [5.7, 51.0] | 9/10 · 90.0% [59.6, 98.2] |

## Alternative adversarial settings versus the primary setting

The second system always uses 50 epochs and weight 0.1. Where both factors change, the comparison measures their combined change.

| Epochs | Weight | Pairs | BA | EO gap | Joint improvement | Recall loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.01 | 10/10 | +0.70 [+0.30, +1.19] | −5.37 [−9.12, −0.87] | 8/10 · 80.0% [49.0, 94.3] | 8/10 · 80.0% [49.0, 94.3] |
| 50 | 0.5 | 10/10 | −0.87 [−1.16, −0.59] | +4.00 [+1.86, +6.63] | 1/10 · 10.0% [1.8, 40.4] | 7/10 · 70.0% [39.7, 89.2] |
| 50 | 1.0 | 10/10 | −1.31 [−1.62, −1.01] | +5.87 [+3.49, +8.46] | 1/10 · 10.0% [1.8, 40.4] | 9/10 · 90.0% [59.6, 98.2] |
| 150 | 0.01 | 10/10 | −1.16 [−1.78, −0.55] | +0.44 [−3.11, +3.66] | 4/10 · 40.0% [16.8, 68.7] | 8/10 · 80.0% [49.0, 94.3] |
| 150 | 0.1 | 10/10 | −1.97 [−2.63, −1.24] | +5.94 [+2.97, +8.75] | 1/10 · 10.0% [1.8, 40.4] | 8/10 · 80.0% [49.0, 94.3] |
| 150 | 0.5 | 10/10 | −2.56 [−3.36, −1.73] | +6.00 [+2.74, +9.30] | 2/10 · 20.0% [5.7, 51.0] | 9/10 · 90.0% [59.6, 98.2] |
| 150 | 1.0 | 10/10 | −2.37 [−3.60, −0.97] | +4.53 [+0.57, +8.60] | 1/10 · 10.0% [1.8, 40.4] | 9/10 · 90.0% [59.6, 98.2] |

## Calibrated equalized odds versus its own adversarial parent

| Epochs | Weight | Pairs | BA | EO gap | Joint improvement | Recall loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.01 | 10/10 | −1.35 [−1.38, −1.31] | +29.05 [+22.82, +33.20] | 0/10 · 0.0% [0.0, 27.8] | 10/10 · 100.0% [72.2, 100.0] |
| 50 | 0.1 | 10/10 | −1.47 [−1.50, −1.43] | +18.63 [+13.90, +23.83] | 0/10 · 0.0% [0.0, 27.8] | 10/10 · 100.0% [72.2, 100.0] |
| 50 | 0.5 | 10/10 | −1.55 [−1.58, −1.51] | +12.04 [+9.46, +15.04] | 0/10 · 0.0% [0.0, 27.8] | 10/10 · 100.0% [72.2, 100.0] |
| 50 | 1.0 | 10/10 | −1.57 [−1.61, −1.53] | +9.01 [+6.45, +11.80] | 0/10 · 0.0% [0.0, 27.8] | 10/10 · 100.0% [72.2, 100.0] |
| 150 | 0.01 | 10/10 | −1.43 [−1.47, −1.39] | +15.35 [+10.79, +20.58] | 0/10 · 0.0% [0.0, 27.8] | 10/10 · 100.0% [72.2, 100.0] |
| 150 | 0.1 | 10/10 | −1.49 [−1.54, −1.45] | +6.32 [+3.46, +9.43] | 0/10 · 0.0% [0.0, 27.8] | 10/10 · 100.0% [72.2, 100.0] |
| 150 | 0.5 | 10/10 | −1.46 [−1.50, −1.42] | +5.77 [+1.57, +9.98] | 3/10 · 30.0% [10.8, 60.3] | 10/10 · 100.0% [72.2, 100.0] |
| 150 | 1.0 | 10/10 | −1.46 [−1.53, −1.39] | +8.49 [+2.06, +16.04] | 3/10 · 30.0% [10.8, 60.3] | 10/10 · 100.0% [72.2, 100.0] |

## Threshold optimization versus its own adversarial parent

| Epochs | Weight | Pairs | BA | EO gap | Joint improvement | Recall loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.01 | 10/10 | −1.57 [−2.10, −1.05] | −2.88 [−6.24, −0.25] | 3/10 · 30.0% [10.8, 60.3] | 9/10 · 90.0% [59.6, 98.2] |
| 50 | 0.1 | 10/10 | −0.75 [−1.68, +0.07] | −8.42 [−10.82, −5.94] | 8/10 · 80.0% [49.0, 94.3] | 9/10 · 90.0% [59.6, 98.2] |
| 50 | 0.5 | 10/10 | +0.11 [−0.61, +0.97] | −12.78 [−14.74, −10.49] | 10/10 · 100.0% [72.2, 100.0] | 10/10 · 100.0% [72.2, 100.0] |
| 50 | 1.0 | 10/10 | +0.02 [−1.38, +1.37] | −15.15 [−16.90, −13.28] | 6/10 · 60.0% [31.3, 83.2] | 10/10 · 100.0% [72.2, 100.0] |
| 150 | 0.01 | 10/10 | +0.23 [−0.46, +0.89] | −7.97 [−10.98, −4.72] | 9/10 · 90.0% [59.6, 98.2] | 8/10 · 80.0% [49.0, 94.3] |
| 150 | 0.1 | 10/10 | +0.30 [−0.62, +1.23] | −14.65 [−16.58, −12.61] | 10/10 · 100.0% [72.2, 100.0] | 10/10 · 100.0% [72.2, 100.0] |
| 150 | 0.5 | 10/10 | +0.56 [−0.02, +1.06] | −15.07 [−17.76, −12.45] | 10/10 · 100.0% [72.2, 100.0] | 10/10 · 100.0% [72.2, 100.0] |
| 150 | 1.0 | 10/10 | +0.92 [−0.42, +2.25] | −13.46 [−17.22, −9.62] | 8/10 · 80.0% [49.0, 94.3] | 9/10 · 90.0% [59.6, 98.2] |

## Calibrated equalized odds versus threshold optimization on the same parent

| Epochs | Weight | Pairs | BA | EO gap | Joint improvement | Recall loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.01 | 10/10 | +0.22 [−0.30, +0.77] | +31.93 [+28.41, +35.10] | 0/10 · 0.0% [0.0, 27.8] | 10/10 · 100.0% [72.2, 100.0] |
| 50 | 0.1 | 10/10 | −0.72 [−1.54, +0.22] | +27.06 [+24.16, +30.43] | 0/10 · 0.0% [0.0, 27.8] | 10/10 · 100.0% [72.2, 100.0] |
| 50 | 0.5 | 10/10 | −1.66 [−2.51, −0.94] | +24.81 [+23.64, +26.04] | 0/10 · 0.0% [0.0, 27.8] | 10/10 · 100.0% [72.2, 100.0] |
| 50 | 1.0 | 10/10 | −1.59 [−2.93, −0.20] | +24.15 [+22.85, +25.51] | 0/10 · 0.0% [0.0, 27.8] | 10/10 · 100.0% [72.2, 100.0] |
| 150 | 0.01 | 10/10 | −1.66 [−2.32, −0.96] | +23.32 [+21.11, +25.62] | 0/10 · 0.0% [0.0, 27.8] | 10/10 · 100.0% [72.2, 100.0] |
| 150 | 0.1 | 10/10 | −1.80 [−2.71, −0.89] | +20.97 [+19.41, +22.52] | 0/10 · 0.0% [0.0, 27.8] | 10/10 · 100.0% [72.2, 100.0] |
| 150 | 0.5 | 10/10 | −2.02 [−2.51, −1.46] | +20.84 [+18.67, +22.96] | 0/10 · 0.0% [0.0, 27.8] | 10/10 · 100.0% [72.2, 100.0] |
| 150 | 1.0 | 10/10 | −2.38 [−3.69, −1.06] | +21.95 [+18.83, +25.86] | 0/10 · 0.0% [0.0, 27.8] | 10/10 · 100.0% [72.2, 100.0] |

## Individual systems

The two numbers after ADB denote epochs and adversary loss weight. The number after NN denotes epochs. Each mean and sample standard deviation (SD) uses that system’s own completed seeds. BA and EO gap are percentages and SDs are in percentage points. The distinct counts refer to complete vectors across the fixed test rows.

| System | Runs | BA | BA SD | EO gap | Gap SD | Distinct scores | Distinct decisions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NN-50 | 10/10 | 77.99 [77.59, 78.38] | 0.66 | 12.03 [11.34, 12.72] | 1.20 | 10 | 10 |
| NN-150 | 10/10 | 77.42 [77.27, 77.56] | 0.25 | 11.64 [10.88, 12.52] | 1.41 | 10 | 10 |
| ADB-50-0.01 | 10/10 | 77.51 [77.07, 77.97] | 0.76 | 5.18 [2.87, 7.98] | 4.44 | 10 | 10 |
| CEO(ADB-50-0.01) | 10/10 | 76.17 [75.72, 76.61] | 0.75 | 34.23 [30.14, 37.74] | 6.43 | 10 | 10 |
| TO(ADB-50-0.01) | 10/10 | 75.95 [75.44, 76.40] | 0.81 | 2.30 [1.30, 3.38] | 1.77 | 10 | 10 |
| ADB-50-0.1 | 10/10 | 76.81 [76.31, 77.31] | 0.85 | 10.56 [8.34, 12.69] | 3.68 | 10 | 10 |
| CEO(ADB-50-0.1) | 10/10 | 75.35 [74.84, 75.86] | 0.86 | 29.19 [26.42, 32.51] | 5.19 | 10 | 10 |
| TO(ADB-50-0.1) | 10/10 | 76.06 [75.32, 76.74] | 1.24 | 2.13 [1.50, 2.76] | 1.08 | 10 | 10 |
| ADB-50-0.5 | 10/10 | 75.94 [75.38, 76.48] | 0.92 | 14.56 [12.74, 16.18] | 2.96 | 10 | 10 |
| CEO(ADB-50-0.5) | 10/10 | 74.39 [73.85, 74.92] | 0.90 | 26.60 [25.30, 27.99] | 2.32 | 10 | 10 |
| TO(ADB-50-0.5) | 10/10 | 76.05 [75.41, 76.66] | 1.08 | 1.78 [1.22, 2.36] | 0.98 | 10 | 10 |
| ADB-50-1.0 | 10/10 | 75.50 [74.97, 76.02] | 0.90 | 16.42 [14.75, 18.02] | 2.78 | 10 | 10 |
| CEO(ADB-50-1.0) | 10/10 | 73.93 [73.40, 74.44] | 0.88 | 25.43 [24.12, 26.89] | 2.38 | 10 | 10 |
| TO(ADB-50-1.0) | 10/10 | 75.52 [74.32, 76.67] | 2.01 | 1.28 [0.97, 1.60] | 0.55 | 10 | 10 |
| ADB-150-0.01 | 10/10 | 75.65 [75.08, 76.18] | 0.93 | 10.99 [8.04, 13.60] | 4.78 | 10 | 10 |
| CEO(ADB-150-0.01) | 10/10 | 74.22 [73.64, 74.76] | 0.95 | 26.34 [24.28, 28.72] | 3.78 | 10 | 10 |
| TO(ADB-150-0.01) | 10/10 | 75.88 [75.23, 76.46] | 1.05 | 3.02 [2.06, 3.96] | 1.62 | 10 | 10 |
| ADB-150-0.1 | 10/10 | 74.84 [74.33, 75.35] | 0.88 | 16.49 [14.91, 17.94] | 2.60 | 10 | 10 |
| CEO(ADB-150-0.1) | 10/10 | 73.35 [72.86, 73.84] | 0.84 | 22.81 [21.13, 24.57] | 2.97 | 10 | 10 |
| TO(ADB-150-0.1) | 10/10 | 75.15 [74.37, 75.81] | 1.24 | 1.84 [1.32, 2.36] | 0.89 | 10 | 10 |
| ADB-150-0.5 | 10/10 | 74.25 [73.62, 74.90] | 1.11 | 16.56 [14.13, 19.02] | 4.21 | 10 | 10 |
| CEO(ADB-150-0.5) | 10/10 | 72.79 [72.14, 73.44] | 1.12 | 22.33 [20.41, 24.31] | 3.38 | 10 | 10 |
| TO(ADB-150-0.5) | 10/10 | 74.81 [74.15, 75.53] | 1.19 | 1.49 [0.92, 2.19] | 1.08 | 10 | 10 |
| ADB-150-1.0 | 10/10 | 74.44 [73.29, 75.82] | 2.20 | 15.08 [11.06, 18.78] | 6.60 | 10 | 10 |
| CEO(ADB-150-1.0) | 10/10 | 72.98 [71.82, 74.35] | 2.21 | 23.58 [20.63, 27.33] | 5.88 | 10 | 10 |
| TO(ADB-150-1.0) | 10/10 | 75.36 [74.43, 76.27] | 1.59 | 1.62 [0.92, 2.44] | 1.31 | 10 | 10 |

## Constant and near-constant decisions

No completed prediction was constant or near constant. Both decisions occurred on at least 2% of test rows for every completed run.

## Reading the downloads

The [endpoint file](adult-f-endpoints.tsv) preserves every planned training seed in columns 1000–1009, on the original metric scale. Blank entries are unavailable. Excluded runs and undefined metrics have separate counts and reasons. Matched means use seeds with both metrics defined. A draw with an undefined metric is invalid. Partial draws permit only a labelled conditional interval. Log-DI requires positive selection rates throughout. TO scores describe decision probabilities, so its outcome Brier scores are undefined.

The [event file](experiment-f-events.tsv) includes zero-event intervals and the affected groups for recall losses. Fit failure rates use attempted fits. Blocked predictions never count as independent prediction failures.

## Reproduction

Run from the repository root in the reference environment on laptop A with campaign outputs, Experiment A reliability reports and Experiment C matrices available. The first command verifies all inputs before using matching estimates. Add `--recompute` to recalculate the intervals.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_f
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_f
```
