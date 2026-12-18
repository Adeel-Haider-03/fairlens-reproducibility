# COMPAS · Experiment F

[T7 overview](experiment-f.md) · [Sensitivity plot](../figures/experiment-f-sensitivity.png) · [All 80 endpoints](compas-f-endpoints.tsv) · [Event counts and exclusions](experiment-f-events.tsv) · [Full results and receipts](compas-f-fad935d54ce6b04a.json)

Adversarial debiasing (ADB) uses four adversary loss weights and two training durations. Each model has ten training seeds (1000–1009) on split s0, with prediction seed 3000, one-hot encoding and the protected attribute included. The neural control (NN) has the same epoch count with debiasing disabled. **The primary setting remains 50 epochs at weight 0.1.** The other seven settings measure sensitivity.

All settings use the same 1,443 test rows from 1,443 entities. The 50-epoch NN control, primary ADB and its two postprocessors share their ten assignments with Experiments A and C. These observations count once.

Differences are percentage points, first system minus second. Higher balanced accuracy (BA) and a smaller equalized-odds gap (EO gap) favor the first system. The gap is the larger absolute group difference in true-positive or false-positive rates. Brackets on means show pointwise 95% percentile intervals from 10,000 draws over training seeds (PCG64, seed 4000). Comparisons resample matched seeds together. These intervals condition on the same held-out rows and prediction seed. They do not cover variation across splits or provide simultaneous coverage across the grid.

Joint improvement means a narrower gap with no more than two points of BA loss. Recall loss means favorable-class recall fell by more than two points in either group. A seed can meet both criteria. Event counts use evaluable seeds. Percentages in brackets give pointwise 95% Wilson intervals. A dagger (†) marks partial coverage. A dash means no evaluable value.

Calibrated equalized odds (CEO) and threshold optimization (TO) use the same fitted ADB parent within a seed and setting. The tests use the validation-fitted postprocessors directly. Epoch and weight columns identify the ADB setting, including when it supplies a postprocessor's scores.

## Fit failures and blocked predictions

A strict CEO fit fails if a mixing probability is outside [0, 1]. Every failed fit here had a probability above one and blocked one prediction. The same failure affects CEO versus ADB and CEO versus TO. Each fit counts once. The evidence retains mixing rates and failure identities.

| System | Failed fits | Blocked predictions | Completed | Missing training seeds |
| --- | ---: | ---: | ---: | ---: |
| CEO(ADB-50-1.0) | 3/10 · 30.0% [10.8, 60.3] | 3 | 7 | 1003, 1004, 1007 |

## Adversarial debiasing versus the neural control at the same epoch count

| Epochs | Weight | Pairs | BA | EO gap | Joint improvement | Recall loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.01 | 10/10 | −1.27 [−2.40, −0.42] | −2.71 [−9.39, +4.65] | 6/10 · 60.0% [31.3, 83.2] | 3/10 · 30.0% [10.8, 60.3] |
| 50 | 0.1 | 10/10 | −2.08 [−4.04, −0.62] | −0.79 [−8.63, +8.31] | 4/10 · 40.0% [16.8, 68.7] | 5/10 · 50.0% [23.7, 76.3] |
| 50 | 0.5 | 10/10 | −5.43 [−9.16, −1.85] | +6.97 [−0.85, +17.27] | 1/10 · 10.0% [1.8, 40.4] | 2/10 · 20.0% [5.7, 51.0] |
| 50 | 1.0 | 10/10 | −5.74 [−9.62, −2.03] | +7.69 [−1.24, +18.93] | 3/10 · 30.0% [10.8, 60.3] | 2/10 · 20.0% [5.7, 51.0] |
| 150 | 0.01 | 10/10 | −0.12 [−0.29, +0.05] | −5.53 [−11.38, +0.28] | 7/10 · 70.0% [39.7, 89.2] | 6/10 · 60.0% [31.3, 83.2] |
| 150 | 0.1 | 10/10 | −0.30 [−0.54, −0.08] | −11.63 [−15.65, −7.16] | 9/10 · 90.0% [59.6, 98.2] | 8/10 · 80.0% [49.0, 94.3] |
| 150 | 0.5 | 10/10 | −0.35 [−0.60, −0.05] | −13.87 [−16.83, −10.92] | 10/10 · 100.0% [72.2, 100.0] | 10/10 · 100.0% [72.2, 100.0] |
| 150 | 1.0 | 10/10 | −0.33 [−0.71, −0.00113] | −14.71 [−17.71, −11.38] | 10/10 · 100.0% [72.2, 100.0] | 10/10 · 100.0% [72.2, 100.0] |

## Alternative adversarial settings versus the primary setting

The second system always uses 50 epochs and weight 0.1. Where both factors change, the comparison measures their combined change.

| Epochs | Weight | Pairs | BA | EO gap | Joint improvement | Recall loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.01 | 10/10 | +0.82 [+0.03, +1.75] | −1.92 [−5.05, +0.89] | 7/10 · 70.0% [39.7, 89.2] | 5/10 · 50.0% [23.7, 76.3] |
| 50 | 0.5 | 10/10 | −3.35 [−5.96, −1.06] | +7.76 [−0.38, +16.46] | 3/10 · 30.0% [10.8, 60.3] | 2/10 · 20.0% [5.7, 51.0] |
| 50 | 1.0 | 10/10 | −3.65 [−6.42, −1.23] | +8.48 [−1.35, +18.00] | 3/10 · 30.0% [10.8, 60.3] | 2/10 · 20.0% [5.7, 51.0] |
| 150 | 0.01 | 10/10 | +2.02 [+0.41, +4.15] | −4.79 [−12.16, +2.08] | 5/10 · 50.0% [23.7, 76.3] | 8/10 · 80.0% [49.0, 94.3] |
| 150 | 0.1 | 10/10 | +1.85 [+0.44, +3.80] | −10.89 [−21.76, −0.03] | 8/10 · 80.0% [49.0, 94.3] | 10/10 · 100.0% [72.2, 100.0] |
| 150 | 0.5 | 10/10 | +1.80 [+0.37, +3.72] | −13.14 [−23.04, −4.43] | 7/10 · 70.0% [39.7, 89.2] | 10/10 · 100.0% [72.2, 100.0] |
| 150 | 1.0 | 10/10 | +1.81 [+0.40, +3.79] | −13.97 [−21.98, −6.72] | 9/10 · 90.0% [59.6, 98.2] | 10/10 · 100.0% [72.2, 100.0] |

## Calibrated equalized odds versus its own adversarial parent

| Epochs | Weight | Pairs | BA | EO gap | Joint improvement | Recall loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.01 | 10/10 | −1.25 [−1.60, −0.93] | +13.12 [+10.55, +16.06] | 0/10 · 0.0% [0.0, 27.8] | 0/10 · 0.0% [0.0, 27.8] |
| 50 | 0.1 | 10/10 | −1.18 [−1.49, −0.85] | +8.28 [−1.86, +15.52] | 1/10 · 10.0% [1.8, 40.4] | 0/10 · 0.0% [0.0, 27.8] |
| 50 | 0.5 | 10/10 | −1.33 [−1.79, −0.86] | −8.28 [−23.21, +5.33] | 3/10 · 30.0% [10.8, 60.3] | 0/10 · 0.0% [0.0, 27.8] |
| 50 | 1.0 | 7/10 | −1.13 [−1.52, −0.70] † | +0.80 [−19.24, +14.51] † | 2/7 · 28.6% [8.2, 64.1]† | 0/7 · 0.0% [0.0, 35.4]† |
| 150 | 0.01 | 10/10 | −0.47 [−0.74, −0.24] | +4.97 [+3.27, +6.55] | 1/10 · 10.0% [1.8, 40.4] | 0/10 · 0.0% [0.0, 27.8] |
| 150 | 0.1 | 10/10 | −0.31 [−0.56, −0.11] | +2.92 [+0.88, +5.31] | 3/10 · 30.0% [10.8, 60.3] | 0/10 · 0.0% [0.0, 27.8] |
| 150 | 0.5 | 10/10 | −0.36 [−0.67, −0.15] | +1.45 [−0.76, +3.70] | 4/10 · 40.0% [16.8, 68.7] | 0/10 · 0.0% [0.0, 27.8] |
| 150 | 1.0 | 10/10 | −0.64 [−1.03, −0.29] | +0.10 [−2.52, +2.92] | 5/10 · 50.0% [23.7, 76.3] | 0/10 · 0.0% [0.0, 27.8] |

## Threshold optimization versus its own adversarial parent

| Epochs | Weight | Pairs | BA | EO gap | Joint improvement | Recall loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.01 | 10/10 | −0.68 [−1.59, +0.63] | −14.47 [−22.18, −7.96] | 9/10 · 90.0% [59.6, 98.2] | 9/10 · 90.0% [59.6, 98.2] |
| 50 | 0.1 | 10/10 | −0.10 [−1.74, +2.11] | −16.10 [−25.83, −7.38] | 8/10 · 80.0% [49.0, 94.3] | 10/10 · 100.0% [72.2, 100.0] |
| 50 | 0.5 | 10/10 | +3.47 [+0.03, +7.18] | −23.32 [−33.27, −15.78] | 9/10 · 90.0% [59.6, 98.2] | 10/10 · 100.0% [72.2, 100.0] |
| 50 | 1.0 | 10/10 | +0.23 [−1.59, +3.22] | −26.84 [−38.27, −17.16] | 7/10 · 70.0% [39.7, 89.2] | 7/10 · 70.0% [39.7, 89.2] |
| 150 | 0.01 | 10/10 | −1.21 [−1.55, −0.80] | −12.69 [−18.92, −6.40] | 8/10 · 80.0% [49.0, 94.3] | 8/10 · 80.0% [49.0, 94.3] |
| 150 | 0.1 | 10/10 | −1.55 [−2.04, −1.06] | −6.85 [−11.84, −2.53] | 6/10 · 60.0% [31.3, 83.2] | 5/10 · 50.0% [23.7, 76.3] |
| 150 | 0.5 | 10/10 | −1.67 [−2.35, −1.00] | −3.92 [−6.74, −1.20] | 5/10 · 50.0% [23.7, 76.3] | 5/10 · 50.0% [23.7, 76.3] |
| 150 | 1.0 | 10/10 | −1.56 [−2.22, −0.90] | −3.10 [−6.49, +0.20] | 3/10 · 30.0% [10.8, 60.3] | 3/10 · 30.0% [10.8, 60.3] |

## Calibrated equalized odds versus threshold optimization on the same parent

| Epochs | Weight | Pairs | BA | EO gap | Joint improvement | Recall loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.01 | 10/10 | −0.57 [−2.15, +0.56] | +27.59 [+23.19, +33.88] | 0/10 · 0.0% [0.0, 27.8] | 8/10 · 80.0% [49.0, 94.3] |
| 50 | 0.1 | 10/10 | −1.08 [−3.41, +0.74] | +24.37 [+19.55, +29.68] | 0/10 · 0.0% [0.0, 27.8] | 6/10 · 60.0% [31.3, 83.2] |
| 50 | 0.5 | 10/10 | −4.80 [−8.91, −1.02] | +15.04 [+4.80, +24.38] | 0/10 · 0.0% [0.0, 27.8] | 4/10 · 40.0% [16.8, 68.7] |
| 50 | 1.0 | 7/10 | −2.35 [−6.54, +0.15] † | +24.53 [+18.97, +30.23] † | 0/7 · 0.0% [0.0, 35.4]† | 1/7 · 14.3% [2.6, 51.3]† |
| 150 | 0.01 | 10/10 | +0.74 [+0.14, +1.26] | +17.66 [+9.91, +25.35] | 2/10 · 20.0% [5.7, 51.0] | 8/10 · 80.0% [49.0, 94.3] |
| 150 | 0.1 | 10/10 | +1.24 [+0.82, +1.64] | +9.77 [+3.58, +17.04] | 2/10 · 20.0% [5.7, 51.0] | 8/10 · 80.0% [49.0, 94.3] |
| 150 | 0.5 | 10/10 | +1.31 [+0.64, +1.99] | +5.37 [+2.11, +9.19] | 1/10 · 10.0% [1.8, 40.4] | 7/10 · 70.0% [39.7, 89.2] |
| 150 | 1.0 | 10/10 | +0.92 [+0.18, +1.66] | +3.19 [+0.02, +7.52] | 3/10 · 30.0% [10.8, 60.3] | 5/10 · 50.0% [23.7, 76.3] |

## Individual systems

The two numbers after ADB denote epochs and adversary loss weight. The number after NN denotes epochs. Each mean and sample standard deviation (SD) uses that system’s own completed seeds. BA and EO gap are percentages and SDs are in percentage points. The distinct counts refer to complete vectors across the fixed test rows.

| System | Runs | BA | BA SD | EO gap | Gap SD | Distinct scores | Distinct decisions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NN-50 | 10/10 | 65.09 [64.92, 65.28] | 0.31 | 23.40 [22.25, 24.63] | 2.06 | 10 | 10 |
| NN-150 | 10/10 | 65.15 [64.97, 65.32] | 0.31 | 23.35 [22.96, 23.78] | 0.71 | 10 | 10 |
| ADB-50-0.01 | 10/10 | 63.83 [62.75, 64.60] | 1.62 | 20.69 [14.33, 28.10] | 11.70 | 10 | 10 |
| CEO(ADB-50-0.01) | 10/10 | 62.58 [61.17, 63.65] | 2.14 | 33.81 [29.70, 39.79] | 8.84 | 10 | 10 |
| TO(ADB-50-0.01) | 10/10 | 63.15 [62.60, 63.66] | 0.91 | 6.23 [5.17, 7.34] | 1.87 | 10 | 10 |
| ADB-50-0.1 | 10/10 | 63.01 [61.07, 64.45] | 2.92 | 22.61 [14.63, 31.85] | 14.59 | 10 | 10 |
| CEO(ADB-50-0.1) | 10/10 | 61.84 [59.77, 63.51] | 3.23 | 30.89 [26.74, 35.48] | 7.56 | 10 | 10 |
| TO(ADB-50-0.1) | 10/10 | 62.92 [62.39, 63.42] | 0.88 | 6.51 [5.38, 7.61] | 1.91 | 10 | 10 |
| ADB-50-0.5 | 10/10 | 59.66 [55.97, 63.18] | 6.16 | 30.37 [22.44, 40.84] | 15.80 | 10 | 10 |
| CEO(ADB-50-0.5) | 10/10 | 58.33 [54.22, 62.18] | 6.84 | 22.09 [13.05, 30.25] | 14.69 | 10 | 10 |
| TO(ADB-50-0.5) | 10/10 | 63.13 [62.53, 63.70] | 0.99 | 7.05 [5.53, 8.64] | 2.68 | 10 | 10 |
| ADB-50-1.0 | 10/10 | 59.36 [55.56, 63.02] | 6.38 | 31.09 [22.12, 42.46] | 17.40 | 10 | 10 |
| CEO(ADB-50-1.0) | 7/10 | 61.31 [57.20, 63.86] † | 5.30 | 30.44 [24.79, 36.55] † | 8.45 | 7 | 7 |
| TO(ADB-50-1.0) | 10/10 | 59.59 [55.50, 63.35] | 6.56 | 4.25 [2.51, 5.90] | 2.93 | 10 | 10 |
| ADB-150-0.01 | 10/10 | 65.03 [64.74, 65.29] | 0.47 | 17.82 [11.81, 23.70] | 10.30 | 10 | 10 |
| CEO(ADB-150-0.01) | 10/10 | 64.56 [64.17, 64.88] | 0.61 | 22.79 [15.33, 30.14] | 12.78 | 10 | 10 |
| TO(ADB-150-0.01) | 10/10 | 63.82 [63.52, 64.14] | 0.52 | 5.13 [4.57, 5.75] | 1.00 | 10 | 10 |
| ADB-150-0.1 | 10/10 | 64.86 [64.57, 65.13] | 0.48 | 11.72 [7.48, 16.46] | 7.64 | 10 | 10 |
| CEO(ADB-150-0.1) | 10/10 | 64.55 [64.25, 64.83] | 0.49 | 14.64 [8.58, 21.59] | 11.08 | 10 | 10 |
| TO(ADB-150-0.1) | 10/10 | 63.31 [62.87, 63.79] | 0.79 | 4.87 [4.24, 5.50] | 1.06 | 10 | 10 |
| ADB-150-0.5 | 10/10 | 64.81 [64.55, 65.08] | 0.46 | 9.47 [6.56, 12.52] | 5.09 | 10 | 10 |
| CEO(ADB-150-0.5) | 10/10 | 64.45 [64.18, 64.71] | 0.46 | 10.92 [7.53, 14.89] | 6.29 | 10 | 10 |
| TO(ADB-150-0.5) | 10/10 | 63.14 [62.65, 63.62] | 0.84 | 5.55 [5.05, 6.07] | 0.87 | 10 | 10 |
| ADB-150-1.0 | 10/10 | 64.82 [64.39, 65.21] | 0.70 | 8.64 [5.60, 12.01] | 5.47 | 10 | 10 |
| CEO(ADB-150-1.0) | 10/10 | 64.18 [63.67, 64.64] | 0.82 | 8.74 [5.75, 13.17] | 6.55 | 10 | 10 |
| TO(ADB-150-1.0) | 10/10 | 63.26 [62.87, 63.62] | 0.65 | 5.54 [4.79, 6.36] | 1.35 | 10 | 10 |

## Constant and near-constant decisions

The less frequent decision occurred on fewer than 2% of rows for the seeds below. This includes constant decisions. All other completed systems had zero such seeds.

| System | Constant | Near constant | Near-constant seeds |
| --- | ---: | ---: | ---: |
| CEO(ADB-50-0.5) | 0/10 · 0.0% [0.0, 27.8] | 2/10 · 20.0% [5.7, 51.0] | 1003, 1004 |
| TO(ADB-50-1.0) | 1/10 · 10.0% [1.8, 40.4] | 3/10 · 30.0% [10.8, 60.3] | 1003, 1004, 1007 |

## Reading the downloads

The [endpoint file](compas-f-endpoints.tsv) preserves every planned training seed in columns 1000–1009, on the original metric scale. Blank entries are unavailable. Excluded runs and undefined metrics have separate counts and reasons. Matched means use seeds with both metrics defined. A draw with an undefined metric is invalid. Partial draws permit only a labelled conditional interval. Log-DI requires positive selection rates throughout. TO scores describe decision probabilities, so its outcome Brier scores are undefined.

The [event file](experiment-f-events.tsv) includes zero-event intervals and the affected groups for recall losses. Fit failure rates use attempted fits. Blocked predictions never count as independent prediction failures.

## Reproduction

Run from the repository root in the reference environment on laptop A with campaign outputs, Experiment A reliability reports and Experiment C matrices available. The first command verifies all inputs before using matching estimates. Add `--recompute` to recalculate the intervals.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_f
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_f
```
