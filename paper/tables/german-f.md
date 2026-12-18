# German Credit · Experiment F

[T7 overview](experiment-f.md) · [Sensitivity plot](../figures/experiment-f-sensitivity.png) · [All 80 endpoints](german-f-endpoints.tsv) · [Event counts and exclusions](experiment-f-events.tsv) · [Full results and receipts](german-f-d749d8b938a6a27b.json)

Adversarial debiasing (ADB) uses four adversary loss weights and two training durations. Each model has ten training seeds (1000–1009) on split s0, with prediction seed 3000, one-hot encoding and the protected attribute included. The neural control (NN) has the same epoch count with debiasing disabled. **The primary setting remains 50 epochs at weight 0.1.** The other seven settings measure sensitivity.

All settings use the same 200 test rows from 200 entities. The 50-epoch NN control, primary ADB and its two postprocessors share their ten assignments with Experiments A and C. These observations count once.

Differences are percentage points, first system minus second. Higher balanced accuracy (BA) and a smaller equalized-odds gap (EO gap) favor the first system. The gap is the larger absolute group difference in true-positive or false-positive rates. Brackets on means show pointwise 95% percentile intervals from 10,000 draws over training seeds (PCG64, seed 4000). Comparisons resample matched seeds together. These intervals condition on the same held-out rows and prediction seed. They do not cover variation across splits or provide simultaneous coverage across the grid.

Joint improvement means a narrower gap with no more than two points of BA loss. Recall loss means favorable-class recall fell by more than two points in either group. A seed can meet both criteria. Event counts use evaluable seeds. Percentages in brackets give pointwise 95% Wilson intervals. A dagger (†) marks partial coverage. A dash means no evaluable value.

Calibrated equalized odds (CEO) and threshold optimization (TO) use the same fitted ADB parent within a seed and setting. The tests use the validation-fitted postprocessors directly. Epoch and weight columns identify the ADB setting, including when it supplies a postprocessor's scores.

## Fit failures and blocked predictions

A strict CEO fit fails if a mixing probability is outside [0, 1]. Every failed fit here had a probability above one and blocked one prediction. The same failure affects CEO versus ADB and CEO versus TO. Each fit counts once. The evidence retains mixing rates and failure identities.

| System | Failed fits | Blocked predictions | Completed | Missing training seeds |
| --- | ---: | ---: | ---: | ---: |
| CEO(ADB-50-0.5) | 4/10 · 40.0% [16.8, 68.7] | 4 | 6 | 1000, 1002, 1003, 1006 |
| CEO(ADB-50-1.0) | 5/10 · 50.0% [23.7, 76.3] | 5 | 5 | 1000, 1002, 1003, 1006, 1008 |
| CEO(ADB-150-0.1) | 2/10 · 20.0% [5.7, 51.0] | 2 | 8 | 1000, 1002 |
| CEO(ADB-150-0.5) | 7/10 · 70.0% [39.7, 89.2] | 7 | 3 | 1000, 1002, 1003, 1005, 1006, 1007, 1008 |
| CEO(ADB-150-1.0) | 7/10 · 70.0% [39.7, 89.2] | 7 | 3 | 1000, 1002, 1003, 1005, 1006, 1007, 1008 |

## Adversarial debiasing versus the neural control at the same epoch count

| Epochs | Weight | Pairs | BA | EO gap | Joint improvement | Recall loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.01 | 10/10 | +0.58 [−0.80, +1.86] | +4.92 [−1.11, +11.24] | 4/10 · 40.0% [16.8, 68.7] | 7/10 · 70.0% [39.7, 89.2] |
| 50 | 0.1 | 10/10 | −0.43 [−2.42, +1.38] | +9.90 [−0.16, +20.97] | 4/10 · 40.0% [16.8, 68.7] | 6/10 · 60.0% [31.3, 83.2] |
| 50 | 0.5 | 10/10 | −6.45 [−11.39, −1.74] | +37.28 [+15.38, +59.70] | 1/10 · 10.0% [1.8, 40.4] | 8/10 · 80.0% [49.0, 94.3] |
| 50 | 1.0 | 10/10 | −7.05 [−12.20, −2.17] | +43.17 [+20.00, +65.72] | 1/10 · 10.0% [1.8, 40.4] | 8/10 · 80.0% [49.0, 94.3] |
| 150 | 0.01 | 10/10 | −0.71 [−2.23, +0.57] | +5.60 [−2.32, +14.92] | 3/10 · 30.0% [10.8, 60.3] | 7/10 · 70.0% [39.7, 89.2] |
| 150 | 0.1 | 10/10 | −3.35 [−8.00, +0.64] | +24.98 [+5.13, +46.98] | 3/10 · 30.0% [10.8, 60.3] | 7/10 · 70.0% [39.7, 89.2] |
| 150 | 0.5 | 10/10 | −12.14 [−17.46, −6.55] | +61.89 [+37.72, +83.86] | 0/10 · 0.0% [0.0, 27.8] | 9/10 · 90.0% [59.6, 98.2] |
| 150 | 1.0 | 10/10 | −12.77 [−17.95, −7.23] | +60.15 [+34.65, +82.89] | 2/10 · 20.0% [5.7, 51.0] | 8/10 · 80.0% [49.0, 94.3] |

## Alternative adversarial settings versus the primary setting

The second system always uses 50 epochs and weight 0.1. Where both factors change, the comparison measures their combined change.

| Epochs | Weight | Pairs | BA | EO gap | Joint improvement | Recall loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.01 | 10/10 | +1.01 [−0.90, +3.23] | −4.98 [−15.84, +4.87] | 2/10 · 20.0% [5.7, 51.0] | 7/10 · 70.0% [39.7, 89.2] |
| 50 | 0.5 | 10/10 | −6.02 [−11.79, −0.87] | +27.38 [+11.35, +44.77] | 1/10 · 10.0% [1.8, 40.4] | 7/10 · 70.0% [39.7, 89.2] |
| 50 | 1.0 | 10/10 | −6.62 [−12.73, −1.09] | +33.27 [+14.49, +53.30] | 1/10 · 10.0% [1.8, 40.4] | 8/10 · 80.0% [49.0, 94.3] |
| 150 | 0.01 | 10/10 | +2.54 [+0.69, +4.41] | −4.71 [−14.67, +4.13] | 7/10 · 70.0% [39.7, 89.2] | 10/10 · 100.0% [72.2, 100.0] |
| 150 | 0.1 | 10/10 | −0.10 [−5.43, +3.35] | +14.66 [+2.37, +27.26] | 2/10 · 20.0% [5.7, 51.0] | 7/10 · 70.0% [39.7, 89.2] |
| 150 | 0.5 | 10/10 | −8.89 [−15.02, −2.94] | +51.57 [+30.40, +72.25] | 0/10 · 0.0% [0.0, 27.8] | 10/10 · 100.0% [72.2, 100.0] |
| 150 | 1.0 | 10/10 | −9.52 [−15.56, −3.65] | +49.83 [+27.56, +71.22] | 1/10 · 10.0% [1.8, 40.4] | 8/10 · 80.0% [49.0, 94.3] |

## Calibrated equalized odds versus its own adversarial parent

| Epochs | Weight | Pairs | BA | EO gap | Joint improvement | Recall loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.01 | 10/10 | −2.46 [−3.46, −1.36] | +1.41 [−5.00, +7.35] | 0/10 · 0.0% [0.0, 27.8] | 0/10 · 0.0% [0.0, 27.8] |
| 50 | 0.1 | 10/10 | −2.88 [−3.54, −2.12] | +5.72 [−0.57, +10.80] | 0/10 · 0.0% [0.0, 27.8] | 0/10 · 0.0% [0.0, 27.8] |
| 50 | 0.5 | 6/10 | −3.37 [−4.94, −1.77] † | +1.38 [−9.05, +10.07] † | 0/6 · 0.0% [0.0, 39.0]† | 0/6 · 0.0% [0.0, 39.0]† |
| 50 | 1.0 | 5/10 | −2.24 [−3.07, −1.07] † | +2.70 [−3.44, +9.14] † | 0/5 · 0.0% [0.0, 43.4]† | 0/5 · 0.0% [0.0, 43.4]† |
| 150 | 0.01 | 10/10 | −0.68 [−1.67, +0.07] | +1.31 [0.00, +3.58] | 0/10 · 0.0% [0.0, 27.8] | 0/10 · 0.0% [0.0, 27.8] |
| 150 | 0.1 | 8/10 | −1.15 [−2.04, −0.27] † | −1.22 [−5.11, +2.02] † | 1/8 · 12.5% [2.2, 47.1]† | 0/8 · 0.0% [0.0, 32.4]† |
| 150 | 0.5 | 3/10 | −1.07 [−3.21, 0.00] † | −3.25 [−9.74, 0.00] † | 0/3 · 0.0% [0.0, 56.1]† | 0/3 · 0.0% [0.0, 56.1]† |
| 150 | 1.0 | 3/10 | −1.94 [−5.83, 0.00] † | −7.59 [−22.78, 0.00] † | 0/3 · 0.0% [0.0, 56.1]† | 0/3 · 0.0% [0.0, 56.1]† |

## Threshold optimization versus its own adversarial parent

| Epochs | Weight | Pairs | BA | EO gap | Joint improvement | Recall loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.01 | 10/10 | −2.26 [−4.35, +0.17] | −1.88 [−7.82, +3.72] | 1/10 · 10.0% [1.8, 40.4] | 8/10 · 80.0% [49.0, 94.3] |
| 50 | 0.1 | 10/10 | −1.67 [−3.37, −0.10] | −3.47 [−15.56, +7.13] | 2/10 · 20.0% [5.7, 51.0] | 7/10 · 70.0% [39.7, 89.2] |
| 50 | 0.5 | 10/10 | +1.37 [−2.81, +5.93] | −32.62 [−54.86, −11.21] | 5/10 · 50.0% [23.7, 76.3] | 7/10 · 70.0% [39.7, 89.2] |
| 50 | 1.0 | 10/10 | +2.92 [−0.68, +6.73] | −36.97 [−59.89, −14.08] | 5/10 · 50.0% [23.7, 76.3] | 6/10 · 60.0% [31.3, 83.2] |
| 150 | 0.01 | 10/10 | −6.27 [−8.37, −4.26] | +0.44 [−8.39, +8.15] | 1/10 · 10.0% [1.8, 40.4] | 3/10 · 30.0% [10.8, 60.3] |
| 150 | 0.1 | 10/10 | −2.37 [−6.02, +2.23] | −14.15 [−35.19, +5.10] | 3/10 · 30.0% [10.8, 60.3] | 4/10 · 40.0% [16.8, 68.7] |
| 150 | 0.5 | 10/10 | +4.73 [−0.95, +9.85] | −49.90 [−71.59, −26.01] | 7/10 · 70.0% [39.7, 89.2] | 7/10 · 70.0% [39.7, 89.2] |
| 150 | 1.0 | 10/10 | +4.05 [−0.88, +8.86] | −52.39 [−77.21, −25.55] | 7/10 · 70.0% [39.7, 89.2] | 5/10 · 50.0% [23.7, 76.3] |

## Calibrated equalized odds versus threshold optimization on the same parent

| Epochs | Weight | Pairs | BA | EO gap | Joint improvement | Recall loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.01 | 10/10 | −0.20 [−3.10, +2.43] | +3.29 [−3.47, +10.01] | 2/10 · 20.0% [5.7, 51.0] | 3/10 · 30.0% [10.8, 60.3] |
| 50 | 0.1 | 10/10 | −1.21 [−2.62, +0.18] | +9.19 [−2.20, +21.35] | 0/10 · 0.0% [0.0, 27.8] | 4/10 · 40.0% [16.8, 68.7] |
| 50 | 0.5 | 6/10 | −0.14 [−2.16, +1.51] † | +8.82 [−3.66, +22.33] † | 2/6 · 33.3% [9.7, 70.0]† | 4/6 · 66.7% [30.0, 90.3]† |
| 50 | 1.0 | 5/10 | −0.26 [−3.48, +2.36] † | +10.47 [−8.62, +33.75] † | 2/5 · 40.0% [11.8, 76.9]† | 1/5 · 20.0% [3.6, 62.4]† |
| 150 | 0.01 | 10/10 | +5.60 [+3.18, +8.02] | +0.86 [−8.05, +11.85] | 5/10 · 50.0% [23.7, 76.3] | 9/10 · 90.0% [59.6, 98.2] |
| 150 | 0.1 | 8/10 | +4.00 [+0.94, +6.37] † | −0.01 [−15.11, +17.74] † | 4/8 · 50.0% [21.5, 78.5]† | 8/8 · 100.0% [67.6, 100.0]† |
| 150 | 0.5 | 3/10 | +6.67 [+3.21, +11.31] † | −8.20 [−15.99, +0.09] † | 2/3 · 66.7% [20.8, 93.9]† | 3/3 · 100.0% [43.9, 100.0]† |
| 150 | 1.0 | 3/10 | +3.81 [−4.76, +9.29] † | −17.23 [−24.48, −13.07] † | 2/3 · 66.7% [20.8, 93.9]† | 2/3 · 66.7% [20.8, 93.9]† |

## Individual systems

The two numbers after ADB denote epochs and adversary loss weight. The number after NN denotes epochs. Each mean and sample standard deviation (SD) uses that system’s own completed seeds. BA and EO gap are percentages and SDs are in percentage points. The distinct counts refer to complete vectors across the fixed test rows.

| System | Runs | BA | BA SD | EO gap | Gap SD | Distinct scores | Distinct decisions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NN-50 | 10/10 | 63.68 [62.98, 64.45] | 1.28 | 13.55 [10.89, 16.26] | 4.61 | 10 | 10 |
| NN-150 | 10/10 | 66.50 [65.65, 67.31] | 1.43 | 13.13 [10.23, 16.00] | 4.95 | 10 | 10 |
| ADB-50-0.01 | 10/10 | 64.26 [63.35, 65.11] | 1.54 | 18.47 [13.99, 23.47] | 8.25 | 10 | 10 |
| CEO(ADB-50-0.01) | 10/10 | 61.80 [60.63, 63.18] | 2.20 | 19.88 [13.18, 26.36] | 11.37 | 10 | 10 |
| TO(ADB-50-0.01) | 10/10 | 62.00 [59.98, 64.36] | 3.74 | 16.59 [13.75, 19.66] | 5.10 | 10 | 10 |
| ADB-50-0.1 | 10/10 | 63.25 [61.11, 65.04] | 3.39 | 23.45 [14.05, 34.36] | 17.33 | 10 | 10 |
| CEO(ADB-50-0.1) | 10/10 | 60.37 [58.57, 62.19] | 3.04 | 29.17 [20.23, 39.55] | 16.50 | 10 | 10 |
| TO(ADB-50-0.1) | 10/10 | 61.58 [59.60, 63.60] | 3.43 | 19.98 [14.02, 26.56] | 10.68 | 10 | 10 |
| ADB-50-0.5 | 10/10 | 57.23 [52.30, 61.86] | 8.27 | 50.83 [29.69, 72.59] | 37.39 | 10 | 9 |
| CEO(ADB-50-0.5) | 6/10 | 59.37 [57.36, 60.73] † | 2.43 | 26.06 [13.92, 39.43] † | 18.02 | 6 | 6 |
| TO(ADB-50-0.5) | 10/10 | 58.60 [57.56, 59.64] | 1.78 | 18.21 [14.36, 21.71] | 6.32 | 10 | 10 |
| ADB-50-1.0 | 10/10 | 56.63 [51.50, 61.49] | 8.65 | 56.72 [33.88, 78.87] | 38.91 | 10 | 8 |
| CEO(ADB-50-1.0) | 5/10 | 61.67 [59.57, 64.76] † | 3.57 | 29.89 [12.39, 55.10] † | 28.46 | 5 | 5 |
| TO(ADB-50-1.0) | 10/10 | 59.55 [57.67, 61.64] | 3.45 | 19.74 [16.41, 23.11] | 5.71 | 10 | 10 |
| ADB-150-0.01 | 10/10 | 65.79 [64.23, 67.19] | 2.57 | 18.73 [12.56, 26.20] | 11.75 | 10 | 10 |
| CEO(ADB-150-0.01) | 10/10 | 65.11 [62.67, 67.18] | 3.91 | 20.04 [12.68, 29.80] | 14.87 | 10 | 10 |
| TO(ADB-150-0.01) | 10/10 | 59.51 [57.64, 61.67] | 3.42 | 19.18 [14.95, 23.41] | 7.27 | 10 | 10 |
| ADB-150-0.1 | 10/10 | 63.15 [58.14, 67.17] | 7.69 | 38.10 [19.13, 59.89] | 34.53 | 10 | 10 |
| CEO(ADB-150-0.1) | 8/10 | 65.18 [62.20, 67.80] † | 4.38 | 22.97 [10.92, 39.58] † | 22.82 | 8 | 8 |
| TO(ADB-150-0.1) | 10/10 | 60.79 [59.58, 61.87] | 1.96 | 23.96 [18.33, 28.62] | 8.78 | 10 | 10 |
| ADB-150-0.5 | 10/10 | 54.36 [48.99, 60.00] | 9.40 | 75.02 [50.57, 98.38] | 39.07 | 10 | 7 |
| CEO(ADB-150-0.5) | 3/10 | 65.63 [63.45, 66.90] † | 1.90 | 15.28 [13.56, 16.56] † | 1.55 | 3 | 3 |
| TO(ADB-150-0.5) | 10/10 | 59.08 [57.57, 60.75] | 2.71 | 25.11 [20.51, 29.32] | 7.53 | 10 | 10 |
| ADB-150-1.0 | 10/10 | 53.73 [48.50, 59.15] | 9.12 | 73.28 [47.24, 97.02] | 41.48 | 10 | 6 |
| CEO(ADB-150-1.0) | 3/10 | 63.57 [56.43, 67.62] † | 6.20 | 6.64 [2.27, 9.17] † | 3.80 | 3 | 3 |
| TO(ADB-150-1.0) | 10/10 | 57.77 [55.88, 59.32] | 2.93 | 20.88 [15.74, 25.37] | 8.47 | 10 | 10 |

## Constant and near-constant decisions

The less frequent decision occurred on fewer than 2% of rows for the seeds below. This includes constant decisions. All other completed systems had zero such seeds.

| System | Constant | Near constant | Near-constant seeds |
| --- | ---: | ---: | ---: |
| TO(ADB-150-1.0) | 0/10 · 0.0% [0.0, 27.8] | 1/10 · 10.0% [1.8, 40.4] | 1005 |

## Reading the downloads

The [endpoint file](german-f-endpoints.tsv) preserves every planned training seed in columns 1000–1009, on the original metric scale. Blank entries are unavailable. Excluded runs and undefined metrics have separate counts and reasons. Matched means use seeds with both metrics defined. A draw with an undefined metric is invalid. Partial draws permit only a labelled conditional interval. Log-DI requires positive selection rates throughout. TO scores describe decision probabilities, so its outcome Brier scores are undefined.

The [event file](experiment-f-events.tsv) includes zero-event intervals and the affected groups for recall losses. Fit failure rates use attempted fits. Blocked predictions never count as independent prediction failures.

## Reproduction

Run from the repository root in the reference environment on laptop A with campaign outputs, Experiment A reliability reports and Experiment C matrices available. The first command verifies all inputs before using matching estimates. Add `--recompute` to recalculate the intervals.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_f
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_f
```
