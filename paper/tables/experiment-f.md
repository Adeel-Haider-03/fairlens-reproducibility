# T7 · How sensitive is adversarial debiasing to its training settings?

[All eight settings in one figure](../figures/experiment-f-sensitivity.png) · [Co-primary results by seed](experiment-f-primary.tsv) · [Event counts and Wilson intervals](experiment-f-events.tsv) · [Registered design](../../research/analysis_plan.md#6-procedures-by-experiment)

Adversarial debiasing (ADB) uses four adversary loss weights and two training durations. Each model has ten training seeds (1000–1009) on split s0, with prediction seed 3000, one-hot encoding and the protected attribute included. The neural control (NN) has the same epoch count with debiasing disabled. **The primary setting remains 50 epochs at weight 0.1.** The other seven settings measure sensitivity.

Differences are percentage points, first system minus second. Higher balanced accuracy (BA) and a smaller equalized-odds gap (EO gap) favor the first system. The gap is the larger absolute group difference in true-positive or false-positive rates. Brackets on means show pointwise 95% percentile intervals from 10,000 draws over training seeds (PCG64, seed 4000). Comparisons resample matched seeds together. These intervals condition on the same held-out rows and prediction seed. They do not cover variation across splits or provide simultaneous coverage across the grid.

## What changed against the neural control?

At 150 epochs and weight 0.5, the EO gap widened on German Credit and narrowed on COMPAS. On Taiwan Credit the gap interval included zero, while on Adult Census the gap widened and BA fell. The same adversary weight can give different results across datasets.

| 150 epochs, weight 0.5 | BA difference | EO gap difference | Group 0 recall | Group 1 recall |
| --- | ---: | ---: | ---: | ---: |
| German Credit | −12.14 [−17.46, −6.55] | +61.89 [+37.72, +83.86] | +1.82 [−24.55, +24.09] | −39.24 [−67.38, −11.10] |
| COMPAS | −0.35 [−0.60, −0.05] | −13.87 [−16.83, −10.92] | +2.20 [+1.19, +3.74] | −7.64 [−9.46, −5.96] |
| Taiwan Credit | +0.04 [−0.09, +0.20] | +0.43 [−0.15, +1.12] | −0.19 [−0.28, −0.10] | +0.19 [+0.01, +0.38] |
| Adult Census | −3.17 [−3.82, −2.53] | +4.91 [+2.37, +7.49] | +17.22 [+15.60, +18.70] | −10.98 [−12.83, −9.10] |

## Smaller gaps and lower group recall can coincide

Joint improvement means a narrower gap with no more than two points of BA loss. Recall loss means favorable-class recall fell by more than two points in either group. A seed can meet both criteria. Event counts use evaluable seeds. Percentages in brackets give pointwise 95% Wilson intervals. A dagger (†) marks partial coverage. A dash means no evaluable value.

On COMPAS, both settings below met the joint criterion on every seed. On each of those same seeds favorable-class recall fell by more than two points in the reference group (group 1). The rule limits the loss of overall BA and places no floor on group recall. The settings reuse the same ten seeds and test rows.

| COMPAS at 150 epochs | Joint improvement | Recall loss | Mean group 1 recall difference |
| --- | ---: | ---: | ---: |
| Weight 0.5 | 10/10 · 100.0% [72.2, 100.0] | 10/10 · 100.0% [72.2, 100.0] | −7.64 [−9.46, −5.96] |
| Weight 1.0 | 10/10 · 100.0% [72.2, 100.0] | 10/10 · 100.0% [72.2, 100.0] | −9.16 [−11.41, −6.77] |

## Why the comparator matters

On Adult Census, 50 epochs at weight 0.01 improved mean BA and narrowed the gap relative to the primary ADB setting. Against the 50-epoch NN, the same model lost BA while narrowing the gap. Each difference below uses all ten seeds.

| Adult Census comparator | BA difference | EO gap difference | Joint improvement | Recall loss |
| --- | ---: | ---: | ---: | ---: |
| Primary ADB | +0.70 [+0.30, +1.19] | −5.37 [−9.12, −0.87] | 8/10 · 80.0% [49.0, 94.3] | 8/10 · 80.0% [49.0, 94.3] |
| Neural control | −0.48 [−0.66, −0.30] | −6.85 [−9.58, −3.58] | 9/10 · 90.0% [59.6, 98.2] | 8/10 · 80.0% [49.0, 94.3] |

## Complete grid against the epoch-matched control

Each row subtracts NN from ADB. The primary setting appears in bold and uses the first ten of the thirty seeds in [Experiment A](experiment-a-c2.md). The tables below show event counts. Each dataset page includes Wilson intervals and all seven alternative comparisons against primary ADB.

### [German Credit](german-f.md)

| Epochs | Weight | Pairs | BA | EO gap | Joint improvement | Recall loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.01 | 10/10 | +0.58 [−0.80, +1.86] | +4.92 [−1.11, +11.24] | 4/10 | 7/10 |
| **50** | **0.1** | **10/10** | **−0.43 [−2.42, +1.38]** | **+9.90 [−0.16, +20.97]** | **4/10** | **6/10** |
| 50 | 0.5 | 10/10 | −6.45 [−11.39, −1.74] | +37.28 [+15.38, +59.70] | 1/10 | 8/10 |
| 50 | 1.0 | 10/10 | −7.05 [−12.20, −2.17] | +43.17 [+20.00, +65.72] | 1/10 | 8/10 |
| 150 | 0.01 | 10/10 | −0.71 [−2.23, +0.57] | +5.60 [−2.32, +14.92] | 3/10 | 7/10 |
| 150 | 0.1 | 10/10 | −3.35 [−8.00, +0.64] | +24.98 [+5.13, +46.98] | 3/10 | 7/10 |
| 150 | 0.5 | 10/10 | −12.14 [−17.46, −6.55] | +61.89 [+37.72, +83.86] | 0/10 | 9/10 |
| 150 | 1.0 | 10/10 | −12.77 [−17.95, −7.23] | +60.15 [+34.65, +82.89] | 2/10 | 8/10 |

### [COMPAS](compas-f.md)

| Epochs | Weight | Pairs | BA | EO gap | Joint improvement | Recall loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.01 | 10/10 | −1.27 [−2.40, −0.42] | −2.71 [−9.39, +4.65] | 6/10 | 3/10 |
| **50** | **0.1** | **10/10** | **−2.08 [−4.04, −0.62]** | **−0.79 [−8.63, +8.31]** | **4/10** | **5/10** |
| 50 | 0.5 | 10/10 | −5.43 [−9.16, −1.85] | +6.97 [−0.85, +17.27] | 1/10 | 2/10 |
| 50 | 1.0 | 10/10 | −5.74 [−9.62, −2.03] | +7.69 [−1.24, +18.93] | 3/10 | 2/10 |
| 150 | 0.01 | 10/10 | −0.12 [−0.29, +0.05] | −5.53 [−11.38, +0.28] | 7/10 | 6/10 |
| 150 | 0.1 | 10/10 | −0.30 [−0.54, −0.08] | −11.63 [−15.65, −7.16] | 9/10 | 8/10 |
| 150 | 0.5 | 10/10 | −0.35 [−0.60, −0.05] | −13.87 [−16.83, −10.92] | 10/10 | 10/10 |
| 150 | 1.0 | 10/10 | −0.33 [−0.71, −0.00113] | −14.71 [−17.71, −11.38] | 10/10 | 10/10 |

### [Taiwan Credit](taiwan-f.md)

| Epochs | Weight | Pairs | BA | EO gap | Joint improvement | Recall loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.01 | 10/10 | −0.24 [−0.51, +0.03] | +7.55 [+3.49, +12.03] | 3/10 | 2/10 |
| **50** | **0.1** | **10/10** | **−0.15 [−0.32, +0.02]** | **+3.71 [+0.90, +6.93]** | **1/10** | **1/10** |
| 50 | 0.5 | 10/10 | −0.03 [−0.17, +0.11] | +0.49 [−0.02, +1.01] | 4/10 | 0/10 |
| 50 | 1.0 | 10/10 | −0.03 [−0.20, +0.14] | +0.61 [−0.13, +1.47] | 5/10 | 0/10 |
| 150 | 0.01 | 10/10 | −0.09 [−0.26, +0.08] | +4.02 [+1.05, +7.46] | 2/10 | 1/10 |
| 150 | 0.1 | 10/10 | +0.00395 [−0.23, +0.27] | +3.25 [+1.46, +5.12] | 2/10 | 0/10 |
| 150 | 0.5 | 10/10 | +0.04 [−0.09, +0.20] | +0.43 [−0.15, +1.12] | 5/10 | 0/10 |
| 150 | 1.0 | 10/10 | −0.04 [−0.25, +0.18] | −0.03 [−0.49, +0.51] | 6/10 | 0/10 |

### [Adult Census](adult-f.md)

| Epochs | Weight | Pairs | BA | EO gap | Joint improvement | Recall loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0.01 | 10/10 | −0.48 [−0.66, −0.30] | −6.85 [−9.58, −3.58] | 9/10 | 8/10 |
| **50** | **0.1** | **10/10** | **−1.18 [−1.62, −0.82]** | **−1.48 [−3.52, +0.55]** | **5/10** | **10/10** |
| 50 | 0.5 | 10/10 | −2.06 [−2.59, −1.62] | +2.52 [+0.42, +4.53] | 1/10 | 10/10 |
| 50 | 1.0 | 10/10 | −2.49 [−3.10, −2.04] | +4.39 [+2.54, +6.13] | 1/10 | 10/10 |
| 150 | 0.01 | 10/10 | −1.77 [−2.41, −1.20] | −0.65 [−3.51, +1.96] | 3/10 | 10/10 |
| 150 | 0.1 | 10/10 | −2.58 [−3.13, −2.06] | +4.85 [+3.48, +6.27] | 0/10 | 10/10 |
| 150 | 0.5 | 10/10 | −3.17 [−3.82, −2.53] | +4.91 [+2.37, +7.49] | 0/10 | 10/10 |
| 150 | 1.0 | 10/10 | −2.98 [−4.13, −1.58] | +3.44 [−0.58, +7.25] | 2/10 | 9/10 |

## Postprocessing and coverage

Calibrated equalized odds (CEO) and threshold optimization (TO) use the same fitted ADB parent for a given setting and seed. The CEO minus TO gap interval was above zero in all eight settings on each of COMPAS, Taiwan Credit and Adult Census. On German Credit seven intervals included zero. The one below zero at 150 epochs and weight 1.0 used only three matched seeds.

Each failed CEO fit had a mixing probability above one and blocked one prediction. It removes a pair from both CEO versus ADB and CEO versus TO. TO and ADB single-system means retain all completed outputs. Counts below include NN controls, each shared across four settings.

| All 39 comparisons | Outputs | Matched pairs | CEO fit failures | Blocked predictions | 80 endpoints |
| --- | ---: | ---: | ---: | ---: | ---: |
| [German Credit](german-f.md) | 235/260 | 340/390 | 25 | 25 | [TSV](german-f-endpoints.tsv) |
| [COMPAS](compas-f.md) | 257/260 | 384/390 | 3 | 3 | [TSV](compas-f-endpoints.tsv) |
| [Taiwan Credit](taiwan-f.md) | 259/260 | 388/390 | 1 | 1 | [TSV](taiwan-f-endpoints.tsv) |
| [Adult Census](adult-f.md) | 260/260 | 390/390 | 0 | 0 | [TSV](adult-f-endpoints.tsv) |

On COMPAS, TO after the 50-epoch ADB model at weight 1.0 predicted the favorable outcome for every test row at seed 1003. That run has zero EO gap and 50% BA. The dataset pages list all near-constant decisions. The [event file](experiment-f-events.tsv) identifies exclusions and individual seeds with group recall loss.

## Reproduction

Run from the repository root in the reference environment on laptop A with campaign outputs, Experiment A reliability reports and Experiment C matrices available. The first command verifies all inputs before using matching estimates. Add `--recompute` to recalculate the intervals.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_f
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_f
```
