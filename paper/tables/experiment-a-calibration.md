# Experiment A · How well calibrated were the inputs to calibrated equalized odds?

[Individual runs](experiment-a-calibration-runs.tsv) · [Brier summaries](experiment-a-calibration-summary.tsv) · [Counts and coordinates for every bin](experiment-a-calibration-bins.tsv)

**The COMPAS baseline forest made large errors at both ends of its score range, even though the average score was close to the observed rate.** At training seed 1000, the average predicted probability of no recorded two-year recidivism in test group 0 was 53.26%. The observed rate was 52.00% (495 of 952). In the lowest bin the model underpredicted the favorable rate by 23.08 percentage points. In the highest bin it overpredicted by 23.29 points.

## What the group average hides

The rows below show the first and last bins of the same baseline forest at seed 1000. The final column subtracts the observed rate from the mean score in percentage points. The pattern appears in both partitions and both groups.

| COMPAS | Group | Score bin | Favorable / rows | Mean score | Observed | Difference |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Validation | 0 | [0, 0.1) | 36/120 | 3.96% | 30.00% | −26.04 |
| Validation | 0 | [0.9, 1] | 80/109 | 96.98% | 73.39% | +23.58 |
| Validation | 1 | [0, 0.1) | 11/32 | 5.04% | 34.38% | −29.33 |
| Validation | 1 | [0.9, 1] | 85/115 | 97.01% | 73.91% | +23.09 |
| Test | 0 | [0, 0.1) | 29/108 | 3.77% | 26.85% | −23.08 |
| Test | 0 | [0.9, 1] | 111/151 | 96.80% | 73.51% | +23.29 |
| Test | 1 | [0, 0.1) | 13/31 | 5.62% | 41.94% | −36.31 |
| Test | 1 | [0.9, 1] | 73/106 | 97.11% | 68.87% | +28.24 |

Group 1 is the source's Caucasian category. Group 0 combines the other recorded race categories. These are historical observations with [known timing limitations](compas-d21.md). The bins describe a single fit. [All COMPAS diagrams](../figures/compas-a-calibration.png)

## Four datasets and six parent models

The six parent models supply favorable-outcome probabilities to calibrated equalized odds (CEO). Experiment A uses split s0, training seeds 1000–1029 and prediction seed 3000. The parent scores come before postprocessing. CEO uses validation scores and labels to fit its mixing rule. Test rows are held out from that step. All parent runs count, including those with a failed CEO fit.

B and RW denote baseline and reweighted training. LR is logistic regression and RF a random forest. NN is the neural control and ADB is adversarial debiasing. Group 1 is the reference group.

The Brier score averages the squared difference between each original probability and the binary outcome. Lower values mean smaller probability errors. Discrimination and outcome prevalence also affect the [Brier score](https://scikit-learn.org/stable/modules/calibration.html), so it cannot establish calibration on its own. The diagrams show where predicted and observed rates differ.

Each dataset page contains 24 diagrams covering both partitions and both groups for every parent. The last two columns count bins across these diagrams. All nonempty bins are shown.

| Dataset tables | Reference fit | Parent runs | Failed CEO fits | Empty bins | Bins with 1–4 rows |
| --- | --- | ---: | ---: | ---: | ---: |
| [German Credit](german-a-calibration.md) | [Diagrams](../figures/german-a-calibration.png) | 180/180 | 32 | 37 | 65 |
| [COMPAS](compas-a-calibration.md) | [Diagrams](../figures/compas-a-calibration.png) | 180/180 | 0 | 0 | 12 |
| [Taiwan Credit](taiwan-a-calibration.md) | [Diagrams](../figures/taiwan-a-calibration.png) | 180/180 | 0 | 0 | 5 |
| [Adult Census](adult-a-calibration.md) | [Diagrams](../figures/adult-a-calibration.png) | 180/180 | 0 | 0 | 0 |

On German Credit, the comparison group has only 38 rows in each partition. All 32 CEO fit failures occurred on this dataset and each blocked one CEO prediction. The analysis retains all affected parent runs, including 17 B-RF, 14 RW-RF and one ADB run. [Postprocessing outcomes](experiment-a-c5.md)

The [plan](../../research/analysis_plan.md#4-endpoints) specifies ten bins for the reference fit (training seed 1000). We used equal widths. Each bin includes its lower edge and excludes its upper edge, except that the last includes 1. A score of 0.3 enters the bin starting at 0.3. Each point pairs the mean score with the observed favorable fraction in that bin. Above the diagonal the model underpredicted the favorable rate. Empty bins have zero rows, blank coordinates and no point. Small bins can give very unstable rates.

## Test Brier scores across training seeds

Means give each parent run equal weight. Brackets show pointwise 95% percentile intervals from 10,000 draws of runs with replacement (NumPy PCG64, seed 4000). Validation and test rows stay fixed. These intervals describe training variation only. Both LR paths use deterministic preprocessing and the pinned L-BFGS solver. All 30 score and decision vectors agree within each LR model and partition. Fixed denotes one conditional value. The JSON includes the bootstrap checks for these models.

### [German Credit](german-a-calibration.md)

The outcome is good credit risk. Group 0 covers applicants aged 25 or younger and group 1 covers applicants older than 25.

| Parent | Group 0 Brier | Group 1 Brier | Score − rate, group 0 (pp) | Score − rate, group 1 (pp) |
| --- | ---: | ---: | ---: | ---: |
| B-LR | 0.2028 fixed | 0.1774 fixed | +5.99 | −0.90 |
| RW-LR | 0.2189 fixed | 0.1786 fixed | +14.09 | −2.58 |
| B-RF | 0.2050 [0.2022, 0.2079] | 0.1690 [0.1680, 0.1700] | +3.35 | −1.71 |
| RW-RF | 0.2030 [0.2005, 0.2055] | 0.1688 [0.1677, 0.1700] | +4.83 | −2.19 |
| NN | 0.2058 [0.2039, 0.2077] | 0.1677 [0.1670, 0.1683] | +5.59 | +0.06 |
| ADB | 0.2162 [0.2126, 0.2199] | 0.1841 [0.1745, 0.1992] | +8.02 | −2.70 |

### [COMPAS](compas-a-calibration.md)

The outcome is no recorded two-year recidivism. Group 0 covers the other recorded race categories and group 1 covers the Caucasian category.

| Parent | Group 0 Brier | Group 1 Brier | Score − rate, group 0 (pp) | Score − rate, group 1 (pp) |
| --- | ---: | ---: | ---: | ---: |
| B-LR | 0.2176 fixed | 0.2228 fixed | +0.53 | +0.25 |
| RW-LR | 0.2187 fixed | 0.2256 fixed | +2.97 | −4.75 |
| B-RF | 0.2520 [0.2518, 0.2523] | 0.2757 [0.2752, 0.2762] | +1.07 | −1.44 |
| RW-RF | 0.2525 [0.2522, 0.2528] | 0.2779 [0.2773, 0.2785] | +1.91 | −2.50 |
| NN | 0.2145 [0.2144, 0.2147] | 0.2206 [0.2205, 0.2207] | +0.25 | +0.23 |
| ADB | 0.2167 [0.2149, 0.2191] | 0.2239 [0.2212, 0.2285] | +2.11 | −0.66 |

### [Taiwan Credit](taiwan-a-calibration.md)

The outcome is no default next month. Group 0 covers clients recorded as female and group 1 covers clients recorded as male.

| Parent | Group 0 Brier | Group 1 Brier | Score − rate, group 0 (pp) | Score − rate, group 1 (pp) |
| --- | ---: | ---: | ---: | ---: |
| B-LR | 0.1395 fixed | 0.1540 fixed | −0.11 | +0.08 |
| RW-LR | 0.1397 fixed | 0.1544 fixed | −1.26 | +1.81 |
| B-RF | 0.1334 [0.1333, 0.1336] | 0.1488 [0.1486, 0.1490] | −1.78 | −0.89 |
| RW-RF | 0.1333 [0.1332, 0.1335] | 0.1489 [0.1487, 0.1491] | −1.87 | −0.72 |
| NN | 0.1305 [0.1304, 0.1307] | 0.1456 [0.1455, 0.1458] | −0.11 | +0.09 |
| ADB | 0.1311 [0.1308, 0.1316] | 0.1462 [0.1458, 0.1467] | −0.72 | +0.57 |

### [Adult Census](adult-a-calibration.md)

The outcome is income above $50K. Group 0 covers the other recorded race categories and group 1 covers the White category.

| Parent | Group 0 Brier | Group 1 Brier | Score − rate, group 0 (pp) | Score − rate, group 1 (pp) |
| --- | ---: | ---: | ---: | ---: |
| B-LR | 0.0773 fixed | 0.1106 fixed | −0.91 | +0.53 |
| RW-LR | 0.0794 fixed | 0.1106 fixed | +3.35 | −0.31 |
| B-RF | 0.0734 [0.0732, 0.0737] | 0.1111 [0.1110, 0.1112] | −0.19 | +0.81 |
| RW-RF | 0.0733 [0.0731, 0.0735] | 0.1110 [0.1109, 0.1112] | +0.06 | +0.81 |
| NN | 0.0738 [0.0736, 0.0740] | 0.1075 [0.1073, 0.1077] | −1.27 | +0.31 |
| ADB | 0.0814 [0.0803, 0.0827] | 0.1074 [0.1072, 0.1077] | +3.91 | −1.59 |

The last two columns compare average predicted probability with the observed favorable fraction, in percentage points. For example, on German Credit RW-LR overpredicted group 0's favorable rate by 14.09 points on test rows and 10.33 points on validation rows. With only 38 rows per partition, neither difference establishes a population effect.

## What these diagnostics establish

The [calibrated equalized odds argument](https://proceedings.neurips.cc/paper_files/paper/2017/file/b8b9c74ac526fffbeb2d39ab038d1cd7-Paper.pdf) starts from scores calibrated within groups and considers a single error cost. The study's CEO implementation uses a weighted cost on validation probabilities. A successful fit means the mixing rule was feasible for those data. It gives no guarantee that the inputs were calibrated or that the thresholded test decisions equalized both error rates. The diagrams give a finite-sample check of that input assumption. Errors can also cancel within a bin.

The run file records the original group counts, means, Brier scores and downstream fit status. The summary file includes seed spread, quantiles, draw counts and conditional intervals. The bin file retains all ten positions, including empty ones. All three use probabilities on the 0–1 scale. Each dataset page links to the corresponding checksummed JSON evidence.

## Reproduction

Run from the repository root in the reference environment with the saved campaign, linked A reliability and C5 reports, and B and P results available. Both commands use existing predictions.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.calibration_a
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_calibration
```
