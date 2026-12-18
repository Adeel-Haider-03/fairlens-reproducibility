# Taiwan Credit · Calibration of the inputs to CEO

[Experiment A calibration](experiment-a-calibration.md) · [Reliability diagrams](../figures/taiwan-a-calibration.png) · [Full results and input checksums](taiwan-a-calibration-dcd882f0bfd194c9.json)

[Individual runs](experiment-a-calibration-runs.tsv) · [Brier summaries](experiment-a-calibration-summary.tsv) · [Counts and coordinates for every bin](experiment-a-calibration-bins.tsv)

The six parent models supply favorable-outcome probabilities to calibrated equalized odds (CEO). Experiment A uses split s0, training seeds 1000–1029 and prediction seed 3000. The parent scores come before postprocessing. CEO uses validation scores and labels to fit its mixing rule. Test rows are held out from that step. All parent runs count, including those with a failed CEO fit.

The favorable outcome is **no default next month**. Group 0 covers clients recorded as female and group 1 covers clients recorded as male. [Dataset definitions and limitations](../../docs/phase0/dataset_verification.md)

B and RW denote baseline and reweighted training. LR is logistic regression and RF a random forest. NN is the neural control and ADB is adversarial debiasing. Group 1 is the reference group.

## Group coverage

| Partition | Group | Rows | Favorable | Favorable rate |
| --- | ---: | ---: | ---: | ---: |
| Validation | 0 | 3,623 | 2,870 | 79.22% |
| Validation | 1 | 2,377 | 1,803 | 75.85% |
| Test | 0 | 3,622 | 2,870 | 79.24% |
| Test | 1 | 2,378 | 1,803 | 75.82% |

Each parent uses these same rows. Repeated fits do not increase the number of observations.

## Probability errors across all 30 training seeds

The Brier score averages the squared difference between each original probability and the binary outcome. Lower values mean smaller probability errors. Discrimination and outcome prevalence also affect the [Brier score](https://scikit-learn.org/stable/modules/calibration.html), so it cannot establish calibration on its own. The diagrams show where predicted and observed rates differ.

Means give each parent run equal weight. Brackets show pointwise 95% percentile intervals from 10,000 draws of runs with replacement (NumPy PCG64, seed 4000). Validation and test rows stay fixed. These intervals describe training variation only. Both LR paths use deterministic preprocessing and the pinned L-BFGS solver. All 30 score and decision vectors agree within each LR model and partition. Fixed denotes one conditional value. The JSON includes the bootstrap checks for these models.

### Validation Brier scores

| Parent | Group 0 mean | Group 1 mean | Group 0 SD | Group 1 SD |
| --- | ---: | ---: | ---: | ---: |
| B-LR | 0.1391 fixed | 0.1513 fixed | 0.0000 | 0.0000 |
| RW-LR | 0.1393 fixed | 0.1518 fixed | 0.0000 | 0.0000 |
| B-RF | 0.1323 [0.1321, 0.1325] | 0.1457 [0.1455, 0.1459] | 0.0005 | 0.0006 |
| RW-RF | 0.1323 [0.1322, 0.1324] | 0.1458 [0.1456, 0.1461] | 0.0004 | 0.0006 |
| NN | 0.1297 [0.1296, 0.1299] | 0.1411 [0.1409, 0.1413] | 0.0004 | 0.0006 |
| ADB | 0.1301 [0.1298, 0.1305] | 0.1416 [0.1412, 0.1421] | 0.0011 | 0.0013 |

### Test Brier scores

| Parent | Group 0 mean | Group 1 mean | Group 0 SD | Group 1 SD |
| --- | ---: | ---: | ---: | ---: |
| B-LR | 0.1395 fixed | 0.1540 fixed | 0.0000 | 0.0000 |
| RW-LR | 0.1397 fixed | 0.1544 fixed | 0.0000 | 0.0000 |
| B-RF | 0.1334 [0.1333, 0.1336] | 0.1488 [0.1486, 0.1490] | 0.0005 | 0.0005 |
| RW-RF | 0.1333 [0.1332, 0.1335] | 0.1489 [0.1487, 0.1491] | 0.0005 | 0.0006 |
| NN | 0.1305 [0.1304, 0.1307] | 0.1456 [0.1455, 0.1458] | 0.0004 | 0.0003 |
| ADB | 0.1311 [0.1308, 0.1316] | 0.1462 [0.1458, 0.1467] | 0.0012 | 0.0012 |

## Do the average probabilities agree with the observed rates?

The differences below subtract the observed group rate from the mean score, in percentage points. Positive values indicate overprediction of the favorable outcome. Errors in individual bins can cancel in the average. The downloadable summary includes the means and empirical quantiles of the Brier scores as well as the mean probabilities.

| Parent | Validation group 0 | Validation group 1 | Test group 0 | Test group 1 |
| --- | ---: | ---: | ---: | ---: |
| B-LR | −0.14 | +0.05 | −0.11 | +0.08 |
| RW-LR | −1.27 | +1.79 | −1.26 | +1.81 |
| B-RF | −1.33 | −0.73 | −1.78 | −0.89 |
| RW-RF | −1.39 | −0.55 | −1.87 | −0.72 |
| NN | +0.07 | +0.07 | −0.11 | +0.09 |
| ADB | −0.52 | +0.54 | −0.72 | +0.57 |

## Reliability diagrams at seed 1000

The [plan](../../research/analysis_plan.md#4-endpoints) specifies ten bins for the reference fit (training seed 1000). We used equal widths. Each bin includes its lower edge and excludes its upper edge, except that the last includes 1. A score of 0.3 enters the bin starting at 0.3. Each point pairs the mean score with the observed favorable fraction in that bin. Above the diagonal the model underpredicted the favorable rate. Empty bins have zero rows, blank coordinates and no point. Small bins can give very unstable rates.

Of 240 bins, 0 are empty and 5 contain one to four rows.

![Taiwan Credit validation and test reliability diagrams by group and parent](../figures/taiwan-a-calibration.png)

## Parent coverage and downstream failures

Each row represents 30 attempted parent fits, 30 completed parent predictions and 30 attempted CEO fits. A failed CEO fit blocks its prediction request. The links show the corresponding [C5 comparisons](experiment-a-c5.md).

| Parent | Parent runs | CEO fits failed | Blocked | CEO outputs | Failed training seeds |
| --- | ---: | ---: | ---: | ---: | ---: |
| [B-LR](taiwan-a-c5-ceo-b-lr.md) | 30 | 0 | 0 | 30 | — |
| [RW-LR](taiwan-a-c5-ceo-rw-lr.md) | 30 | 0 | 0 | 30 | — |
| [B-RF](taiwan-a-c5-ceo-b-rf.md) | 30 | 0 | 0 | 30 | — |
| [RW-RF](taiwan-a-c5-ceo-rw-rf.md) | 30 | 0 | 0 | 30 | — |
| [NN](taiwan-a-c5-ceo-nn.md) | 30 | 0 | 0 | 30 | — |
| [ADB](taiwan-a-c5-ceo-adb.md) | 30 | 0 | 0 | 30 | — |

## Reproduction

Run from the repository root in the reference environment with the saved campaign, linked A reliability and C5 reports, and B and P results available. Both commands use existing predictions.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.calibration_a
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_calibration
```
