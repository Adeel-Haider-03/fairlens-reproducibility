# German Credit · Calibration of the inputs to CEO

[Experiment A calibration](experiment-a-calibration.md) · [Reliability diagrams](../figures/german-a-calibration.png) · [Full results and input checksums](german-a-calibration-da5b7f645ee49490.json)

[Individual runs](experiment-a-calibration-runs.tsv) · [Brier summaries](experiment-a-calibration-summary.tsv) · [Counts and coordinates for every bin](experiment-a-calibration-bins.tsv)

The six parent models supply favorable-outcome probabilities to calibrated equalized odds (CEO). Experiment A uses split s0, training seeds 1000–1029 and prediction seed 3000. The parent scores come before postprocessing. CEO uses validation scores and labels to fit its mixing rule. Test rows are held out from that step. All parent runs count, including those with a failed CEO fit.

The favorable outcome is **good credit risk**. Group 0 covers applicants aged 25 or younger and group 1 covers applicants older than 25. [Dataset definitions and limitations](../../docs/phase0/dataset_verification.md)

B and RW denote baseline and reweighted training. LR is logistic regression and RF a random forest. NN is the neural control and ADB is adversarial debiasing. Group 1 is the reference group.

## Group coverage

| Partition | Group | Rows | Favorable | Favorable rate |
| --- | ---: | ---: | ---: | ---: |
| Validation | 0 | 38 | 22 | 57.89% |
| Validation | 1 | 162 | 118 | 72.84% |
| Test | 0 | 38 | 22 | 57.89% |
| Test | 1 | 162 | 118 | 72.84% |

Each parent uses these same rows. Repeated fits do not increase the number of observations.

## Probability errors across all 30 training seeds

The Brier score averages the squared difference between each original probability and the binary outcome. Lower values mean smaller probability errors. Discrimination and outcome prevalence also affect the [Brier score](https://scikit-learn.org/stable/modules/calibration.html), so it cannot establish calibration on its own. The diagrams show where predicted and observed rates differ.

Means give each parent run equal weight. Brackets show pointwise 95% percentile intervals from 10,000 draws of runs with replacement (NumPy PCG64, seed 4000). Validation and test rows stay fixed. These intervals describe training variation only. Both LR paths use deterministic preprocessing and the pinned L-BFGS solver. All 30 score and decision vectors agree within each LR model and partition. Fixed denotes one conditional value. The JSON includes the bootstrap checks for these models.

### Validation Brier scores

| Parent | Group 0 mean | Group 1 mean | Group 0 SD | Group 1 SD |
| --- | ---: | ---: | ---: | ---: |
| B-LR | 0.1715 fixed | 0.1576 fixed | 0.0000 | 0.0000 |
| RW-LR | 0.1824 fixed | 0.1577 fixed | 0.0000 | 0.0000 |
| B-RF | 0.1842 [0.1818, 0.1865] | 0.1633 [0.1624, 0.1641] | 0.0067 | 0.0025 |
| RW-RF | 0.1859 [0.1835, 0.1884] | 0.1634 [0.1624, 0.1645] | 0.0069 | 0.0030 |
| NN | 0.1543 [0.1527, 0.1561] | 0.1626 [0.1617, 0.1635] | 0.0048 | 0.0025 |
| ADB | 0.1703 [0.1633, 0.1781] | 0.1798 [0.1704, 0.1942] | 0.0212 | 0.0353 |

### Test Brier scores

| Parent | Group 0 mean | Group 1 mean | Group 0 SD | Group 1 SD |
| --- | ---: | ---: | ---: | ---: |
| B-LR | 0.2028 fixed | 0.1774 fixed | 0.0000 | 0.0000 |
| RW-LR | 0.2189 fixed | 0.1786 fixed | 0.0000 | 0.0000 |
| B-RF | 0.2050 [0.2022, 0.2079] | 0.1690 [0.1680, 0.1700] | 0.0082 | 0.0029 |
| RW-RF | 0.2030 [0.2005, 0.2055] | 0.1688 [0.1677, 0.1700] | 0.0072 | 0.0032 |
| NN | 0.2058 [0.2039, 0.2077] | 0.1677 [0.1670, 0.1683] | 0.0054 | 0.0018 |
| ADB | 0.2162 [0.2126, 0.2199] | 0.1841 [0.1745, 0.1992] | 0.0103 | 0.0375 |

## Do the average probabilities agree with the observed rates?

The differences below subtract the observed group rate from the mean score, in percentage points. Positive values indicate overprediction of the favorable outcome. Errors in individual bins can cancel in the average. The downloadable summary includes the means and empirical quantiles of the Brier scores as well as the mean probabilities.

| Parent | Validation group 0 | Validation group 1 | Test group 0 | Test group 1 |
| --- | ---: | ---: | ---: | ---: |
| B-LR | +2.00 | +1.02 | +5.99 | −0.90 |
| RW-LR | +10.33 | −0.83 | +14.09 | −2.58 |
| B-RF | +3.35 | −0.26 | +3.35 | −1.71 |
| RW-RF | +4.62 | −0.94 | +4.83 | −2.19 |
| NN | +2.22 | +2.32 | +5.59 | +0.06 |
| ADB | +4.50 | −0.89 | +8.02 | −2.70 |

## Reliability diagrams at seed 1000

The [plan](../../research/analysis_plan.md#4-endpoints) specifies ten bins for the reference fit (training seed 1000). We used equal widths. Each bin includes its lower edge and excludes its upper edge, except that the last includes 1. A score of 0.3 enters the bin starting at 0.3. Each point pairs the mean score with the observed favorable fraction in that bin. Above the diagonal the model underpredicted the favorable rate. Empty bins have zero rows, blank coordinates and no point. Small bins can give very unstable rates.

Of 240 bins, 37 are empty and 65 contain one to four rows.

![German Credit validation and test reliability diagrams by group and parent](../figures/german-a-calibration.png)

## Parent coverage and downstream failures

Each row represents 30 attempted parent fits, 30 completed parent predictions and 30 attempted CEO fits. A failed CEO fit blocks its prediction request. The links show the corresponding [C5 comparisons](experiment-a-c5.md).

| Parent | Parent runs | CEO fits failed | Blocked | CEO outputs | Failed training seeds |
| --- | ---: | ---: | ---: | ---: | ---: |
| [B-LR](german-a-c5-ceo-b-lr.md) | 30 | 0 | 0 | 30 | — |
| [RW-LR](german-a-c5-ceo-rw-lr.md) | 30 | 0 | 0 | 30 | — |
| [B-RF](german-a-c5-ceo-b-rf.md) | 30 | 17 | 17 | 13 | 1000, 1006, 1007, 1008, 1009, 1010, 1012, 1013, 1016, 1017, 1018, 1020, 1022, 1025, 1027, 1028, 1029 |
| [RW-RF](german-a-c5-ceo-rw-rf.md) | 30 | 14 | 14 | 16 | 1001, 1006, 1007, 1008, 1009, 1011, 1013, 1015, 1016, 1018, 1022, 1026, 1027, 1029 |
| [NN](german-a-c5-ceo-nn.md) | 30 | 0 | 0 | 30 | — |
| [ADB](german-a-c5-ceo-adb.md) | 30 | 1 | 1 | 29 | 1021 |

## Reproduction

Run from the repository root in the reference environment with the saved campaign, linked A reliability and C5 reports, and B and P results available. Both commands use existing predictions.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.calibration_a
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_calibration
```
