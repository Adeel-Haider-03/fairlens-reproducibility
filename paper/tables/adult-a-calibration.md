# Adult Census · Calibration of the inputs to CEO

[Experiment A calibration](experiment-a-calibration.md) · [Reliability diagrams](../figures/adult-a-calibration.png) · [Full results and input checksums](adult-a-calibration-120961325faf09f6.json)

[Individual runs](experiment-a-calibration-runs.tsv) · [Brier summaries](experiment-a-calibration-summary.tsv) · [Counts and coordinates for every bin](experiment-a-calibration-bins.tsv)

The six parent models supply favorable-outcome probabilities to calibrated equalized odds (CEO). Experiment A uses split s0, training seeds 1000–1029 and prediction seed 3000. The parent scores come before postprocessing. CEO uses validation scores and labels to fit its mixing rule. Test rows are held out from that step. All parent runs count, including those with a failed CEO fit.

The favorable outcome is **income above $50K**. Group 0 covers the other recorded race categories and group 1 covers the White category. [Dataset definitions and limitations](../../docs/phase0/dataset_verification.md)

B and RW denote baseline and reweighted training. LR is logistic regression and RF a random forest. NN is the neural control and ADB is adversarial debiasing. Group 1 is the reference group.

## Group coverage

| Partition | Group | Rows | Favorable | Favorable rate |
| --- | ---: | ---: | ---: | ---: |
| Validation | 0 | 1,416 | 216 | 15.25% |
| Validation | 1 | 8,352 | 2,121 | 25.40% |
| Test | 0 | 1,416 | 216 | 15.25% |
| Test | 1 | 8,353 | 2,122 | 25.40% |

Each parent uses these same rows. Repeated fits do not increase the number of observations.

## Probability errors across all 30 training seeds

The Brier score averages the squared difference between each original probability and the binary outcome. Lower values mean smaller probability errors. Discrimination and outcome prevalence also affect the [Brier score](https://scikit-learn.org/stable/modules/calibration.html), so it cannot establish calibration on its own. The diagrams show where predicted and observed rates differ.

Means give each parent run equal weight. Brackets show pointwise 95% percentile intervals from 10,000 draws of runs with replacement (NumPy PCG64, seed 4000). Validation and test rows stay fixed. These intervals describe training variation only. Both LR paths use deterministic preprocessing and the pinned L-BFGS solver. All 30 score and decision vectors agree within each LR model and partition. Fixed denotes one conditional value. The JSON includes the bootstrap checks for these models.

### Validation Brier scores

| Parent | Group 0 mean | Group 1 mean | Group 0 SD | Group 1 SD |
| --- | ---: | ---: | ---: | ---: |
| B-LR | 0.0773 fixed | 0.1061 fixed | 0.0000 | 0.0000 |
| RW-LR | 0.0782 fixed | 0.1062 fixed | 0.0000 | 0.0000 |
| B-RF | 0.0763 [0.0761, 0.0766] | 0.1079 [0.1077, 0.1080] | 0.0006 | 0.0003 |
| RW-RF | 0.0760 [0.0758, 0.0762] | 0.1079 [0.1078, 0.1080] | 0.0006 | 0.0003 |
| NN | 0.0768 [0.0765, 0.0771] | 0.1041 [0.1040, 0.1042] | 0.0009 | 0.0003 |
| ADB | 0.0809 [0.0801, 0.0817] | 0.1042 [0.1040, 0.1044] | 0.0024 | 0.0006 |

### Test Brier scores

| Parent | Group 0 mean | Group 1 mean | Group 0 SD | Group 1 SD |
| --- | ---: | ---: | ---: | ---: |
| B-LR | 0.0773 fixed | 0.1106 fixed | 0.0000 | 0.0000 |
| RW-LR | 0.0794 fixed | 0.1106 fixed | 0.0000 | 0.0000 |
| B-RF | 0.0734 [0.0732, 0.0737] | 0.1111 [0.1110, 0.1112] | 0.0006 | 0.0003 |
| RW-RF | 0.0733 [0.0731, 0.0735] | 0.1110 [0.1109, 0.1112] | 0.0006 | 0.0004 |
| NN | 0.0738 [0.0736, 0.0740] | 0.1075 [0.1073, 0.1077] | 0.0007 | 0.0005 |
| ADB | 0.0814 [0.0803, 0.0827] | 0.1074 [0.1072, 0.1077] | 0.0034 | 0.0006 |

## Do the average probabilities agree with the observed rates?

The differences below subtract the observed group rate from the mean score, in percentage points. Positive values indicate overprediction of the favorable outcome. Errors in individual bins can cancel in the average. The downloadable summary includes the means and empirical quantiles of the Brier scores as well as the mean probabilities.

| Parent | Validation group 0 | Validation group 1 | Test group 0 | Test group 1 |
| --- | ---: | ---: | ---: | ---: |
| B-LR | −1.47 | +0.49 | −0.91 | +0.53 |
| RW-LR | +2.48 | −0.34 | +3.35 | −0.31 |
| B-RF | −0.09 | +0.58 | −0.19 | +0.81 |
| RW-RF | +0.12 | +0.58 | +0.06 | +0.81 |
| NN | −1.78 | +0.24 | −1.27 | +0.31 |
| ADB | +3.02 | −1.62 | +3.91 | −1.59 |

## Reliability diagrams at seed 1000

The [plan](../../research/analysis_plan.md#4-endpoints) specifies ten bins for the reference fit (training seed 1000). We used equal widths. Each bin includes its lower edge and excludes its upper edge, except that the last includes 1. A score of 0.3 enters the bin starting at 0.3. Each point pairs the mean score with the observed favorable fraction in that bin. Above the diagonal the model underpredicted the favorable rate. Empty bins have zero rows, blank coordinates and no point. Small bins can give very unstable rates.

Of 240 bins, 0 are empty and 0 contain one to four rows.

![Adult Census validation and test reliability diagrams by group and parent](../figures/adult-a-calibration.png)

## Parent coverage and downstream failures

Each row represents 30 attempted parent fits, 30 completed parent predictions and 30 attempted CEO fits. A failed CEO fit blocks its prediction request. The links show the corresponding [C5 comparisons](experiment-a-c5.md).

| Parent | Parent runs | CEO fits failed | Blocked | CEO outputs | Failed training seeds |
| --- | ---: | ---: | ---: | ---: | ---: |
| [B-LR](adult-a-c5-ceo-b-lr.md) | 30 | 0 | 0 | 30 | — |
| [RW-LR](adult-a-c5-ceo-rw-lr.md) | 30 | 0 | 0 | 30 | — |
| [B-RF](adult-a-c5-ceo-b-rf.md) | 30 | 0 | 0 | 30 | — |
| [RW-RF](adult-a-c5-ceo-rw-rf.md) | 30 | 0 | 0 | 30 | — |
| [NN](adult-a-c5-ceo-nn.md) | 30 | 0 | 0 | 30 | — |
| [ADB](adult-a-c5-ceo-adb.md) | 30 | 0 | 0 | 30 | — |

## Reproduction

Run from the repository root in the reference environment with the saved campaign, linked A reliability and C5 reports, and B and P results available. Both commands use existing predictions.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.calibration_a
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_calibration
```
