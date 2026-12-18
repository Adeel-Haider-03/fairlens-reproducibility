# COMPAS · Calibration of the inputs to CEO

[Experiment A calibration](experiment-a-calibration.md) · [Reliability diagrams](../figures/compas-a-calibration.png) · [Full results and input checksums](compas-a-calibration-9db582c8bdeb5a17.json)

[Individual runs](experiment-a-calibration-runs.tsv) · [Brier summaries](experiment-a-calibration-summary.tsv) · [Counts and coordinates for every bin](experiment-a-calibration-bins.tsv)

The six parent models supply favorable-outcome probabilities to calibrated equalized odds (CEO). Experiment A uses split s0, training seeds 1000–1029 and prediction seed 3000. The parent scores come before postprocessing. CEO uses validation scores and labels to fit its mixing rule. Test rows are held out from that step. All parent runs count, including those with a failed CEO fit.

The favorable outcome is **no recorded two-year recidivism**. Group 0 covers the other recorded race categories and group 1 covers the Caucasian category. [Dataset definitions and limitations](../../docs/phase0/dataset_verification.md)

B and RW denote baseline and reweighted training. LR is logistic regression and RF a random forest. NN is the neural control and ADB is adversarial debiasing. Group 1 is the reference group.

The original cohort includes age measures recorded after screening. This is a retrospective analysis. [COMPAS timing limitations](compas-d21.md)

## Group coverage

| Partition | Group | Rows | Favorable | Favorable rate |
| --- | ---: | ---: | ---: | ---: |
| Validation | 0 | 952 | 495 | 52.00% |
| Validation | 1 | 491 | 298 | 60.69% |
| Test | 0 | 952 | 495 | 52.00% |
| Test | 1 | 491 | 297 | 60.49% |

Each parent uses these same rows. Repeated fits do not increase the number of observations.

## Probability errors across all 30 training seeds

The Brier score averages the squared difference between each original probability and the binary outcome. Lower values mean smaller probability errors. Discrimination and outcome prevalence also affect the [Brier score](https://scikit-learn.org/stable/modules/calibration.html), so it cannot establish calibration on its own. The diagrams show where predicted and observed rates differ.

Means give each parent run equal weight. Brackets show pointwise 95% percentile intervals from 10,000 draws of runs with replacement (NumPy PCG64, seed 4000). Validation and test rows stay fixed. These intervals describe training variation only. Both LR paths use deterministic preprocessing and the pinned L-BFGS solver. All 30 score and decision vectors agree within each LR model and partition. Fixed denotes one conditional value. The JSON includes the bootstrap checks for these models.

### Validation Brier scores

| Parent | Group 0 mean | Group 1 mean | Group 0 SD | Group 1 SD |
| --- | ---: | ---: | ---: | ---: |
| B-LR | 0.2149 fixed | 0.2052 fixed | 0.0000 | 0.0000 |
| RW-LR | 0.2154 fixed | 0.2081 fixed | 0.0000 | 0.0000 |
| B-RF | 0.2607 [0.2604, 0.2610] | 0.2652 [0.2647, 0.2657] | 0.0009 | 0.0015 |
| RW-RF | 0.2612 [0.2609, 0.2615] | 0.2670 [0.2664, 0.2675] | 0.0009 | 0.0016 |
| NN | 0.2145 [0.2144, 0.2147] | 0.2019 [0.2018, 0.2020] | 0.0004 | 0.0003 |
| ADB | 0.2164 [0.2148, 0.2186] | 0.2052 [0.2022, 0.2105] | 0.0055 | 0.0132 |

### Test Brier scores

| Parent | Group 0 mean | Group 1 mean | Group 0 SD | Group 1 SD |
| --- | ---: | ---: | ---: | ---: |
| B-LR | 0.2176 fixed | 0.2228 fixed | 0.0000 | 0.0000 |
| RW-LR | 0.2187 fixed | 0.2256 fixed | 0.0000 | 0.0000 |
| B-RF | 0.2520 [0.2518, 0.2523] | 0.2757 [0.2752, 0.2762] | 0.0006 | 0.0014 |
| RW-RF | 0.2525 [0.2522, 0.2528] | 0.2779 [0.2773, 0.2785] | 0.0008 | 0.0016 |
| NN | 0.2145 [0.2144, 0.2147] | 0.2206 [0.2205, 0.2207] | 0.0004 | 0.0004 |
| ADB | 0.2167 [0.2149, 0.2191] | 0.2239 [0.2212, 0.2285] | 0.0060 | 0.0113 |

## Do the average probabilities agree with the observed rates?

The differences below subtract the observed group rate from the mean score, in percentage points. Positive values indicate overprediction of the favorable outcome. Errors in individual bins can cancel in the average. The downloadable summary includes the means and empirical quantiles of the Brier scores as well as the mean probabilities.

| Parent | Validation group 0 | Validation group 1 | Test group 0 | Test group 1 |
| --- | ---: | ---: | ---: | ---: |
| B-LR | −1.15 | −0.37 | +0.53 | +0.25 |
| RW-LR | +1.32 | −5.27 | +2.97 | −4.75 |
| B-RF | −0.83 | −0.88 | +1.07 | −1.44 |
| RW-RF | +0.06 | −1.86 | +1.91 | −2.50 |
| NN | −1.05 | −0.49 | +0.25 | +0.23 |
| ADB | +0.92 | −1.34 | +2.11 | −0.66 |

## Reliability diagrams at seed 1000

The [plan](../../research/analysis_plan.md#4-endpoints) specifies ten bins for the reference fit (training seed 1000). We used equal widths. Each bin includes its lower edge and excludes its upper edge, except that the last includes 1. A score of 0.3 enters the bin starting at 0.3. Each point pairs the mean score with the observed favorable fraction in that bin. Above the diagonal the model underpredicted the favorable rate. Empty bins have zero rows, blank coordinates and no point. Small bins can give very unstable rates.

Of 240 bins, 0 are empty and 12 contain one to four rows.

![COMPAS validation and test reliability diagrams by group and parent](../figures/compas-a-calibration.png)

## Parent coverage and downstream failures

Each row represents 30 attempted parent fits, 30 completed parent predictions and 30 attempted CEO fits. A failed CEO fit blocks its prediction request. The links show the corresponding [C5 comparisons](experiment-a-c5.md).

| Parent | Parent runs | CEO fits failed | Blocked | CEO outputs | Failed training seeds |
| --- | ---: | ---: | ---: | ---: | ---: |
| [B-LR](compas-a-c5-ceo-b-lr.md) | 30 | 0 | 0 | 30 | — |
| [RW-LR](compas-a-c5-ceo-rw-lr.md) | 30 | 0 | 0 | 30 | — |
| [B-RF](compas-a-c5-ceo-b-rf.md) | 30 | 0 | 0 | 30 | — |
| [RW-RF](compas-a-c5-ceo-rw-rf.md) | 30 | 0 | 0 | 30 | — |
| [NN](compas-a-c5-ceo-nn.md) | 30 | 0 | 0 | 30 | — |
| [ADB](compas-a-c5-ceo-adb.md) | 30 | 0 | 0 | 30 | — |

## Reproduction

Run from the repository root in the reference environment with the saved campaign, linked A reliability and C5 reports, and B and P results available. Both commands use existing predictions.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.calibration_a
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_calibration
```
