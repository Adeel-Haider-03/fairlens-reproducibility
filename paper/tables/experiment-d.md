# Experiment D · Does the method comparison depend on the predictors?

[Registered design](../../research/analysis_plan.md#6-procedures-by-experiment) · [Figure 5 · Four changes to individual systems](../figures/experiment-d-edges.png) · [All changes in comparisons by split](experiment-d-primary.tsv)

The design pairs one-hot and ordinal encoding with inclusion or exclusion of the binary protected attribute **A**. The reference uses one-hot encoding with A. All four conditions use the same ten splits within each dataset. Removing A excludes it from the predictors. The group remains available for mitigation and evaluation, and other predictors can still carry information about it. [Group definitions](../../research/configs/datasets/README.md) · [One-hot reference from Experiment B](experiment-b.md)

Balanced accuracy (BA) is better when higher. A smaller equalized-odds gap (EO gap) means a smaller maximum absolute group difference in true-positive or false-positive rates. Differences are in percentage points. Brackets show pointwise 95% percentile intervals from 10,000 split bootstrap draws (PCG64, seed 4000). The test sets overlap. Intervals describe variation under this partition procedure with training seed 1000 and prediction seed 3000 fixed. They provide no simultaneous coverage or estimate of variation across training seeds.

Each method comparison subtracts the second system from the first on the same split. **Change** subtracts the reference comparison from the alternative comparison on that split, then averages over splits where all four outputs exist. A positive BA change or a negative EO gap change shifts the comparison toward the first system. The individual systems can both get worse.

## T6 · Coverage across the four conditions

Each dataset has 32 systems, 39 comparisons and ten splits per condition. An edge changes one factor for a single system. Each of the three alternatives also has 39 comparisons against the reference. Counts below include the shared Experiment B reference once.

| Dataset | Changes | All endpoints | Systems | Within-condition pairs | Edges | Four-way matches | Failed fits | Blocked predictions |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [German Credit](german-d.md) | [F5](../figures/german-d-changes.png) | [TSV](german-d-endpoints.tsv) | 1,180/1,280 | 1,236/1,560 | 1,161/1,280 | 878/1,170 | 100 | 100 |
| [COMPAS](compas-d.md) | [F5](../figures/compas-d-changes.png) | [TSV](compas-d-endpoints.tsv) | 1,280/1,280 | 1,560/1,560 | 1,280/1,280 | 1,170/1,170 | 0 | 0 |
| [Taiwan Credit](taiwan-d.md) | [F5](../figures/taiwan-d-changes.png) | [TSV](taiwan-d-endpoints.tsv) | 1,280/1,280 | 1,560/1,560 | 1,280/1,280 | 1,170/1,170 | 0 | 0 |
| [Adult Census](adult-d.md) | [F5](../figures/adult-d-changes.png) | [TSV](adult-d-endpoints.tsv) | 1,278/1,280 | 1,556/1,560 | 1,276/1,280 | 1,166/1,170 | 2 | 2 |

Of 468 changes in comparisons, **418 have all ten splits**, 38 have partial coverage, and 12 have none. All missing outputs trace to failed calibrated equalized odds (CEO) fits. On German Credit CEO after adversarial debiasing failed on all ten splits under both ordinal conditions. On Adult Census, CEO after baseline logistic regression failed on splits s3 and s9 under ordinal encoding with A.

A dagger (†) marks an estimate conditional on fewer than ten completed splits. A dash means no value. At least two completed, metric-valid observations are needed for an interval. Split counts are descriptive. Failed fits and blocked predictions remain in the evidence even if a guard used a fallback. Values around 10⁻¹⁴ percentage points can reflect floating-point rounding.

## What changes when the baseline model loses access to A?

For baseline logistic regression with one-hot encoding, excluding A widened the average EO gap on COMPAS and narrowed it on the other three datasets. All four BA intervals included zero. Each row changes one input to the same model family on ten paired splits.

| Dataset | A | Splits | BA change | EO gap change |
| --- | --- | ---: | ---: | ---: |
| German Credit | Age > 25 | 10/10 | −0.40 [−1.27, +0.39] | −6.80 [−9.93, −3.69] |
| COMPAS | Race | 10/10 | −0.03 [−0.19, +0.14] | +0.93 [+0.44, +1.57] |
| Taiwan Credit | Sex | 10/10 | −0.05 [−0.12, +0.03] | −3.06 [−3.66, −2.39] |
| Adult Census | Race | 10/10 | −0.01 [−0.06, +0.05] | −3.04 [−3.99, −2.07] |

## How much does reweighing narrow the gap on COMPAS?

With one-hot encoding, removing the race indicator reduced the gap advantage of reweighing in every model family. In logistic regression the reduction was almost entirely lost. Each row compares reweighted training with the corresponding baseline on all ten splits. A positive gap change means the gap difference became less favorable to reweighing.

| Model | BA, with → without A | BA change | EO gap, with → without A | EO gap change |
| --- | ---: | ---: | ---: | ---: |
| LR | −0.96 → +0.05 | +1.02 [+0.71, +1.27] | −16.64 → −0.18 | +16.46 [+14.82, +17.96] |
| RF | −0.17 → −0.23 | −0.06 [−0.56, +0.41] | −4.32 → −0.91 | +3.41 [+2.53, +4.27] |
| XGBoost | −0.58 → −0.07 | +0.51 [−0.16, +1.22] | −10.49 → −1.19 | +9.29 [+7.42, +11.07] |
| LightGBM | −0.43 → −0.32 | +0.11 [−0.15, +0.37] | −12.93 → −0.86 | +12.07 [+10.29, +13.66] |
| TabNet | −0.72 → +0.07 | +0.79 [−0.09, +1.61] | −9.95 → +0.23 | +10.18 [+5.46, +14.28] |

For the baseline logistic model, removing A changed the EO gap by +0.93 [+0.44, +1.57] points. For the reweighted model, it changed the gap by +17.39 [+16.15, +18.55] points. The difference between these two changes explains the first row. LR denotes logistic regression and RF denotes random forest. [COMPAS results and guard decisions](compas-d.md) · [Cohort limitations](compas-d21.md)

## When does a smaller gap reflect a constant decision?

With ordinal predictors and the age indicator excluded, German Credit’s adversarial model predicted the favorable outcome for every test row on all ten splits. Both groups had true-positive and false-positive rates of 100%. This yields **zero EO gap and 50% BA**. The following table compares adversarial debiasing (ADB) with its neural control (NN).

| Predictors | Constant ADB | ADB BA (%) | ADB EO gap (%) | BA, ADB − NN | EO gap, ADB − NN |
| --- | ---: | ---: | ---: | ---: | ---: |
| One-hot with A | 0/10 | 57.64 [56.94, 58.33] | 57.61 [52.50, 63.24] | −11.06 [−12.82, −9.42] | +37.00 [+32.17, +42.13] |
| One-hot without A | 0/10 | 54.57 [53.01, 56.05] | 13.13 [9.83, 16.36] | −14.33 [−15.95, −12.80] | −1.71 [−7.31, +3.54] |
| Ordinal with A | 7/10 | 50.25 [50.00, 50.50] | 0.68 [0.00, 1.36] | −15.32 [−17.04, −13.58] | −14.26 [−19.27, −9.62] |
| Ordinal without A | 10/10 | 50.00 [50.00, 50.00] | 0.00 [0.00, 0.00] | −16.04 [−17.74, −14.38] | −15.14 [−20.41, −9.86] |

## How did the comparison with the neural control change?

Arrows show ADB minus NN under the reference condition and under each alternative. All twelve changes use the same ten split identities within each dataset. On Taiwan Credit, removing the sex indicator from one-hot predictors brought the gap difference close to zero. On Adult Census the gap advantage in the reference condition also diminished when both encoding and access changed.

| Dataset | Alternative | BA, ref → alt | BA change | EO gap, ref → alt | EO gap change |
| --- | --- | ---: | ---: | ---: | ---: |
| German Credit | One-hot without A | −11.06 → −14.33 | −3.27 [−4.61, −1.90] | +37.00 → −1.71 | −38.72 [−43.80, −33.49] |
| German Credit | Ordinal with A | −11.06 → −15.32 | −4.26 [−5.76, −2.77] | +37.00 → −14.26 | −51.26 [−57.14, −45.30] |
| German Credit | Ordinal without A | −11.06 → −16.04 | −4.98 [−6.44, −3.56] | +37.00 → −15.14 | −52.14 [−57.74, −46.62] |
| COMPAS | One-hot without A | +0.06 → −0.04 | −0.10 [−0.40, +0.15] | +2.63 → +0.35 | −2.29 [−3.88, −0.56] |
| COMPAS | Ordinal with A | +0.06 → −0.01 | −0.07 [−0.32, +0.17] | +2.63 → +2.33 | −0.30 [−1.57, +1.01] |
| COMPAS | Ordinal without A | +0.06 → +0.25 | +0.19 [−0.07, +0.45] | +2.63 → −0.19 | −2.82 [−4.30, −1.39] |
| Taiwan Credit | One-hot without A | −0.18 → +0.07 | +0.25 [−0.09, +0.63] | +4.16 → −0.05 | −4.21 [−8.17, −0.68] |
| Taiwan Credit | Ordinal with A | −0.18 → −0.24 | −0.07 [−0.26, +0.12] | +4.16 → +2.59 | −1.57 [−5.14, +1.06] |
| Taiwan Credit | Ordinal without A | −0.18 → −0.02 | +0.16 [−0.17, +0.52] | +4.16 → −0.19 | −4.35 [−8.33, −0.67] |
| Adult Census | One-hot without A | −0.53 → −0.34 | +0.19 [−0.02, +0.39] | −2.68 → −1.60 | +1.08 [−0.49, +2.57] |
| Adult Census | Ordinal with A | −0.53 → −0.40 | +0.12 [−0.42, +0.69] | −2.68 → −0.15 | +2.53 [−0.27, +5.39] |
| Adult Census | Ordinal without A | −0.53 → −0.17 | +0.35 [−0.35, +1.09] | −2.68 → +0.28 | +2.96 [+0.91, +5.19] |

## Did validation acceptance protect against worse test performance?

The guard chooses between CEO after ADB and a reweighted random forest. The entries show how often an accepted candidate had lower BA or a larger EO gap than the forest, divided by the number accepted. Thresholds 0 and 25 gave the same counts. At 50 and 100, the smaller German validation group of 38 always forced fallback. Counts elsewhere were unchanged. A dash means the guard accepted no candidate.

| Dataset at thresholds 0 and 25 | One-hot with A | One-hot without A | Ordinal with A | Ordinal without A |
| --- | ---: | ---: | ---: | ---: |
| German Credit | 3/3 | 1/1 | — | — |
| COMPAS | 9/10 | 9/10 | 10/10 | 8/10 |
| Taiwan Credit | 10/10 | 10/10 | 10/10 | 10/10 |
| Adult Census | 10/10 | 10/10 | 10/10 | 10/10 |

Each dataset page gives the full C1–C7 results and all four edges, with failure and guard accounting. Downloads preserve the original metric scale, including undefined values and valid bootstrap counts. The guard threshold and fallback analyses are also available for [Experiment A](experiment-a-c7.md) and [Experiment B](experiment-b.md).

## Reproduction

Run in the reference environment on laptop A from the repository root with the saved campaign and Experiment B reports in place. The first command verifies all inputs before reusing matching estimates. Add `--recompute` for new bootstrap calculations. The second command checks the linked results and redraws F5.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_d
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_d
```
