# T2 · Historical reconstruction and cumulative corrections

**RQ1** · Which results can be reconstructed, and what changes under the corrected protocol?

**240/384 archived FYP means matched at four decimals.** All baseline and reweighing means matched. ADB and the final policy matched only on German Credit. For the original paper, **0/96 comparable Table II entries matched** at that precision. The remaining 24 entries describe SMOTE, which Track L did not run.

## Archived FYP

Each cell counts matching means across four family labels and six endpoints. The same predictions can contribute to multiple cells. The endpoints are accuracy, balanced accuracy, statistical parity difference, disparate impact, average odds difference and signed equal opportunity difference.

| Dataset | Baseline | Reweighing | ADB | Final policy | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Adult Census | 24/24 | 24/24 | 0/24 | 0/24 | 48/96 |
| COMPAS | 24/24 | 24/24 | 0/24 | 0/24 | 48/96 |
| German Credit | 24/24 | 24/24 | 24/24 | 24/24 | 96/96 |
| Taiwan Credit | 24/24 | 24/24 | 0/24 | 0/24 | 48/96 |

The archived code rounded each seed to four decimals, averaged those values and rounded again. Rounding only once changes 26 of the 384 reconstructed means at reporting precision. The archived population SD matched in 248/384 cells. The cache preserves aggregates, so it cannot establish that the same individual predictions were made.

## Adult accuracy and the reported 96%

The original [Loganathan et al. paper](https://doi.org/10.1109/TENSYMP63728.2025.11145004) reports separate rows for Reweigh + ADB and Reweigh + ADB + CEO in [Table II, page 6](../../docs/phase2/t2_table_ii_2026-12-14.tsv). The cited 97.01% for XGBoost appears before CEO. The final row gives 96.57%. The reconstruction uses the historical guard for that final row.

Accuracy columns are proportions. The first reconstruction uses FYP rounding. The second rounds the full-precision five-index mean once. The last column subtracts the paper value from that second reconstruction in percentage points.

| Family | Stage | FYP | Rebuilt for FYP | Table II | Rebuilt for II | Δ vs II (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RF | ADB | 0.8512 | 0.8516 | 0.9631 | 0.8516 | -11.15 |
| RF | Final policy | 0.8389 | 0.8395 | 0.9599 | 0.8395 | -12.04 |
| XGBoost | ADB | 0.8512 | 0.8516 | 0.9701 | 0.8516 | -11.85 |
| XGBoost | Final policy | 0.8389 | 0.8395 | 0.9657 | 0.8395 | -12.62 |
| LightGBM | ADB | 0.8512 | 0.8516 | 0.9689 | 0.8516 | -11.73 |
| LightGBM | Final policy | 0.8389 | 0.8395 | 0.9621 | 0.8395 | -12.26 |
| TabNet | ADB | 0.8512 | 0.8516 | 0.9620 | 0.8516 | -11.04 |
| TabNet | Final policy | 0.8389 | 0.8395 | 0.9582 | 0.8395 | -11.87 |

None of these eight reconstructed accuracies reached 96%. With the same inputs the historical ADB fits its own classifier and ignores the base family’s weights. The Adult rows therefore repeat across family labels. The paper leaves its seed count, aggregation, split ratio, balancing procedure and integration of ADB and CEO underspecified. The discrepancies describe these implementations. Their cause is unknown and they do not establish leakage.

## Cumulative corrections

Each cell shows the final policy’s **balanced accuracy / equalized-odds gap**, both in percent, averaged over all five indices. Higher balanced accuracy and a smaller gap are favorable. The gap is the larger of the absolute group differences in true- and false-positive rates. The [system results](experiment-t2.tsv) also retain the baseline, reweighting, raw ADB and each of the three unguarded CEO candidates.

The historical positive class is adverse for COMPAS, German Credit and Taiwan. Step 1 makes it favorable. Adult uses the favorable outcome throughout. Signed differences use group 0 minus group 1. When the event changes, directional measures such as disparate impact answer a different question.

In German Credit, step 5 changes the reference group from age 25 or older to age over 25. Outside Germany this step reuses the step 4 outputs. Step 6 changes test membership, so the contrast across that step pairs indices only. Other adjacent comparisons share ordered test IDs. The steps accumulate in a fixed order and cannot isolate order-independent causal effects.

### Adult Census

| Step | RF | XGBoost | LightGBM | TabNet |
| --- | ---: | ---: | ---: | ---: |
| 0 · Historical | 72.83 / 9.78 | 72.83 / 9.78 | 72.83 / 9.78 | 72.83 / 9.78 |
| 1 · Favorable outcome | 72.83 / 9.78 | 72.83 / 9.78 | 72.83 / 9.78 | 72.83 / 9.78 |
| 2 · Training-only transforms | 72.67 / 9.99 | 72.67 / 9.99 | 72.67 / 9.99 | 72.67 / 9.99 |
| 3 · One protected copy and actual methods | 74.63 / 4.05 | 74.63 / 4.05 | 74.63 / 4.05 | 74.63 / 4.05 |
| 4 · Separate random seeds | 75.22 / 3.69 | 75.22 / 3.69 | 75.22 / 3.69 | 75.22 / 3.69 |
| 5 · German age definition | 75.22 / 3.69 | 75.22 / 3.69 | 75.22 / 3.69 | 75.22 / 3.69 |
| 6 · Joint 60/20/20 split | 74.31 / 6.34 | 74.31 / 6.34 | 74.31 / 6.34 | 74.31 / 6.34 |
| 7 · One-hot encoding | 75.38 / 1.75 | 75.38 / 1.75 | 75.38 / 1.75 | 75.38 / 1.75 |

Moving from the joint split to one-hot encoding changed Adult balanced accuracy by +1.07 [-1.10, +3.23] points and the gap by -4.59 [-11.85, +0.03] points. Brackets show exploratory pointwise 95% intervals over the five matched indices.

### COMPAS

| Step | RF | XGBoost | LightGBM | TabNet |
| --- | ---: | ---: | ---: | ---: |
| 0 · Historical | 63.76 / 22.53 | 63.76 / 22.53 | 63.76 / 22.53 | 63.76 / 22.53 |
| 1 · Favorable outcome | 64.43 / 14.53 | 64.43 / 14.53 | 64.43 / 14.53 | 64.43 / 14.53 |
| 2 · Training-only transforms | 64.43 / 14.53 | 64.43 / 14.53 | 64.43 / 14.53 | 64.43 / 14.53 |
| 3 · One protected copy and actual methods | 64.55 / 13.30 | 64.92 / 13.71 | 64.98 / 13.18 | 65.15 / 13.91 |
| 4 · Separate random seeds | 64.05 / 15.30 | 64.05 / 15.30 | 64.05 / 15.30 | 64.05 / 15.30 |
| 5 · German age definition | 64.05 / 15.30 | 64.05 / 15.30 | 64.05 / 15.30 | 64.05 / 15.30 |
| 6 · Joint 60/20/20 split | 63.61 / 16.09 | 63.61 / 16.09 | 63.61 / 16.09 | 63.61 / 16.09 |
| 7 · One-hot encoding | 64.74 / 15.52 | 64.74 / 15.52 | 64.74 / 15.52 | 64.74 / 15.52 |

### German Credit

| Step | RF | XGBoost | LightGBM | TabNet |
| --- | ---: | ---: | ---: | ---: |
| 0 · Historical | 65.60 / 11.68 | 66.89 / 12.85 | 68.25 / 9.19 | 60.16 / 69.22 |
| 1 · Favorable outcome | 65.97 / 11.92 | 66.89 / 12.85 | 68.25 / 9.19 | 39.84 / 69.22 |
| 2 · Training-only transforms | 65.97 / 11.92 | 66.89 / 12.85 | 68.25 / 9.19 | 39.84 / 69.22 |
| 3 · One protected copy and actual methods | 65.97 / 11.92 | 66.89 / 12.85 | 68.25 / 9.19 | 39.84 / 69.22 |
| 4 · Separate random seeds | 66.78 / 13.34 | 66.89 / 12.85 | 68.25 / 9.19 | 50.51 / 4.07 |
| 5 · German age definition | 67.60 / 7.59 | 67.79 / 9.92 | 66.92 / 7.89 | 50.51 / 4.87 |
| 6 · Joint 60/20/20 split | 67.31 / 15.49 | 68.98 / 14.65 | 69.69 / 14.25 | 50.38 / 6.59 |
| 7 · One-hot encoding | 66.60 / 17.64 | 69.62 / 18.69 | 68.50 / 20.27 | 50.60 / 8.71 |

The smaller validation group never reached the guard’s minimum of 50. Every German policy result is the reweighted model. In particular, the archived German final-row agreement comes from the reweighted fallback.

### Taiwan Credit

| Step | RF | XGBoost | LightGBM | TabNet |
| --- | ---: | ---: | ---: | ---: |
| 0 · Historical | 62.59 / 6.17 | 62.59 / 6.17 | 62.59 / 6.17 | 62.59 / 6.17 |
| 1 · Favorable outcome | 63.73 / 4.77 | 63.73 / 4.77 | 63.73 / 4.77 | 63.73 / 4.77 |
| 2 · Training-only transforms | 63.73 / 4.77 | 63.73 / 4.77 | 63.73 / 4.77 | 63.73 / 4.77 |
| 3 · One protected copy and actual methods | 63.53 / 4.62 | 63.53 / 4.62 | 63.53 / 4.62 | 63.53 / 4.62 |
| 4 · Separate random seeds | 63.01 / 4.76 | 63.01 / 4.76 | 63.01 / 4.76 | 63.01 / 4.76 |
| 5 · German age definition | 63.01 / 4.76 | 63.01 / 4.76 | 63.01 / 4.76 | 63.01 / 4.76 |
| 6 · Joint 60/20/20 split | 62.67 / 5.46 | 62.67 / 5.46 | 62.67 / 5.46 | 62.67 / 5.46 |
| 7 · One-hot encoding | 62.71 / 5.37 | 62.71 / 5.37 | 62.71 / 5.37 | 62.71 / 5.37 |

## Adult class balancing (D18)

D18 samples minority-class training rows with replacement at seed 6000 until the two classes have equal counts. It preserves the historical validation and test rows. Each balanced baseline is paired with its unbalanced baseline on the same model seed and split. Means are percentages. Changes are balanced minus unbalanced in percentage points with exploratory pointwise 95% intervals.

| Family | BA before | BA after | BA change | Gap before | Gap after | Gap change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RF | 77.52 | 79.37 | +1.85 [+1.72, +1.98] | 4.89 | 5.75 | +0.86 [-0.02, +1.39] |
| XGBoost | 79.87 | 83.82 | +3.95 [+3.60, +4.24] | 6.63 | 9.10 | +2.47 [+0.47, +4.47] |
| LightGBM | 79.77 | 84.06 | +4.28 [+3.73, +4.65] | 6.08 | 9.14 | +3.05 [+1.24, +5.08] |
| TabNet | 74.63 | 81.72 | +7.09 [+6.19, +8.00] | 8.12 | 11.17 | +3.05 [+0.54, +5.03] |

All four families gained mean balanced accuracy and had a wider mean equalized-odds gap. For RF the gap interval crosses zero. This branch tests one possible balancing rule under the historical preprocessing. It cannot identify the rule used in the original paper.

## Coverage and interpretation

The analysis checked 600 tasks and recomputed 3,500 distinct test metric records from the saved predictions. The 580 ladder tasks cover 640 memberships. The 60 shared memberships add no fits. The 20 D18 pairs are separate. The 4,080 resolved stages comprise 1,760 predictor outputs, 1,740 raw CEO candidates and 580 decisions.

The historical policy fell back to reweighing 164 times, including all 160 German decisions and four on COMPAS. The raw results include 480 candidates below the support gate and 360 with a mixing rate outside [0, 1]. These sets overlap. The policy selected none with out-of-range rates. Retaining these records documents historical behavior and does not validate the rates as probabilities.

Of 1,761 predictor attempts, one Taiwan LightGBM ADB worker was interrupted on joint split s3. Its three CEO requests and the guard were initially blocked. The [verified recovery](../../docs/phase2/legacy_completion_2026-12-14.json) contributed those five stages and one extra predictor launch. It reused both original LightGBM fits. No index was dropped.

The estimates condition on these datasets, partition rules and training assignments. Each system mean resamples five legacy indices. Contrasts resample matched indices and subtract the earlier value within each pair. Each uses 10,000 NumPy PCG64 draws at seed 4000 and linear percentile limits. Intervals are exploratory and pointwise. Overlapping test sets do not constitute independent cohorts.

## Reading the exports

- [System results](experiment-t2.tsv) cover 900 conditions × 80 endpoints, including the five observations s0–s4, sample SD, median, empirical quantiles, range and intervals. Legacy indices correspond to seeds 42–46. Columns named favorable in the evaluator refer to coded class 1. Use positive_outcome for its meaning. The columns for class 0 reverse accordingly.

- [Adjacent differences](experiment-t2-changes.tsv) cover 784 paired comparisons × seven endpoints. They include all three raw candidates. A zero on an aliased step is fixed by reuse. The [D18 differences](experiment-t2-d18.tsv) cover four families × 80 endpoints.

- [Source comparisons](experiment-t2-sources.tsv) contain every reported value, reconstructed mean, source precision, difference and comparability note for the mapped FYP stages and Table II.

- [Assignments](experiment-t2-assignments.tsv) identify each stage’s actual source, seed roles, test ID digest, prediction hashes and recovery status. Counts in the summary files refer to the condition on that row. Do not sum repeated endpoint or alias counts. Initially blocked children are counted separately from failed attempts.

Across the 72,000 system and endpoint combinations, 71,614 have full intervals, 338 have valid-only intervals and 48 have no interval. Blank observations retain a reason in undefined_reasons. Intervals with undefined draws are labelled valid_only and include valid and undefined draw counts. With fewer than two valid values the interval is omitted. Log-DI requires positive rates throughout. No offset was added to DI.

## Reproduction

[Evidence and checksums](t2-evidence-5ad9d2fe7a722f8a.json) · [Analysis plan](../../research/analysis_plan.md#6-procedures-by-experiment) · [Source limitations](../../docs/phase0/protocol_reconstruction.md)

From the repository root in the reference environment, run `python -B -m scripts.experiment_t2 --verify` to check the aggregate files and regenerate this page in memory. Run `python -B -m scripts.experiment_t2` on laptop A to rebuild from the private archive and saved predictions. Neither command fits a model.
