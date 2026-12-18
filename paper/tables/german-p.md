# German Credit · Experiment P

[T4 overview](experiment-p.md) · [Spread plot](../figures/experiment-p-spread.png) · [All 80 endpoints](german-p-endpoints.tsv) · [Reliability events](experiment-p-events.tsv) · [Differences by seed](experiment-p-differences.tsv) · [Results and receipts](german-p-9d638c2ed3e66fc7.json)

Experiment P holds the split (s0, seed 2000), training seed (1000), fitted states and test rows fixed. Only the prediction seed changes, from 3000 through 3029. The first seed is also the shared observation in Experiments A and B. Each dataset has 14 requested fits and six fixed comparators. No validation guard is used.

The test set contains 200 rows from 200 entities. Each fit uses one-hot encoding and includes the protected attribute.

B and RW denote baseline and reweighted training. LR is logistic regression, RF a random forest, NN the neural control and ADB adversarial debiasing. EG denotes Exponentiated Gradient, CEO calibrated equalized odds and TO threshold optimization. Parentheses identify the fitted parent.

## How much did each metric change?

Balanced accuracy (BA) and the equalized-odds gap (EO gap) are percentages. The gap is the larger absolute difference in group true-positive or false-positive rates. Higher BA and a smaller gap are preferable under the study criteria. Sample standard deviations (SDs) are in percentage points. Ranges show the smallest and largest observed values. Brackets on means show pointwise 95% percentile intervals from 10,000 draws of prediction seeds with replacement (NumPy PCG64, seed 4000). They condition on the successful fit and test sample and exclude training and split variation.

| System | Seeds | Mean BA | BA SD | BA range | Mean EO gap | Gap SD | Gap range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EG-LR | 30/30 | 60.37 [59.85, 60.89] | 1.47 | 57.62–63.21 | 6.07 [4.93, 7.29] | 3.38 | 2.47–15.91 |
| EG-RF | 30/30 | 63.93 [63.93, 63.93] | 0.00 | 63.93–63.93 | 22.16 [22.16, 22.16] | 0.00 | 22.16–22.16 |
| CEO(B-LR) | 30/30 | 58.71 [58.21, 59.23] | 1.46 | 55.83–63.21 | 23.75 [22.31, 25.11] | 3.93 | 11.93–30.11 |
| TO(B-LR) | 30/30 | 61.50 [61.26, 61.74] | 0.69 | 60.00–62.86 | 8.01 [6.80, 9.21] | 3.48 | 1.14–13.71 |
| CEO(RW-LR) | 30/30 | 57.88 [57.35, 58.41] | 1.53 | 54.88–62.38 | 9.26 [8.07, 10.49] | 3.44 | 3.47–17.61 |
| TO(RW-LR) | 30/30 | 60.65 [60.40, 60.90] | 0.72 | 59.17–62.02 | 6.77 [5.70, 7.87] | 3.10 | 1.14–13.71 |
| CEO(B-RF) | 0/30 | — | — | — | — | — | — |
| TO(B-RF) | 30/30 | 67.13 [66.91, 67.34] | 0.60 | 65.24–68.45 | 7.59 [6.89, 8.38] | 2.12 | 4.16–12.50 |
| CEO(RW-RF) | 30/30 | 57.35 [57.18, 57.51] | 0.48 | 56.43–57.98 | 55.34 [54.96, 55.72] | 1.13 | 53.98–56.25 |
| TO(RW-RF) | 30/30 | 64.38 [64.09, 64.65] | 0.79 | 61.90–65.48 | 14.82 [13.47, 16.15] | 3.74 | 5.78–21.59 |
| CEO(NN) | 30/30 | 59.93 [59.42, 60.42] | 1.45 | 57.26–62.62 | 14.15 [13.77, 14.52] | 1.06 | 11.71–15.95 |
| TO(NN) | 30/30 | 61.46 [61.17, 61.76] | 0.86 | 60.00–63.21 | 15.08 [13.23, 16.95] | 5.33 | 5.11–23.86 |
| CEO(ADB) | 30/30 | 55.04 [54.88, 55.21] | 0.47 | 54.52–55.71 | 49.24 [48.86, 49.62] | 1.09 | 47.73–50.00 |
| TO(ADB) | 30/30 | 57.17 [56.84, 57.56] | 1.02 | 55.95–60.36 | 19.13 [16.97, 21.04] | 5.76 | 5.08–25.00 |

## Fits, prediction attempts and decisions

One fit supplies all 30 requests for a system. Failures in the prediction column use attempted predictions as their denominator. Vector counts compare the complete test set across completed seeds. A changed row received both labels across seeds. A constant prediction gives all rows the same label within one seed. Near constant means fewer than 2% of rows received the less frequent label and includes constant predictions.

| System | Failed fits | Blocked | Prediction failures | Score vectors | Decision vectors | Changed rows | Constant | Near constant |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EG-LR | 0 | 0 | 0/30 | 1 | 30 | 34 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| EG-RF | 0 | 0 | 0/30 | 1 | 1 | 0 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(B-LR) | 0 | 0 | 0/30 | 30 | 30 | 33 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| TO(B-LR) | 0 | 0 | 0/30 | 1 | 26 | 30 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(RW-LR) | 0 | 0 | 0/30 | 30 | 30 | 35 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| TO(RW-LR) | 0 | 0 | 0/30 | 1 | 27 | 30 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(B-RF) | 1 | 30 | — | 0 | 0 | — | — | — |
| TO(B-RF) | 0 | 0 | 0/30 | 1 | 25 | 24 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(RW-RF) | 0 | 0 | 0/30 | 30 | 14 | 18 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| TO(RW-RF) | 0 | 0 | 0/30 | 1 | 25 | 33 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(NN) | 0 | 0 | 0/30 | 30 | 30 | 31 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| TO(NN) | 0 | 0 | 0/30 | 1 | 27 | 21 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(ADB) | 0 | 0 | 0/30 | 30 | 4 | 2 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| TO(ADB) | 0 | 0 | 0/30 | 1 | 27 | 23 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |

CEO(B-RF) failed once. Its group 1 mixing probability was 1.00178133, above one. All 30 requests were blocked, so there are no prediction trials or intervals for that fit. Both comparisons involving this system are unavailable. TO(B-RF) retains all 30 outputs.

## Fixed comparators

Each comparator has one fit and one prediction at seed 3000. The same output is reused for every comparison against it. Group 1 is the reference group.

| System | Attempted | Completed | Failed | BA | EO gap | Group 0 recall | Group 1 recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B-LR | 1 | 1 | 0 | 62.86 | 5.11 | 81.82 | 86.44 |
| RW-LR | 1 | 1 | 0 | 62.02 | 9.66 | 86.36 | 85.59 |
| B-RF | 1 | 1 | 0 | 62.98 | 26.70 | 90.91 | 88.98 |
| RW-RF | 1 | 1 | 0 | 65.36 | 22.16 | 95.45 | 89.83 |
| NN | 1 | 1 | 0 | 62.38 | 10.86 | 77.27 | 88.14 |
| ADB | 1 | 1 | 0 | 55.36 | 47.73 | 77.27 | 99.15 |

## Reliability across prediction seeds

**Joint improvement** requires a strictly smaller gap and at most two percentage points of BA loss. **Recall loss** means favorable-class recall fell by more than two points in either group. A seed can meet both criteria. Each cell shows events / evaluable seeds, the percentage and a pointwise 95% Wilson interval. A dash means no evaluable trial. A dagger (†) marks partial coverage. Fixed outcomes show the single guaranteed value and the number of checks, without a Wilson interval.

The frozen rules compare a uniform draw with the score (EG and TO) or the mixing rate (CEO), including equality. A draw of zero is allowed. Evaluating both ends of the draw range gives lower and upper labels for each row. These yield conservative bounds on confusion counts, recall, BA and gap. An event is labelled fixed only when its value follows from those bounds for every draw. An inconclusive bound leaves seed sensitivity unresolved, even if all 30 decision vectors agree.

### C4 · EG versus each fixed comparator in its model family

| System | Comparator | Pairs | Joint improvement | Recall loss |
| --- | --- | ---: | ---: | ---: |
| EG-LR | B-LR | 30/30 | 6/30 · 20.0% [9.5, 37.3] | 18/30 · 60.0% [42.3, 75.4] |
| EG-LR | RW-LR | 30/30 | 15/30 · 50.0% [33.2, 66.8] | 17/30 · 56.7% [39.2, 72.6] |
| EG-RF | B-RF | 30/30 | 30/30 · 100.0% [88.6, 100.0] | 30/30 · 100.0% [88.6, 100.0] |
| EG-RF | RW-RF | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 30/30 · 100.0% [88.6, 100.0] |

### C5 · Postprocessors versus their actual fixed parents

| System | Comparator | Pairs | Joint improvement | Recall loss |
| --- | --- | ---: | ---: | ---: |
| CEO(B-LR) | B-LR | 30/30 | 0/30 · 0.0% [0.0, 11.4] | No (fixed, 0/30) |
| TO(B-LR) | B-LR | 30/30 | 6/30 · 20.0% [9.5, 37.3] | 5/30 · 16.7% [7.3, 33.6] |
| CEO(RW-LR) | RW-LR | 30/30 | 1/30 · 3.3% [0.6, 16.7] | No (fixed, 0/30) |
| TO(RW-LR) | RW-LR | 30/30 | 20/30 · 66.7% [48.8, 80.8] | 13/30 · 43.3% [27.4, 60.8] |
| CEO(B-RF) | B-RF | 0/30 | — | — |
| TO(B-RF) | B-RF | 30/30 | 30/30 · 100.0% [88.6, 100.0] | 30/30 · 100.0% [88.6, 100.0] |
| CEO(RW-RF) | RW-RF | 30/30 | 0/30 · 0.0% [0.0, 11.4] | No (fixed, 0/30) |
| TO(RW-RF) | RW-RF | 30/30 | 26/30 · 86.7% [70.3, 94.7] | 30/30 · 100.0% [88.6, 100.0] |
| CEO(NN) | NN | 30/30 | 0/30 · 0.0% [0.0, 11.4] | No (fixed, 0/30) |
| TO(NN) | NN | 30/30 | 4/30 · 13.3% [5.3, 29.7] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(ADB) | ADB | 30/30 | 0/30 · 0.0% [0.0, 11.4] | No (fixed, 0/30) |
| TO(ADB) | ADB | 30/30 | 30/30 · 100.0% [88.6, 100.0] | 30/30 · 100.0% [88.6, 100.0] |

### C6 · CEO versus TO on the same parent and prediction seed

| System | Comparator | Pairs | Joint improvement | Recall loss |
| --- | --- | ---: | ---: | ---: |
| CEO(B-LR) | TO(B-LR) | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 16/30 · 53.3% [36.1, 69.8] |
| CEO(RW-LR) | TO(RW-LR) | 30/30 | 6/30 · 20.0% [9.5, 37.3] | 10/30 · 33.3% [19.2, 51.2] |
| CEO(B-RF) | TO(B-RF) | 0/30 | — | — |
| CEO(RW-RF) | TO(RW-RF) | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(NN) | TO(NN) | 30/30 | 14/30 · 46.7% [30.2, 63.9] | 30/30 · 100.0% [88.6, 100.0] |
| CEO(ADB) | TO(ADB) | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 29/30 · 96.7% [83.3, 99.4] |

## Reading the downloads

The [endpoint table](german-p-endpoints.tsv) gives seed values on their original scale, counts, quantiles and exclusions. Blank values are unavailable. Sampling an undefined metric invalidates a bootstrap draw. Only complete draws contribute to a valid-only interval, and log-DI requires positive group selection rates throughout. EG and TO scores are decision probabilities, so outcome Brier scores are unavailable for these systems.

The [differences](experiment-p-differences.tsv) subtract the comparator from the first system. The event indicators use exact ratios from confusion counts before rounding. The [event table](experiment-p-events.tsv) includes independent trial counts, exclusions, prediction failure intervals and the affected groups for recall losses. The JSON retains the decision bounds, DI cases, run identifiers and input checksums.

## Reproduction

Run in the reference environment from the repository root with the saved campaign, A reliability reports and B results in place. The first command verifies the attempts, replays predictions on both saved partitions and checks the shared cell before reusing a matching report. Add `--recompute` for fresh bootstrap calculations.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_p
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_p
```
