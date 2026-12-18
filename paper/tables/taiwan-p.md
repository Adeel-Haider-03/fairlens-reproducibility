# Taiwan Credit · Experiment P

[T4 overview](experiment-p.md) · [Spread plot](../figures/experiment-p-spread.png) · [All 80 endpoints](taiwan-p-endpoints.tsv) · [Reliability events](experiment-p-events.tsv) · [Differences by seed](experiment-p-differences.tsv) · [Results and receipts](taiwan-p-07fd8fe3313f20b7.json)

Experiment P holds the split (s0, seed 2000), training seed (1000), fitted states and test rows fixed. Only the prediction seed changes, from 3000 through 3029. The first seed is also the shared observation in Experiments A and B. Each dataset has 14 requested fits and six fixed comparators. No validation guard is used.

The test set contains 6,000 rows from 6,000 entities. Each fit uses one-hot encoding and includes the protected attribute.

B and RW denote baseline and reweighted training. LR is logistic regression, RF a random forest, NN the neural control and ADB adversarial debiasing. EG denotes Exponentiated Gradient, CEO calibrated equalized odds and TO threshold optimization. Parentheses identify the fitted parent.

## How much did each metric change?

Balanced accuracy (BA) and the equalized-odds gap (EO gap) are percentages. The gap is the larger absolute difference in group true-positive or false-positive rates. Higher BA and a smaller gap are preferable under the study criteria. Sample standard deviations (SDs) are in percentage points. Ranges show the smallest and largest observed values. Brackets on means show pointwise 95% percentile intervals from 10,000 draws of prediction seeds with replacement (NumPy PCG64, seed 4000). They condition on the successful fit and test sample and exclude training and split variation.

| System | Seeds | Mean BA | BA SD | BA range | Mean EO gap | Gap SD | Gap range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EG-LR | 30/30 | 61.06 [61.06, 61.06] | 0.00 | 61.06–61.06 | 2.11 [2.11, 2.11] | 0.00 | 2.11–2.11 |
| EG-RF | 30/30 | 66.48 [66.48, 66.48] | 0.00 | 66.48–66.48 | 2.36 [2.36, 2.36] | 0.00 | 2.36–2.36 |
| CEO(B-LR) | 30/30 | 57.96 [57.87, 58.05] | 0.25 | 57.43–58.43 | 16.92 [16.61, 17.23] | 0.88 | 15.38–18.83 |
| TO(B-LR) | 30/30 | 66.01 [65.96, 66.05] | 0.14 | 65.72–66.26 | 1.25 [1.18, 1.32] | 0.20 | 0.97–1.68 |
| CEO(RW-LR) | 30/30 | 58.82 [58.76, 58.89] | 0.19 | 58.51–59.24 | 6.00 [5.76, 6.24] | 0.69 | 4.69–7.21 |
| TO(RW-LR) | 30/30 | 66.01 [65.96, 66.05] | 0.13 | 65.72–66.27 | 1.17 [1.11, 1.23] | 0.18 | 0.81–1.51 |
| CEO(B-RF) | 30/30 | 62.84 [62.75, 62.93] | 0.25 | 62.41–63.52 | 15.49 [15.15, 15.81] | 0.93 | 13.07–17.06 |
| TO(B-RF) | 30/30 | 67.33 [67.27, 67.38] | 0.16 | 67.00–67.59 | 0.84 [0.77, 0.91] | 0.21 | 0.51–1.24 |
| CEO(RW-RF) | 30/30 | 63.19 [63.10, 63.28] | 0.25 | 62.70–63.78 | 16.26 [15.95, 16.58] | 0.88 | 14.42–18.41 |
| TO(RW-RF) | 30/30 | 67.49 [67.43, 67.55] | 0.17 | 67.19–67.83 | 0.69 [0.60, 0.78] | 0.26 | 0.23–1.18 |
| CEO(NN) | 30/30 | 62.63 [62.55, 62.72] | 0.24 | 62.16–63.14 | 14.08 [13.77, 14.38] | 0.86 | 12.07–15.80 |
| TO(NN) | 30/30 | 64.69 [64.63, 64.74] | 0.16 | 64.32–65.02 | 2.83 [2.62, 3.04] | 0.59 | 1.36–4.02 |
| CEO(ADB) | 30/30 | 65.10 [65.05, 65.14] | 0.12 | 64.82–65.30 | 12.08 [11.87, 12.29] | 0.58 | 11.04–13.31 |
| TO(ADB) | 30/30 | 63.61 [63.55, 63.67] | 0.16 | 63.31–63.86 | 0.85 [0.73, 0.98] | 0.35 | 0.27–1.58 |

## Fits, prediction attempts and decisions

One fit supplies all 30 requests for a system. Failures in the prediction column use attempted predictions as their denominator. Vector counts compare the complete test set across completed seeds. A changed row received both labels across seeds. A constant prediction gives all rows the same label within one seed. Near constant means fewer than 2% of rows received the less frequent label and includes constant predictions.

| System | Failed fits | Blocked | Prediction failures | Score vectors | Decision vectors | Changed rows | Constant | Near constant |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EG-LR | 0 | 0 | 0/30 | 1 | 1 | 0 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| EG-RF | 0 | 0 | 0/30 | 1 | 1 | 0 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(B-LR) | 0 | 0 | 0/30 | 30 | 30 | 231 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| TO(B-LR) | 0 | 0 | 0/30 | 1 | 30 | 1188 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(RW-LR) | 0 | 0 | 0/30 | 30 | 30 | 263 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| TO(RW-LR) | 0 | 0 | 0/30 | 1 | 30 | 1222 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(B-RF) | 0 | 0 | 0/30 | 30 | 30 | 439 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| TO(B-RF) | 0 | 0 | 0/30 | 1 | 30 | 894 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(RW-RF) | 0 | 0 | 0/30 | 30 | 30 | 447 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| TO(RW-RF) | 0 | 0 | 0/30 | 1 | 30 | 372 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(NN) | 0 | 0 | 0/30 | 30 | 30 | 423 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| TO(NN) | 0 | 0 | 0/30 | 1 | 30 | 596 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(ADB) | 0 | 0 | 0/30 | 30 | 30 | 216 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| TO(ADB) | 0 | 0 | 0/30 | 1 | 30 | 180 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |

## Fixed comparators

Each comparator has one fit and one prediction at seed 3000. The same output is reused for every comparison against it. Group 1 is the reference group.

| System | Attempted | Completed | Failed | BA | EO gap | Group 0 recall | Group 1 recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B-LR | 1 | 1 | 0 | 61.20 | 4.34 | 98.01 | 96.39 |
| RW-LR | 1 | 1 | 0 | 60.84 | 1.96 | 97.46 | 96.95 |
| B-RF | 1 | 1 | 0 | 66.19 | 1.50 | 94.56 | 93.34 |
| RW-RF | 1 | 1 | 0 | 66.45 | 2.58 | 94.32 | 93.51 |
| NN | 1 | 1 | 0 | 65.81 | 1.35 | 94.91 | 93.57 |
| ADB | 1 | 1 | 0 | 65.46 | 10.17 | 93.59 | 95.62 |

## Reliability across prediction seeds

**Joint improvement** requires a strictly smaller gap and at most two percentage points of BA loss. **Recall loss** means favorable-class recall fell by more than two points in either group. A seed can meet both criteria. Each cell shows events / evaluable seeds, the percentage and a pointwise 95% Wilson interval. A dash means no evaluable trial. A dagger (†) marks partial coverage. Fixed outcomes show the single guaranteed value and the number of checks, without a Wilson interval.

The frozen rules compare a uniform draw with the score (EG and TO) or the mixing rate (CEO), including equality. A draw of zero is allowed. Evaluating both ends of the draw range gives lower and upper labels for each row. These yield conservative bounds on confusion counts, recall, BA and gap. An event is labelled fixed only when its value follows from those bounds for every draw. An inconclusive bound leaves seed sensitivity unresolved, even if all 30 decision vectors agree.

### C4 · EG versus each fixed comparator in its model family

| System | Comparator | Pairs | Joint improvement | Recall loss |
| --- | --- | ---: | ---: | ---: |
| EG-LR | B-LR | 30/30 | 30/30 · 100.0% [88.6, 100.0] | No (fixed, 0/30) |
| EG-LR | RW-LR | 30/30 | 0/30 · 0.0% [0.0, 11.4] | No (fixed, 0/30) |
| EG-RF | B-RF | 30/30 | 0/30 · 0.0% [0.0, 11.4] | No (fixed, 0/30) |
| EG-RF | RW-RF | 30/30 | 30/30 · 100.0% [88.6, 100.0] | No (fixed, 0/30) |

### C5 · Postprocessors versus their actual fixed parents

| System | Comparator | Pairs | Joint improvement | Recall loss |
| --- | --- | ---: | ---: | ---: |
| CEO(B-LR) | B-LR | 30/30 | 0/30 · 0.0% [0.0, 11.4] | No (fixed, 0/30) |
| TO(B-LR) | B-LR | 30/30 | 30/30 · 100.0% [88.6, 100.0] | 30/30 · 100.0% [88.6, 100.0] |
| CEO(RW-LR) | RW-LR | 30/30 | 0/30 · 0.0% [0.0, 11.4] | No (fixed, 0/30) |
| TO(RW-LR) | RW-LR | 30/30 | 30/30 · 100.0% [88.6, 100.0] | 30/30 · 100.0% [88.6, 100.0] |
| CEO(B-RF) | B-RF | 30/30 | 0/30 · 0.0% [0.0, 11.4] | No (fixed, 0/30) |
| TO(B-RF) | B-RF | 30/30 | 30/30 · 100.0% [88.6, 100.0] | 30/30 · 100.0% [88.6, 100.0] |
| CEO(RW-RF) | RW-RF | 30/30 | 0/30 · 0.0% [0.0, 11.4] | No (fixed, 0/30) |
| TO(RW-RF) | RW-RF | 30/30 | 30/30 · 100.0% [88.6, 100.0] | 23/30 · 76.7% [59.1, 88.2] |
| CEO(NN) | NN | 30/30 | 0/30 · 0.0% [0.0, 11.4] | No (fixed, 0/30) |
| TO(NN) | NN | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(ADB) | ADB | 30/30 | 0/30 · 0.0% [0.0, 11.4] | No (fixed, 0/30) |
| TO(ADB) | ADB | 30/30 | 21/30 · 70.0% [52.1, 83.3] | 0/30 · 0.0% [0.0, 11.4] |

### C6 · CEO versus TO on the same parent and prediction seed

| System | Comparator | Pairs | Joint improvement | Recall loss |
| --- | --- | ---: | ---: | ---: |
| CEO(B-LR) | TO(B-LR) | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(RW-LR) | TO(RW-LR) | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(B-RF) | TO(B-RF) | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(RW-RF) | TO(RW-RF) | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(NN) | TO(NN) | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(ADB) | TO(ADB) | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 29/30 · 96.7% [83.3, 99.4] |

## Reading the downloads

The [endpoint table](taiwan-p-endpoints.tsv) gives seed values on their original scale, counts, quantiles and exclusions. Blank values are unavailable. Sampling an undefined metric invalidates a bootstrap draw. Only complete draws contribute to a valid-only interval, and log-DI requires positive group selection rates throughout. EG and TO scores are decision probabilities, so outcome Brier scores are unavailable for these systems.

The [differences](experiment-p-differences.tsv) subtract the comparator from the first system. The event indicators use exact ratios from confusion counts before rounding. The [event table](experiment-p-events.tsv) includes independent trial counts, exclusions, prediction failure intervals and the affected groups for recall losses. The JSON retains the decision bounds, DI cases, run identifiers and input checksums.

## Reproduction

Run in the reference environment from the repository root with the saved campaign, A reliability reports and B results in place. The first command verifies the attempts, replays predictions on both saved partitions and checks the shared cell before reusing a matching report. Add `--recompute` for fresh bootstrap calculations.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_p
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_p
```
