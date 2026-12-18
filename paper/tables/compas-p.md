# COMPAS · Experiment P

[T4 overview](experiment-p.md) · [Spread plot](../figures/experiment-p-spread.png) · [All 80 endpoints](compas-p-endpoints.tsv) · [Reliability events](experiment-p-events.tsv) · [Differences by seed](experiment-p-differences.tsv) · [Results and receipts](compas-p-d93c730c9a852405.json)

Experiment P holds the split (s0, seed 2000), training seed (1000), fitted states and test rows fixed. Only the prediction seed changes, from 3000 through 3029. The first seed is also the shared observation in Experiments A and B. Each dataset has 14 requested fits and six fixed comparators. No validation guard is used.

The test set contains 1,443 rows from 1,443 entities. Each fit uses one-hot encoding and includes the protected attribute.

B and RW denote baseline and reweighted training. LR is logistic regression, RF a random forest, NN the neural control and ADB adversarial debiasing. EG denotes Exponentiated Gradient, CEO calibrated equalized odds and TO threshold optimization. Parentheses identify the fitted parent.

## How much did each metric change?

Balanced accuracy (BA) and the equalized-odds gap (EO gap) are percentages. The gap is the larger absolute difference in group true-positive or false-positive rates. Higher BA and a smaller gap are preferable under the study criteria. Sample standard deviations (SDs) are in percentage points. Ranges show the smallest and largest observed values. Brackets on means show pointwise 95% percentile intervals from 10,000 draws of prediction seeds with replacement (NumPy PCG64, seed 4000). They condition on the successful fit and test sample and exclude training and split variation.

| System | Seeds | Mean BA | BA SD | BA range | Mean EO gap | Gap SD | Gap range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EG-LR | 30/30 | 62.18 [61.90, 62.44] | 0.77 | 60.51–63.33 | 5.10 [4.50, 5.69] | 1.69 | 1.30–7.68 |
| EG-RF | 30/30 | 61.51 [61.44, 61.58] | 0.20 | 61.19–61.88 | 6.17 [5.90, 6.47] | 0.82 | 4.47–8.30 |
| CEO(B-LR) | 30/30 | 64.30 [64.17, 64.42] | 0.37 | 63.42–65.12 | 30.44 [29.76, 31.15] | 1.98 | 27.42–35.15 |
| TO(B-LR) | 30/30 | 63.16 [62.99, 63.33] | 0.49 | 62.14–64.12 | 5.86 [5.48, 6.25] | 1.10 | 4.18–8.55 |
| CEO(RW-LR) | 30/30 | 62.91 [62.81, 63.01] | 0.28 | 62.48–63.52 | 9.46 [8.91, 10.01] | 1.58 | 6.28–12.98 |
| TO(RW-LR) | 30/30 | 63.18 [63.06, 63.29] | 0.33 | 62.36–63.82 | 7.32 [7.10, 7.53] | 0.62 | 5.99–8.96 |
| CEO(B-RF) | 30/30 | 60.73 [60.61, 60.83] | 0.32 | 60.16–61.24 | 18.32 [17.74, 18.94] | 1.73 | 15.44–23.17 |
| TO(B-RF) | 30/30 | 59.13 [58.91, 59.37] | 0.66 | 57.67–60.34 | 5.13 [4.75, 5.52] | 1.10 | 3.10–7.88 |
| CEO(RW-RF) | 30/30 | 60.96 [60.87, 61.04] | 0.24 | 60.40–61.48 | 12.04 [11.56, 12.52] | 1.37 | 9.05–14.20 |
| TO(RW-RF) | 30/30 | 59.45 [59.24, 59.67] | 0.61 | 58.42–60.56 | 5.16 [4.77, 5.56] | 1.11 | 3.03–7.68 |
| CEO(NN) | 30/30 | 64.48 [64.37, 64.58] | 0.29 | 63.78–65.06 | 28.01 [27.41, 28.63] | 1.73 | 25.26–31.45 |
| TO(NN) | 30/30 | 63.69 [63.54, 63.84] | 0.43 | 62.86–64.59 | 6.00 [5.36, 6.68] | 1.86 | 3.10–11.18 |
| CEO(ADB) | 30/30 | 64.98 [64.91, 65.05] | 0.20 | 64.48–65.33 | 30.42 [30.04, 30.81] | 1.11 | 28.56–33.20 |
| TO(ADB) | 30/30 | 63.59 [63.48, 63.70] | 0.32 | 62.88–64.27 | 6.01 [5.54, 6.52] | 1.37 | 3.67–9.90 |

## Fits, prediction attempts and decisions

One fit supplies all 30 requests for a system. Failures in the prediction column use attempted predictions as their denominator. Vector counts compare the complete test set across completed seeds. A changed row received both labels across seeds. A constant prediction gives all rows the same label within one seed. Near constant means fewer than 2% of rows received the less frequent label and includes constant predictions.

| System | Failed fits | Blocked | Prediction failures | Score vectors | Decision vectors | Changed rows | Constant | Near constant |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EG-LR | 0 | 0 | 0/30 | 1 | 30 | 596 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| EG-RF | 0 | 0 | 0/30 | 1 | 30 | 203 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(B-LR) | 0 | 0 | 0/30 | 30 | 30 | 124 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| TO(B-LR) | 0 | 0 | 0/30 | 1 | 30 | 232 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(RW-LR) | 0 | 0 | 0/30 | 30 | 30 | 176 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| TO(RW-LR) | 0 | 0 | 0/30 | 1 | 30 | 205 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(B-RF) | 0 | 0 | 0/30 | 30 | 30 | 180 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| TO(B-RF) | 0 | 0 | 0/30 | 1 | 30 | 622 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(RW-RF) | 0 | 0 | 0/30 | 30 | 30 | 182 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| TO(RW-RF) | 0 | 0 | 0/30 | 1 | 30 | 752 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(NN) | 0 | 0 | 0/30 | 30 | 30 | 138 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| TO(NN) | 0 | 0 | 0/30 | 1 | 30 | 433 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(ADB) | 0 | 0 | 0/30 | 30 | 30 | 112 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| TO(ADB) | 0 | 0 | 0/30 | 1 | 30 | 388 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |

## Fixed comparators

Each comparator has one fit and one prediction at seed 3000. The same output is reused for every comparison against it. Group 1 is the reference group.

| System | Attempted | Completed | Failed | BA | EO gap | Group 0 recall | Group 1 recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B-LR | 1 | 1 | 0 | 64.99 | 20.20 | 73.33 | 83.50 |
| RW-LR | 1 | 1 | 0 | 63.15 | 7.54 | 78.59 | 71.04 |
| B-RF | 1 | 1 | 0 | 61.02 | 10.28 | 67.68 | 69.70 |
| RW-RF | 1 | 1 | 0 | 61.16 | 6.47 | 69.90 | 68.35 |
| NN | 1 | 1 | 0 | 64.91 | 20.63 | 72.32 | 79.80 |
| ADB | 1 | 1 | 0 | 65.21 | 27.02 | 71.72 | 82.83 |

## Reliability across prediction seeds

**Joint improvement** requires a strictly smaller gap and at most two percentage points of BA loss. **Recall loss** means favorable-class recall fell by more than two points in either group. A seed can meet both criteria. Each cell shows events / evaluable seeds, the percentage and a pointwise 95% Wilson interval. A dash means no evaluable trial. A dagger (†) marks partial coverage. Fixed outcomes show the single guaranteed value and the number of checks, without a Wilson interval.

The frozen rules compare a uniform draw with the score (EG and TO) or the mixing rate (CEO), including equality. A draw of zero is allowed. Evaluating both ends of the draw range gives lower and upper labels for each row. These yield conservative bounds on confusion counts, recall, BA and gap. An event is labelled fixed only when its value follows from those bounds for every draw. An inconclusive bound leaves seed sensitivity unresolved, even if all 30 decision vectors agree.

### C4 · EG versus each fixed comparator in its model family

| System | Comparator | Pairs | Joint improvement | Recall loss |
| --- | --- | ---: | ---: | ---: |
| EG-LR | B-LR | 30/30 | 7/30 · 23.3% [11.8, 40.9] | 30/30 · 100.0% [88.6, 100.0] |
| EG-LR | RW-LR | 30/30 | 26/30 · 86.7% [70.3, 94.7] | 30/30 · 100.0% [88.6, 100.0] |
| EG-RF | B-RF | 30/30 | 30/30 · 100.0% [88.6, 100.0] | 18/30 · 60.0% [42.3, 75.4] |
| EG-RF | RW-RF | 30/30 | 21/30 · 70.0% [52.1, 83.3] | 0/30 · 0.0% [0.0, 11.4] |

### C5 · Postprocessors versus their actual fixed parents

| System | Comparator | Pairs | Joint improvement | Recall loss |
| --- | --- | ---: | ---: | ---: |
| CEO(B-LR) | B-LR | 30/30 | 0/30 · 0.0% [0.0, 11.4] | No (fixed, 0/30) |
| TO(B-LR) | B-LR | 30/30 | 17/30 · 56.7% [39.2, 72.6] | 30/30 · 100.0% [88.6, 100.0] |
| CEO(RW-LR) | RW-LR | 30/30 | 2/30 · 6.7% [1.8, 21.3] | No (fixed, 0/30) |
| TO(RW-LR) | RW-LR | 30/30 | 20/30 · 66.7% [48.8, 80.8] | 15/30 · 50.0% [33.2, 66.8] |
| CEO(B-RF) | B-RF | 30/30 | 0/30 · 0.0% [0.0, 11.4] | No (fixed, 0/30) |
| TO(B-RF) | B-RF | 30/30 | 16/30 · 53.3% [36.1, 69.8] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(RW-RF) | RW-RF | 30/30 | 0/30 · 0.0% [0.0, 11.4] | No (fixed, 0/30) |
| TO(RW-RF) | RW-RF | 30/30 | 18/30 · 60.0% [42.3, 75.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(NN) | NN | 30/30 | 0/30 · 0.0% [0.0, 11.4] | No (fixed, 0/30) |
| TO(NN) | NN | 30/30 | 29/30 · 96.7% [83.3, 99.4] | 30/30 · 100.0% [88.6, 100.0] |
| CEO(ADB) | ADB | 30/30 | 0/30 · 0.0% [0.0, 11.4] | No (fixed, 0/30) |
| TO(ADB) | ADB | 30/30 | 26/30 · 86.7% [70.3, 94.7] | 30/30 · 100.0% [88.6, 100.0] |

### C6 · CEO versus TO on the same parent and prediction seed

| System | Comparator | Pairs | Joint improvement | Recall loss |
| --- | --- | ---: | ---: | ---: |
| CEO(B-LR) | TO(B-LR) | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 30/30 · 100.0% [88.6, 100.0] |
| CEO(RW-LR) | TO(RW-LR) | 30/30 | 2/30 · 6.7% [1.8, 21.3] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(B-RF) | TO(B-RF) | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 30/30 · 100.0% [88.6, 100.0] |
| CEO(RW-RF) | TO(RW-RF) | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 30/30 · 100.0% [88.6, 100.0] |
| CEO(NN) | TO(NN) | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 30/30 · 100.0% [88.6, 100.0] |
| CEO(ADB) | TO(ADB) | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 30/30 · 100.0% [88.6, 100.0] |

## Reading the downloads

The [endpoint table](compas-p-endpoints.tsv) gives seed values on their original scale, counts, quantiles and exclusions. Blank values are unavailable. Sampling an undefined metric invalidates a bootstrap draw. Only complete draws contribute to a valid-only interval, and log-DI requires positive group selection rates throughout. EG and TO scores are decision probabilities, so outcome Brier scores are unavailable for these systems.

The [differences](experiment-p-differences.tsv) subtract the comparator from the first system. The event indicators use exact ratios from confusion counts before rounding. The [event table](experiment-p-events.tsv) includes independent trial counts, exclusions, prediction failure intervals and the affected groups for recall losses. The JSON retains the decision bounds, DI cases, run identifiers and input checksums.

## Reproduction

Run in the reference environment from the repository root with the saved campaign, A reliability reports and B results in place. The first command verifies the attempts, replays predictions on both saved partitions and checks the shared cell before reusing a matching report. Add `--recompute` for fresh bootstrap calculations.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_p
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_p
```
