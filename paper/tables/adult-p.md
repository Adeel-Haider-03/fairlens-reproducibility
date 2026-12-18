# Adult Census · Experiment P

[T4 overview](experiment-p.md) · [Spread plot](../figures/experiment-p-spread.png) · [All 80 endpoints](adult-p-endpoints.tsv) · [Reliability events](experiment-p-events.tsv) · [Differences by seed](experiment-p-differences.tsv) · [Results and receipts](adult-p-dc1f79e4ca72416f.json)

Experiment P holds the split (s0, seed 2000), training seed (1000), fitted states and test rows fixed. Only the prediction seed changes, from 3000 through 3029. The first seed is also the shared observation in Experiments A and B. Each dataset has 14 requested fits and six fixed comparators. No validation guard is used.

The test set contains 9,769 rows from 9,758 entities. Each fit uses one-hot encoding and includes the protected attribute.

B and RW denote baseline and reweighted training. LR is logistic regression, RF a random forest, NN the neural control and ADB adversarial debiasing. EG denotes Exponentiated Gradient, CEO calibrated equalized odds and TO threshold optimization. Parentheses identify the fitted parent.

## How much did each metric change?

Balanced accuracy (BA) and the equalized-odds gap (EO gap) are percentages. The gap is the larger absolute difference in group true-positive or false-positive rates. Higher BA and a smaller gap are preferable under the study criteria. Sample standard deviations (SDs) are in percentage points. Ranges show the smallest and largest observed values. Brackets on means show pointwise 95% percentile intervals from 10,000 draws of prediction seeds with replacement (NumPy PCG64, seed 4000). They condition on the successful fit and test sample and exclude training and split variation.

| System | Seeds | Mean BA | BA SD | BA range | Mean EO gap | Gap SD | Gap range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EG-LR | 30/30 | 75.96 [75.91, 76.01] | 0.15 | 75.63–76.24 | 7.47 [6.88, 8.09] | 1.71 | 4.72–10.97 |
| EG-RF | 30/30 | 77.69 [77.69, 77.69] | 0.00 | 77.69–77.69 | 8.12 [8.12, 8.12] | 0.00 | 8.12–8.12 |
| CEO(B-LR) | 30/30 | 75.10 [75.07, 75.14] | 0.10 | 74.89–75.28 | 42.98 [42.22, 43.72] | 2.13 | 39.04–47.37 |
| TO(B-LR) | 30/30 | 76.51 [76.47, 76.55] | 0.11 | 76.26–76.82 | 1.75 [1.25, 2.32] | 1.53 | 0.34–6.01 |
| CEO(RW-LR) | 30/30 | 74.81 [74.77, 74.86] | 0.12 | 74.52–75.00 | 32.09 [31.18, 33.02] | 2.60 | 28.31–38.50 |
| TO(RW-LR) | 30/30 | 77.31 [77.27, 77.34] | 0.11 | 77.13–77.63 | 1.54 [1.14, 2.00] | 1.22 | 0.09–5.13 |
| CEO(B-RF) | 30/30 | 76.85 [76.80, 76.89] | 0.12 | 76.59–77.05 | 37.84 [36.95, 38.77] | 2.61 | 33.65–43.83 |
| TO(B-RF) | 30/30 | 74.28 [74.25, 74.31] | 0.08 | 74.12–74.44 | 2.44 [1.94, 2.94] | 1.43 | 0.42–5.87 |
| CEO(RW-RF) | 30/30 | 76.63 [76.59, 76.68] | 0.12 | 76.37–76.85 | 37.97 [37.10, 38.89] | 2.57 | 34.15–43.87 |
| TO(RW-RF) | 30/30 | 73.34 [73.31, 73.37] | 0.08 | 73.17–73.48 | 2.00 [1.62, 2.38] | 1.08 | 0.40–3.91 |
| CEO(NN) | 30/30 | 77.27 [77.23, 77.31] | 0.12 | 76.97–77.44 | 43.01 [42.15, 43.89] | 2.51 | 39.09–49.28 |
| TO(NN) | 30/30 | 75.68 [75.64, 75.72] | 0.11 | 75.43–75.90 | 3.64 [2.92, 4.35] | 2.01 | 0.17–7.51 |
| CEO(ADB) | 30/30 | 76.28 [76.23, 76.32] | 0.12 | 76.05–76.46 | 40.41 [39.53, 41.30] | 2.50 | 36.21–45.93 |
| TO(ADB) | 30/30 | 74.28 [74.25, 74.31] | 0.09 | 74.14–74.50 | 1.68 [1.19, 2.23] | 1.48 | 0.08–5.21 |

## Fits, prediction attempts and decisions

One fit supplies all 30 requests for a system. Failures in the prediction column use attempted predictions as their denominator. Vector counts compare the complete test set across completed seeds. A changed row received both labels across seeds. A constant prediction gives all rows the same label within one seed. Near constant means fewer than 2% of rows received the less frequent label and includes constant predictions.

| System | Failed fits | Blocked | Prediction failures | Score vectors | Decision vectors | Changed rows | Constant | Near constant |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EG-LR | 0 | 0 | 0/30 | 1 | 30 | 593 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| EG-RF | 0 | 0 | 0/30 | 1 | 1 | 0 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(B-LR) | 0 | 0 | 0/30 | 30 | 30 | 142 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| TO(B-LR) | 0 | 0 | 0/30 | 1 | 30 | 536 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(RW-LR) | 0 | 0 | 0/30 | 30 | 30 | 201 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| TO(RW-LR) | 0 | 0 | 0/30 | 1 | 30 | 607 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(B-RF) | 0 | 0 | 0/30 | 30 | 30 | 168 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| TO(B-RF) | 0 | 0 | 0/30 | 1 | 30 | 317 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(RW-RF) | 0 | 0 | 0/30 | 30 | 30 | 169 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| TO(RW-RF) | 0 | 0 | 0/30 | 1 | 30 | 446 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(NN) | 0 | 0 | 0/30 | 30 | 30 | 170 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| TO(NN) | 0 | 0 | 0/30 | 1 | 30 | 498 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(ADB) | 0 | 0 | 0/30 | 30 | 30 | 178 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| TO(ADB) | 0 | 0 | 0/30 | 1 | 30 | 472 | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |

## Fixed comparators

Each comparator has one fit and one prediction at seed 3000. The same output is reused for every comparison against it. Group 1 is the reference group.

| System | Attempted | Completed | Failed | BA | EO gap | Group 0 recall | Group 1 recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B-LR | 1 | 1 | 0 | 76.23 | 14.97 | 46.30 | 61.26 |
| RW-LR | 1 | 1 | 0 | 76.00 | 1.33 | 58.80 | 59.33 |
| B-RF | 1 | 1 | 0 | 78.00 | 9.11 | 56.02 | 65.13 |
| RW-RF | 1 | 1 | 0 | 77.74 | 10.07 | 54.63 | 64.70 |
| NN | 1 | 1 | 0 | 78.57 | 10.85 | 56.02 | 66.87 |
| ADB | 1 | 1 | 0 | 77.64 | 6.12 | 57.41 | 63.52 |

## Reliability across prediction seeds

**Joint improvement** requires a strictly smaller gap and at most two percentage points of BA loss. **Recall loss** means favorable-class recall fell by more than two points in either group. A seed can meet both criteria. Each cell shows events / evaluable seeds, the percentage and a pointwise 95% Wilson interval. A dash means no evaluable trial. A dagger (†) marks partial coverage. Fixed outcomes show the single guaranteed value and the number of checks, without a Wilson interval.

The frozen rules compare a uniform draw with the score (EG and TO) or the mixing rate (CEO), including equality. A draw of zero is allowed. Evaluating both ends of the draw range gives lower and upper labels for each row. These yield conservative bounds on confusion counts, recall, BA and gap. An event is labelled fixed only when its value follows from those bounds for every draw. An inconclusive bound leaves seed sensitivity unresolved, even if all 30 decision vectors agree.

### C4 · EG versus each fixed comparator in its model family

| System | Comparator | Pairs | Joint improvement | Recall loss |
| --- | --- | ---: | ---: | ---: |
| EG-LR | B-LR | 30/30 | 30/30 · 100.0% [88.6, 100.0] | 0/30 · 0.0% [0.0, 11.4] |
| EG-LR | RW-LR | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 30/30 · 100.0% [88.6, 100.0] |
| EG-RF | B-RF | 30/30 | 30/30 · 100.0% [88.6, 100.0] | No (fixed, 0/30) |
| EG-RF | RW-RF | 30/30 | 30/30 · 100.0% [88.6, 100.0] | No (fixed, 0/30) |

### C5 · Postprocessors versus their actual fixed parents

| System | Comparator | Pairs | Joint improvement | Recall loss |
| --- | --- | ---: | ---: | ---: |
| CEO(B-LR) | B-LR | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 30/30 · 100.0% [88.6, 100.0] |
| TO(B-LR) | B-LR | 30/30 | 30/30 · 100.0% [88.6, 100.0] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(RW-LR) | RW-LR | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 30/30 · 100.0% [88.6, 100.0] |
| TO(RW-LR) | RW-LR | 30/30 | 15/30 · 50.0% [33.2, 66.8] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(B-RF) | B-RF | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 30/30 · 100.0% [88.6, 100.0] |
| TO(B-RF) | B-RF | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 30/30 · 100.0% [88.6, 100.0] |
| CEO(RW-RF) | RW-RF | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 30/30 · 100.0% [88.6, 100.0] |
| TO(RW-RF) | RW-RF | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 30/30 · 100.0% [88.6, 100.0] |
| CEO(NN) | NN | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 30/30 · 100.0% [88.6, 100.0] |
| TO(NN) | NN | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 30/30 · 100.0% [88.6, 100.0] |
| CEO(ADB) | ADB | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 30/30 · 100.0% [88.6, 100.0] |
| TO(ADB) | ADB | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 30/30 · 100.0% [88.6, 100.0] |

### C6 · CEO versus TO on the same parent and prediction seed

| System | Comparator | Pairs | Joint improvement | Recall loss |
| --- | --- | ---: | ---: | ---: |
| CEO(B-LR) | TO(B-LR) | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 30/30 · 100.0% [88.6, 100.0] |
| CEO(RW-LR) | TO(RW-LR) | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 30/30 · 100.0% [88.6, 100.0] |
| CEO(B-RF) | TO(B-RF) | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 30/30 · 100.0% [88.6, 100.0] |
| CEO(RW-RF) | TO(RW-RF) | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 30/30 · 100.0% [88.6, 100.0] |
| CEO(NN) | TO(NN) | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 30/30 · 100.0% [88.6, 100.0] |
| CEO(ADB) | TO(ADB) | 30/30 | 0/30 · 0.0% [0.0, 11.4] | 30/30 · 100.0% [88.6, 100.0] |

## Reading the downloads

The [endpoint table](adult-p-endpoints.tsv) gives seed values on their original scale, counts, quantiles and exclusions. Blank values are unavailable. Sampling an undefined metric invalidates a bootstrap draw. Only complete draws contribute to a valid-only interval, and log-DI requires positive group selection rates throughout. EG and TO scores are decision probabilities, so outcome Brier scores are unavailable for these systems.

The [differences](experiment-p-differences.tsv) subtract the comparator from the first system. The event indicators use exact ratios from confusion counts before rounding. The [event table](experiment-p-events.tsv) includes independent trial counts, exclusions, prediction failure intervals and the affected groups for recall losses. The JSON retains the decision bounds, DI cases, run identifiers and input checksums.

## Reproduction

Run in the reference environment from the repository root with the saved campaign, A reliability reports and B results in place. The first command verifies the attempts, replays predictions on both saved partitions and checks the shared cell before reusing a matching report. Add `--recompute` for fresh bootstrap calculations.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_p
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_p
```
