# Training-seed reliability on Taiwan Credit

[Experiment A overview](experiment-a-reliability.md) · [Full-precision results, seed exclusions and evidence](taiwan-a-reliability-84d98d9fdf7b4714.json)

The test set contains 6,000 held-out rows. Experiment A varies the training seed (1000–1029) on split `s0` with prediction seed 3000. The two resampling methods also hold their training draws fixed at sampler seed 5000. All frequencies are conditional on these choices and the observed test set.

Counts show events / evaluable seeds. A dagger (†) marks a valid-only result with missing predictions or undefined required metrics. **Fixed** gives the single outcome implied by the verified training path or the validation support rule. Its counts document repeated checks. A dash means no evaluable trials. An observed count of zero still gets an interval when the event can vary across training seeds. Brackets show pointwise 95% Wilson intervals in percent. Fixed events have no interval.

## Validation guard

The guard accepts CEO(ADB) only when the validation checks pass. Otherwise it selects RW-RF. The threshold τ is the minimum validation size for each group. Acceptance and fallback use all decisions. Among accepted candidates with both test results available, a **deterioration** means any lower balanced accuracy or higher equalized-odds gap than RW-RF. A fallback failure counts only when the guard selects that fallback. Thresholds reuse the same training seeds, so their counts cannot be pooled as independent trials.

| τ | Accepted | Fallback | Deterioration after acceptance | Failure after fallback selection |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 30/30 · 100.0% [88.6, 100.0] | 0/30 · 0.0% [0.0, 11.4] | 29/30 · 96.7% [83.3, 99.4] | — |
| 25 | 30/30 · 100.0% [88.6, 100.0] | 0/30 · 0.0% [0.0, 11.4] | 29/30 · 96.7% [83.3, 99.4] | — |
| 50 | 30/30 · 100.0% [88.6, 100.0] | 0/30 · 0.0% [0.0, 11.4] | 29/30 · 96.7% [83.3, 99.4] | — |
| 100 | 30/30 · 100.0% [88.6, 100.0] | 0/30 · 0.0% [0.0, 11.4] | 29/30 · 96.7% [83.3, 99.4] | — |

## Matched comparisons

Each row compares the first system with the comparator on matched seeds. **Joint improvement** requires a strictly smaller equalized-odds gap and a loss of at most 2 percentage points in balanced accuracy. **Recall deterioration** means favorable-class recall fell by more than 2 points in either group. Both events can occur on the same seed.

The linked evidence identifies which group lost recall on each affected seed and which test metric deteriorated after each affected guard acceptance. Group 1 is the reference group.

B and RW denote baseline and reweighted models. LR is logistic regression, RF a random forest, NN the neural-network control and ADB adversarial debiasing. RRS and URS use weighted and uniform resampling, respectively. EG denotes Exponentiated Gradient, CEO calibrated equalized odds and TO threshold optimization.

| Family | First system | Comparator | Joint improvement | Recall deterioration |
| --- | --- | --- | ---: | ---: |
| C1 | RW-LR | B-LR | Yes (fixed, 30/30) | No (fixed, 0/30) |
| C1 | RW-RF | B-RF | 18/30 · 60.0% [42.3, 75.4] | 0/30 · 0.0% [0.0, 11.4] |
| C1 | RW-XGBoost | B-XGBoost | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| C1 | RW-LightGBM | B-LightGBM | 30/30 · 100.0% [88.6, 100.0] | 0/30 · 0.0% [0.0, 11.4] |
| C1 | RW-TabNet | B-TabNet | 19/30 · 63.3% [45.5, 78.1] | 1/30 · 3.3% [0.6, 16.7] |
| C2 | ADB | NN | 6/30 · 20.0% [9.5, 37.3] | 1/30 · 3.3% [0.6, 16.7] |
| C3 | RRS-ADB | URS-ADB | 13/30 · 43.3% [27.4, 60.8] | 1/30 · 3.3% [0.6, 16.7] |
| C3 | RRS-ADB | ADB | 17/30 · 56.7% [39.2, 72.6] | 4/30 · 13.3% [5.3, 29.7] |
| C3 | URS-ADB | ADB | 15/30 · 50.0% [33.2, 66.8] | 2/30 · 6.7% [1.8, 21.3] |
| C4 | EG-LR | B-LR | Yes (fixed, 30/30) | No (fixed, 0/30) |
| C4 | EG-LR | RW-LR | No (fixed, 0/30) | No (fixed, 0/30) |
| C4 | EG-RF | B-RF | 16/30 · 53.3% [36.1, 69.8] | 0/30 · 0.0% [0.0, 11.4] |
| C4 | EG-RF | RW-RF | 11/30 · 36.7% [21.9, 54.5] | 0/30 · 0.0% [0.0, 11.4] |
| C5 | CEO(B-LR) | B-LR | No (fixed, 0/30) | No (fixed, 0/30) |
| C5 | TO(B-LR) | B-LR | Yes (fixed, 30/30) | Yes (fixed, 30/30) |
| C5 | CEO(RW-LR) | RW-LR | No (fixed, 0/30) | No (fixed, 0/30) |
| C5 | TO(RW-LR) | RW-LR | Yes (fixed, 30/30) | Yes (fixed, 30/30) |
| C5 | CEO(B-RF) | B-RF | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| C5 | TO(B-RF) | B-RF | 24/30 · 80.0% [62.7, 90.5] | 6/30 · 20.0% [9.5, 37.3] |
| C5 | CEO(RW-RF) | RW-RF | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| C5 | TO(RW-RF) | RW-RF | 22/30 · 73.3% [55.6, 85.8] | 11/30 · 36.7% [21.9, 54.5] |
| C5 | CEO(NN) | NN | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| C5 | TO(NN) | NN | 5/30 · 16.7% [7.3, 33.6] | 5/30 · 16.7% [7.3, 33.6] |
| C5 | CEO(ADB) | ADB | 2/30 · 6.7% [1.8, 21.3] | 0/30 · 0.0% [0.0, 11.4] |
| C5 | TO(ADB) | ADB | 18/30 · 60.0% [42.3, 75.4] | 5/30 · 16.7% [7.3, 33.6] |
| C6 | CEO(B-LR) | TO(B-LR) | No (fixed, 0/30) | No (fixed, 0/30) |
| C6 | CEO(RW-LR) | TO(RW-LR) | No (fixed, 0/30) | No (fixed, 0/30) |
| C6 | CEO(B-RF) | TO(B-RF) | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| C6 | CEO(RW-RF) | TO(RW-RF) | 0/30 · 0.0% [0.0, 11.4] | 1/30 · 3.3% [0.6, 16.7] |
| C6 | CEO(NN) | TO(NN) | 0/30 · 0.0% [0.0, 11.4] | 2/30 · 6.7% [1.8, 21.3] |
| C6 | CEO(ADB) | TO(ADB) | 0/30 · 0.0% [0.0, 11.4] | 4/30 · 13.3% [5.3, 29.7] |
| C7 | Guard[0] | CEO(ADB) | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| C7 | Guard[0] | RW-RF | 1/30 · 3.3% [0.6, 16.7] | 0/30 · 0.0% [0.0, 11.4] |
| C7 | Guard[25] | CEO(ADB) | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| C7 | Guard[25] | RW-RF | 1/30 · 3.3% [0.6, 16.7] | 0/30 · 0.0% [0.0, 11.4] |
| C7 | Guard[50] | CEO(ADB) | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| C7 | Guard[50] | RW-RF | 1/30 · 3.3% [0.6, 16.7] | 0/30 · 0.0% [0.0, 11.4] |
| C7 | Guard[100] | CEO(ADB) | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| C7 | Guard[100] | RW-RF | 1/30 · 3.3% [0.6, 16.7] | 0/30 · 0.0% [0.0, 11.4] |

## Fit and prediction failures

Each stage uses its own attempted count. A failed upstream fit can block a prediction request. Blocked requests are counted separately and excluded from prediction attempts. Each system appears once across comparisons. Guard choices are reported above.

| System | Failed fits / attempted | Failed predictions / attempted | Blocked predictions | Completed predictions |
| --- | ---: | ---: | ---: | ---: |
| RW-LR | No (fixed, 0/30) | No (fixed, 0/30) | 0 | 30 |
| B-LR | No (fixed, 0/30) | No (fixed, 0/30) | 0 | 30 |
| RW-RF | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] | 0 | 30 |
| B-RF | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] | 0 | 30 |
| RW-XGBoost | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] | 0 | 30 |
| B-XGBoost | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] | 0 | 30 |
| RW-LightGBM | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] | 0 | 30 |
| B-LightGBM | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] | 0 | 30 |
| RW-TabNet | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] | 0 | 30 |
| B-TabNet | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] | 0 | 30 |
| ADB | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] | 0 | 30 |
| NN | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] | 0 | 30 |
| RRS-ADB | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] | 0 | 30 |
| URS-ADB | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] | 0 | 30 |
| EG-LR | No (fixed, 0/30) | No (fixed, 0/30) | 0 | 30 |
| EG-RF | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] | 0 | 30 |
| CEO(B-LR) | No (fixed, 0/30) | No (fixed, 0/30) | 0 | 30 |
| TO(B-LR) | No (fixed, 0/30) | No (fixed, 0/30) | 0 | 30 |
| CEO(RW-LR) | No (fixed, 0/30) | No (fixed, 0/30) | 0 | 30 |
| TO(RW-LR) | No (fixed, 0/30) | No (fixed, 0/30) | 0 | 30 |
| CEO(B-RF) | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] | 0 | 30 |
| TO(B-RF) | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] | 0 | 30 |
| CEO(RW-RF) | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] | 0 | 30 |
| TO(RW-RF) | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] | 0 | 30 |
| CEO(NN) | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] | 0 | 30 |
| TO(NN) | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] | 0 | 30 |
| CEO(ADB) | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] | 0 | 30 |
| TO(ADB) | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] | 0 | 30 |

## Constant and near-constant decisions

Each system uses all its completed predictions, even when its comparator failed. A constant run predicts one class for every test row. Near-constant runs predict the less frequent class on strictly fewer than 2% of test rows and include constant runs.

| System | Constant | Near-constant |
| --- | ---: | ---: |
| RW-LR | No (fixed, 0/30) | No (fixed, 0/30) |
| B-LR | No (fixed, 0/30) | No (fixed, 0/30) |
| RW-RF | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| B-RF | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| RW-XGBoost | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| B-XGBoost | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| RW-LightGBM | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| B-LightGBM | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| RW-TabNet | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| B-TabNet | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| ADB | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| NN | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| RRS-ADB | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| URS-ADB | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| EG-LR | No (fixed, 0/30) | No (fixed, 0/30) |
| EG-RF | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(B-LR) | No (fixed, 0/30) | No (fixed, 0/30) |
| TO(B-LR) | No (fixed, 0/30) | No (fixed, 0/30) |
| CEO(RW-LR) | No (fixed, 0/30) | No (fixed, 0/30) |
| TO(RW-LR) | No (fixed, 0/30) | No (fixed, 0/30) |
| CEO(B-RF) | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| TO(B-RF) | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(RW-RF) | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| TO(RW-RF) | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(NN) | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| TO(NN) | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| CEO(ADB) | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| TO(ADB) | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| Guard[0] | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| Guard[25] | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| Guard[50] | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |
| Guard[100] | 0/30 · 0.0% [0.0, 11.4] | 0/30 · 0.0% [0.0, 11.4] |

Regenerate all reliability tables from the repository root in the reference environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reliability_a
```
