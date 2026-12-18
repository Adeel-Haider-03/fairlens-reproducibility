# Experiment A reliability across training seeds

Experiment A varies the training seed (1000–1029) on split `s0` with prediction seed 3000. The two resampling methods also hold their training draws fixed at sampler seed 5000. All frequencies are conditional on these choices and the observed test set.

Each dataset links to its event counts, pointwise 95% Wilson intervals, exclusions and prediction evidence. The last two columns count systems with at least one such run, including guard outputs. Near-constant decisions include constant decisions and require a minority prediction share below 2%.

| Dataset | Test rows | Failed fits | Blocked predictions | Systems ever constant | Systems ever near-constant |
| --- | ---: | ---: | ---: | ---: | ---: |
| [German Credit](german-a-reliability.md) | 200 | 32 | 32 | 1 | 1 |
| [COMPAS](compas-a-reliability.md) | 1,443 | 0 | 0 | 0 | 0 |
| [Taiwan Credit](taiwan-a-reliability.md) | 6,000 | 0 | 0 | 0 | 0 |
| [Adult Census](adult-a-reliability.md) | 9,769 | 0 | 0 | 0 | 0 |

Counts show events / evaluable seeds. A dagger (†) marks a valid-only result with missing predictions or undefined required metrics. **Fixed** gives the single outcome implied by the verified training path or the validation support rule. Its counts document repeated checks. A dash means no evaluable trials. An observed count of zero still gets an interval when the event can vary across training seeds.

## Validation guard

The guard accepts CEO(ADB) only when the validation checks pass. Otherwise it selects RW-RF. The threshold τ is the minimum validation size for each group. Acceptance and fallback use all decisions. Among accepted candidates with both test results available, a **deterioration** means any lower balanced accuracy or higher equalized-odds gap than RW-RF. A fallback failure counts only when the guard selects that fallback. Thresholds reuse the same training seeds, so their counts cannot be pooled as independent trials.

| Dataset | τ | Accepted | Fallback | Deterioration after acceptance | Failure after fallback selection |
| --- | ---: | ---: | ---: | ---: | ---: |
| German Credit | 0 | 25/30 | 5/30 | 25/25 | 0/5 |
| German Credit | 25 | 25/30 | 5/30 | 25/25 | 0/5 |
| German Credit | 50 | No (fixed, 0/30) | Yes (fixed, 30/30) | — | 0/30 |
| German Credit | 100 | No (fixed, 0/30) | Yes (fixed, 30/30) | — | 0/30 |
| COMPAS | 0 | 29/30 | 1/30 | 29/29 | 0/1 |
| COMPAS | 25 | 29/30 | 1/30 | 29/29 | 0/1 |
| COMPAS | 50 | 29/30 | 1/30 | 29/29 | 0/1 |
| COMPAS | 100 | 29/30 | 1/30 | 29/29 | 0/1 |
| Taiwan Credit | 0 | 30/30 | 0/30 | 29/30 | — |
| Taiwan Credit | 25 | 30/30 | 0/30 | 29/30 | — |
| Taiwan Credit | 50 | 30/30 | 0/30 | 29/30 | — |
| Taiwan Credit | 100 | 30/30 | 0/30 | 29/30 | — |
| Adult Census | 0 | 30/30 | 0/30 | 30/30 | — |
| Adult Census | 25 | 30/30 | 0/30 | 30/30 | — |
| Adult Census | 50 | 30/30 | 0/30 | 30/30 | — |
| Adult Census | 100 | 30/30 | 0/30 | 30/30 | — |

## Matched comparisons

Each row compares the first system with the comparator on matched seeds. **Joint improvement** requires a strictly smaller equalized-odds gap and a loss of at most 2 percentage points in balanced accuracy. **Recall deterioration** means favorable-class recall fell by more than 2 points in either group. Both events can occur on the same seed.

B and RW denote baseline and reweighted models. LR is logistic regression, RF a random forest, NN the neural-network control and ADB adversarial debiasing. RRS and URS use weighted and uniform resampling, respectively. EG denotes Exponentiated Gradient, CEO calibrated equalized odds and TO threshold optimization.

### Joint improvement

| Family | First system | Comparator | German Credit | COMPAS | Taiwan Credit | Adult Census |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| C1 | RW-LR | B-LR | No (fixed, 0/30) | Yes (fixed, 30/30) | Yes (fixed, 30/30) | Yes (fixed, 30/30) |
| C1 | RW-RF | B-RF | 14/30 | 30/30 | 18/30 | 15/30 |
| C1 | RW-XGBoost | B-XGBoost | 0/30 | 30/30 | 0/30 | 30/30 |
| C1 | RW-LightGBM | B-LightGBM | 30/30 | 30/30 | 30/30 | 30/30 |
| C1 | RW-TabNet | B-TabNet | 11/30 | 30/30 | 19/30 | 17/30 |
| C2 | ADB | NN | 7/30 | 14/30 | 6/30 | 17/30 |
| C3 | RRS-ADB | URS-ADB | 13/30 | 21/30 | 13/30 | 27/30 |
| C3 | RRS-ADB | ADB | 6/30 | 24/30 | 17/30 | 26/30 |
| C3 | URS-ADB | ADB | 6/30 | 18/30 | 15/30 | 1/30 |
| C4 | EG-LR | B-LR | No (fixed, 0/30) | No (fixed, 0/30) | Yes (fixed, 30/30) | Yes (fixed, 30/30) |
| C4 | EG-LR | RW-LR | No (fixed, 0/30) | Yes (fixed, 30/30) | No (fixed, 0/30) | No (fixed, 0/30) |
| C4 | EG-RF | B-RF | 16/30 | 28/30 | 16/30 | 16/30 |
| C4 | EG-RF | RW-RF | 12/30 | 4/30 | 11/30 | 13/30 |
| C5 | CEO(B-LR) | B-LR | No (fixed, 0/30) | No (fixed, 0/30) | No (fixed, 0/30) | No (fixed, 0/30) |
| C5 | TO(B-LR) | B-LR | No (fixed, 0/30) | Yes (fixed, 30/30) | Yes (fixed, 30/30) | Yes (fixed, 30/30) |
| C5 | CEO(RW-LR) | RW-LR | No (fixed, 0/30) | No (fixed, 0/30) | No (fixed, 0/30) | No (fixed, 0/30) |
| C5 | TO(RW-LR) | RW-LR | No (fixed, 0/30) | Yes (fixed, 30/30) | Yes (fixed, 30/30) | Yes (fixed, 30/30) |
| C5 | CEO(B-RF) | B-RF | 0/13† | 0/30 | 0/30 | 0/30 |
| C5 | TO(B-RF) | B-RF | 16/30 | 25/30 | 24/30 | 21/30 |
| C5 | CEO(RW-RF) | RW-RF | 0/16† | 0/30 | 0/30 | 0/30 |
| C5 | TO(RW-RF) | RW-RF | 14/30 | 18/30 | 22/30 | 18/30 |
| C5 | CEO(NN) | NN | 0/30 | 0/30 | 0/30 | 0/30 |
| C5 | TO(NN) | NN | 0/30 | 21/30 | 5/30 | 20/30 |
| C5 | CEO(ADB) | ADB | 0/29† | 1/30 | 2/30 | 0/30 |
| C5 | TO(ADB) | ADB | 7/30 | 24/30 | 18/30 | 27/30 |
| C6 | CEO(B-LR) | TO(B-LR) | No (fixed, 0/30) | No (fixed, 0/30) | No (fixed, 0/30) | No (fixed, 0/30) |
| C6 | CEO(RW-LR) | TO(RW-LR) | Yes (fixed, 30/30) | No (fixed, 0/30) | No (fixed, 0/30) | No (fixed, 0/30) |
| C6 | CEO(B-RF) | TO(B-RF) | 0/13† | 0/30 | 0/30 | 0/30 |
| C6 | CEO(RW-RF) | TO(RW-RF) | 0/16† | 1/30 | 0/30 | 0/30 |
| C6 | CEO(NN) | TO(NN) | 8/30 | 0/30 | 0/30 | 0/30 |
| C6 | CEO(ADB) | TO(ADB) | 2/29† | 0/30 | 0/30 | 0/30 |
| C7 | Guard[0] | CEO(ADB) | 2/29† | 1/30 | 0/30 | 0/30 |
| C7 | Guard[0] | RW-RF | 2/30 | 0/30 | 1/30 | 0/30 |
| C7 | Guard[25] | CEO(ADB) | 2/29† | 1/30 | 0/30 | 0/30 |
| C7 | Guard[25] | RW-RF | 2/30 | 0/30 | 1/30 | 0/30 |
| C7 | Guard[50] | CEO(ADB) | 17/29† | 1/30 | 0/30 | 0/30 |
| C7 | Guard[50] | RW-RF | No (fixed, 0/30) | 0/30 | 1/30 | 0/30 |
| C7 | Guard[100] | CEO(ADB) | 17/29† | 1/30 | 0/30 | 0/30 |
| C7 | Guard[100] | RW-RF | No (fixed, 0/30) | 0/30 | 1/30 | 0/30 |

### Recall deterioration

| Family | First system | Comparator | German Credit | COMPAS | Taiwan Credit | Adult Census |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| C1 | RW-LR | B-LR | No (fixed, 0/30) | Yes (fixed, 30/30) | No (fixed, 0/30) | No (fixed, 0/30) |
| C1 | RW-RF | B-RF | 17/30 | 18/30 | 0/30 | 0/30 |
| C1 | RW-XGBoost | B-XGBoost | 0/30 | 30/30 | 0/30 | 0/30 |
| C1 | RW-LightGBM | B-LightGBM | 0/30 | 30/30 | 0/30 | 0/30 |
| C1 | RW-TabNet | B-TabNet | 17/30 | 26/30 | 1/30 | 17/30 |
| C2 | ADB | NN | 15/30 | 9/30 | 1/30 | 30/30 |
| C3 | RRS-ADB | URS-ADB | 10/30 | 26/30 | 1/30 | 27/30 |
| C3 | RRS-ADB | ADB | 2/30 | 28/30 | 4/30 | 25/30 |
| C3 | URS-ADB | ADB | 9/30 | 13/30 | 2/30 | 24/30 |
| C4 | EG-LR | B-LR | Yes (fixed, 30/30) | Yes (fixed, 30/30) | No (fixed, 0/30) | No (fixed, 0/30) |
| C4 | EG-LR | RW-LR | Yes (fixed, 30/30) | Yes (fixed, 30/30) | No (fixed, 0/30) | Yes (fixed, 30/30) |
| C4 | EG-RF | B-RF | 15/30 | 13/30 | 0/30 | 3/30 |
| C4 | EG-RF | RW-RF | 21/30 | 4/30 | 0/30 | 5/30 |
| C5 | CEO(B-LR) | B-LR | No (fixed, 0/30) | No (fixed, 0/30) | No (fixed, 0/30) | Yes (fixed, 30/30) |
| C5 | TO(B-LR) | B-LR | Yes (fixed, 30/30) | Yes (fixed, 30/30) | Yes (fixed, 30/30) | No (fixed, 0/30) |
| C5 | CEO(RW-LR) | RW-LR | No (fixed, 0/30) | No (fixed, 0/30) | No (fixed, 0/30) | Yes (fixed, 30/30) |
| C5 | TO(RW-LR) | RW-LR | Yes (fixed, 30/30) | Yes (fixed, 30/30) | Yes (fixed, 30/30) | No (fixed, 0/30) |
| C5 | CEO(B-RF) | B-RF | 0/13† | 0/30 | 0/30 | 30/30 |
| C5 | TO(B-RF) | B-RF | 28/30 | 6/30 | 6/30 | 29/30 |
| C5 | CEO(RW-RF) | RW-RF | 0/16† | 0/30 | 0/30 | 30/30 |
| C5 | TO(RW-RF) | RW-RF | 26/30 | 5/30 | 11/30 | 29/30 |
| C5 | CEO(NN) | NN | 0/30 | 0/30 | 0/30 | 30/30 |
| C5 | TO(NN) | NN | 6/30 | 30/30 | 5/30 | 26/30 |
| C5 | CEO(ADB) | ADB | 0/29† | 0/30 | 0/30 | 30/30 |
| C5 | TO(ADB) | ADB | 24/30 | 30/30 | 5/30 | 27/30 |
| C6 | CEO(B-LR) | TO(B-LR) | No (fixed, 0/30) | Yes (fixed, 30/30) | No (fixed, 0/30) | Yes (fixed, 30/30) |
| C6 | CEO(RW-LR) | TO(RW-LR) | No (fixed, 0/30) | No (fixed, 0/30) | No (fixed, 0/30) | Yes (fixed, 30/30) |
| C6 | CEO(B-RF) | TO(B-RF) | 0/13† | 26/30 | 0/30 | 30/30 |
| C6 | CEO(RW-RF) | TO(RW-RF) | 0/16† | 22/30 | 1/30 | 30/30 |
| C6 | CEO(NN) | TO(NN) | 19/30 | 27/30 | 2/30 | 30/30 |
| C6 | CEO(ADB) | TO(ADB) | 13/29† | 24/30 | 4/30 | 30/30 |
| C7 | Guard[0] | CEO(ADB) | 4/29† | 1/30 | 0/30 | 0/30 |
| C7 | Guard[0] | RW-RF | 25/30 | 2/30 | 0/30 | 30/30 |
| C7 | Guard[25] | CEO(ADB) | 4/29† | 1/30 | 0/30 | 0/30 |
| C7 | Guard[25] | RW-RF | 25/30 | 2/30 | 0/30 | 30/30 |
| C7 | Guard[50] | CEO(ADB) | 19/29† | 1/30 | 0/30 | 0/30 |
| C7 | Guard[50] | RW-RF | No (fixed, 0/30) | 2/30 | 0/30 | 30/30 |
| C7 | Guard[100] | CEO(ADB) | 19/29† | 1/30 | 0/30 | 0/30 |
| C7 | Guard[100] | RW-RF | No (fixed, 0/30) | 2/30 | 0/30 | 30/30 |

Regenerate all reliability tables from the repository root in the reference environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reliability_a
```
