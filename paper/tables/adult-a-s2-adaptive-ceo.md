# Adult Census · Experiment A S2

[All four datasets](experiment-a-s2.md) · [All endpoints, policy decisions and source receipts](adult-a-s2-adaptive-ceo-c286198edbcd3e27.json)

Differences are the legacy adaptive policy minus raw weighted calibrated equalized odds, CEO(ADB). Both use the same fitted adversarial debiasing model. The adaptive policy clips its scores to [0.001, 0.999] and fits three CEO variants on validation rows. It requires at least 50 observations in each validation group, accuracy at least as high as the majority-class rate (tolerance 10⁻⁹), balanced accuracy of at least 55% and a favorable prediction rate of 2%–98% inclusive. Among eligible variants it minimizes the absolute validation statistical parity difference after rounding to four decimals. Ties favor false-negative rate (FNR), then false-positive rate (FPR), then weighted cost. If none qualify it uses the reweighted random forest (RW-RF). The raw comparator uses unclipped scores and strict mixing-rate checks.

The legacy implementation compares uniform draws directly with fitted mixing rates, even when those rates fall outside the probability domain. The tables flag these fits and selections separately from execution failures. This comparison measures the entire policy on controlled parents. It cannot isolate the effect of choosing a cost function.

On split `s0` at prediction seed 3000, 30 of 30 planned seed pairs were evaluable on 9,769 test rows. The systems differed on at least one test decision in 30 matched pairs.

Changes are percentage points. Higher balanced accuracy and a smaller equalized-odds gap favor the first system. All intervals are pointwise 95% intervals. Both means use matched seeds.

| Endpoint | Legacy adaptive CEO (%) | CEO(ADB) (%) | Change | Fixed-test interval | Combined interval | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 75.98 | 75.10 | +0.88 | [+0.57, +1.09] | [+0.49, +1.23] | 10,000 / 10,000 |
| Equalized-odds gap | 2.29 | 27.74 | -25.45 | [-27.55, -22.81] | [-30.51, -14.63] | 10,000 / 10,000 |

## Validation choices and test outcomes

The first two counts use all decisions. Deterioration means the accepted candidate had lower test balanced accuracy or a wider test gap than its declared fallback. The denominator requires both test results. The last column counts failures among selected fallbacks. Brackets give Wilson intervals in percent. Fixed choices have no interval. A dash means there were no evaluable trials.

| Policy | Accepted | Fallback | Deterioration after acceptance | Selected fallback failures |
| --- | ---: | ---: | ---: | ---: |
| Legacy adaptive CEO | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | — |

A single acceptance can worsen both metrics. The last column counts it once.

| Policy vs its fallback | Lower balanced accuracy | Wider gap | Either |
| --- | ---: | ---: | ---: |
| Legacy adaptive CEO | 30/30 | 1/30 | 30/30 |

| Adaptive cost | Attempted fits | Failed fits | Blocked predictions | Completed | Invalid rates | Selected | Selected with invalid rates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FNR | 30 | 0 | 0 | 30 | 0 | 28 | 0 |
| FPR | 30 | 0 | 0 | 30 | 0 | 2 | 0 |
| Weighted | 30 | 0 | 0 | 30 | 0 | 0 | 0 |

## Run accounting

| Stage | Planned | Attempted | Completed | Failed | Blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| Legacy adaptive CEO policy decisions | 30 | 30 | 30 | 0 | 0 |
| CEO(ADB) fits | 30 | 30 | 30 | 0 | 0 |
| CEO(ADB) predictions | 30 | 30 | 30 | 0 | 0 |

The fixed-test bootstrap resamples matched training seeds for all 80 endpoints. The combined view also resamples whole identical-record blocks within group and outcome for the two endpoints above. Every paired run shares the same test draw. Each view uses 10,000 draws at bootstrap seed 4000 when at least two pairs are available.

Regenerate from the repository root in the reference environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.sensitivity_a --contrast S2 --dataset adult
```
