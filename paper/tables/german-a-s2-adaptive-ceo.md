# German Credit · Experiment A S2

[All four datasets](experiment-a-s2.md) · [All endpoints, policy decisions and source receipts](german-a-s2-adaptive-ceo-09eabbad0fdecc4b.json)

Differences are the legacy adaptive policy minus raw weighted calibrated equalized odds, CEO(ADB). Both use the same fitted adversarial debiasing model. The adaptive policy clips its scores to [0.001, 0.999] and fits three CEO variants on validation rows. It requires at least 50 observations in each validation group, accuracy at least as high as the majority-class rate (tolerance 10⁻⁹), balanced accuracy of at least 55% and a favorable prediction rate of 2%–98% inclusive. Among eligible variants it minimizes the absolute validation statistical parity difference after rounding to four decimals. Ties favor false-negative rate (FNR), then false-positive rate (FPR), then weighted cost. If none qualify it uses the reweighted random forest (RW-RF). The raw comparator uses unclipped scores and strict mixing-rate checks.

The legacy implementation compares uniform draws directly with fitted mixing rates, even when those rates fall outside the probability domain. The tables flag these fits and selections separately from execution failures. This comparison measures the entire policy on controlled parents. It cannot isolate the effect of choosing a cost function.

On split `s0` at prediction seed 3000, 29 of 30 planned seed pairs were evaluable on 200 test rows. The systems differed on at least one test decision in 29 matched pairs.

**Valid-only comparison.** The analysis excludes training seed 1021. A failed raw CEO fit blocked its prediction. The policy still returned its selected output. Each system’s marginal summary uses all its completed runs.

Changes are percentage points. Higher balanced accuracy and a smaller equalized-odds gap favor the first system. All intervals are pointwise 95% intervals. Both means use matched seeds.

| Endpoint | Legacy adaptive CEO (%) | CEO(ADB) (%) | Change | Fixed-test interval | Combined interval | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 65.31 | 60.49 | +4.82 | [+3.35, +6.36] | [+0.14, +9.56] | 10,000 / 10,000 |
| Equalized-odds gap | 20.57 | 32.06 | -11.49 | [-17.74, -5.59] | [-27.38, +5.66] | 10,000 / 10,000 |

## Validation choices and test outcomes

The first two counts use all decisions. Deterioration means the accepted candidate had lower test balanced accuracy or a wider test gap than its declared fallback. The denominator requires both test results. The last column counts failures among selected fallbacks. Brackets give Wilson intervals in percent. Fixed choices have no interval. A dash means there were no evaluable trials.

| Policy | Accepted | Fallback | Deterioration after acceptance | Selected fallback failures |
| --- | ---: | ---: | ---: | ---: |
| Legacy adaptive CEO | 0/30 (fixed) | 30/30 (fixed) | — | 0/30 [0.0, 11.4] |

The smaller validation group falls below the required size. The support rule forces fallback selection for every seed on this split.

| Adaptive cost | Attempted fits | Failed fits | Blocked predictions | Completed | Invalid rates | Selected | Selected with invalid rates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FNR | 30 | 0 | 0 | 30 | 16 | 0 | 0 |
| FPR | 30 | 0 | 0 | 30 | 16 | 0 | 0 |
| Weighted | 30 | 0 | 0 | 30 | 1 | 0 | 0 |

## Run accounting

| Stage | Planned | Attempted | Completed | Failed | Blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| Legacy adaptive CEO policy decisions | 30 | 30 | 30 | 0 | 0 |
| CEO(ADB) fits | 30 | 30 | 29 | 1 | 0 |
| CEO(ADB) predictions | 30 | 29 | 29 | 0 | 1 |

The fixed-test bootstrap resamples matched training seeds for all 80 endpoints. The combined view also resamples rows within group and outcome for the two endpoints above. Every paired run shares the same test draw. Each view uses 10,000 draws at bootstrap seed 4000 when at least two pairs are available.

Regenerate from the repository root in the reference environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.sensitivity_a --contrast S2 --dataset german
```
