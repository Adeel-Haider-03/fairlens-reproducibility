# Adult Census · Experiment A S1, τ = 100

[All four datasets](experiment-a-s1.md) · [All endpoints, policy decisions and source receipts](adult-a-s1-guard-100-e6a6b9c689ccb87a.json)

Both guards evaluate the same weighted calibrated equalized odds candidate after adversarial debiasing, CEO(ADB). They require validation accuracy at least as high as the majority-class rate, balanced accuracy of at least 55%, a favorable prediction rate of 2%–98% inclusive and at least τ observations in each validation group. At τ = 0 only the size check is off. On rejection or candidate failure the first guard uses reweighted logistic regression (RW-LR) and the second uses a reweighted random forest (RW-RF). Differences are the LR guard minus the RF guard.

Each threshold reuses the same training seeds. The fallback can change the selected predictions only on rejection. When both guards accept every candidate, zero observed differences tell us nothing about how the two fallback models would compare if used.

On split `s0` at prediction seed 3000, 30 of 30 planned seed pairs were evaluable on 9,769 test rows. The systems differed on at least one test decision in 0 matched pairs.

Changes are percentage points. Higher balanced accuracy and a smaller equalized-odds gap favor the first system. All intervals are pointwise 95% intervals. Both means use matched seeds.

| Endpoint | Guard-LR[100] (%) | Guard-RF[100] (%) | Change | Fixed-test interval | Combined interval | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 75.10 | 75.10 | +0.00 | [+0.00, +0.00] | [+0.00, +0.00] | 10,000 / 10,000 |
| Equalized-odds gap | 27.74 | 27.74 | +0.00 | [+0.00, +0.00] | [+0.00, +0.00] | 10,000 / 10,000 |

## Validation choices and test outcomes

The first two counts use all decisions. Deterioration means the accepted candidate had lower test balanced accuracy or a wider test gap than its declared fallback. The denominator requires both test results. The last column counts failures among selected fallbacks. Brackets give Wilson intervals in percent. Fixed choices have no interval. A dash means there were no evaluable trials.

| Policy | Accepted | Fallback | Deterioration after acceptance | Selected fallback failures |
| --- | ---: | ---: | ---: | ---: |
| Guard-LR[100] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | — |
| Guard-RF[100] | 30/30 [88.6, 100.0] | 0/30 [0.0, 11.4] | 30/30 [88.6, 100.0] | — |

A single acceptance can worsen both metrics. The last column counts it once.

| Policy vs its fallback | Lower balanced accuracy | Wider gap | Either |
| --- | ---: | ---: | ---: |
| Guard-LR[100] | 23/30 | 30/30 | 30/30 |
| Guard-RF[100] | 30/30 | 30/30 | 30/30 |

Both guards accepted every candidate, so neither fallback supplied a test prediction.

## Run accounting

| Stage | Planned | Attempted | Completed | Failed | Blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| Guard-LR[100] policy decisions | 30 | 30 | 30 | 0 | 0 |
| Guard-RF[100] policy decisions | 30 | 30 | 30 | 0 | 0 |

The fixed-test bootstrap resamples matched training seeds for all 80 endpoints. The combined view also resamples whole identical-record blocks within group and outcome for the two endpoints above. Every paired run shares the same test draw. Each view uses 10,000 draws at bootstrap seed 4000 when at least two pairs are available.

Regenerate from the repository root in the reference environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.sensitivity_a --contrast S1 --dataset adult
```
