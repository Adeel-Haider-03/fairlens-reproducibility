# COMPAS · Experiment A S1, τ = 100

[All four datasets](experiment-a-s1.md) · [All endpoints, policy decisions and source receipts](compas-a-s1-guard-100-0b9581b46377fb4e.json)

Both guards evaluate the same weighted calibrated equalized odds candidate after adversarial debiasing, CEO(ADB). They require validation accuracy at least as high as the majority-class rate, balanced accuracy of at least 55%, a favorable prediction rate of 2%–98% inclusive and at least τ observations in each validation group. At τ = 0 only the size check is off. On rejection or candidate failure the first guard uses reweighted logistic regression (RW-LR) and the second uses a reweighted random forest (RW-RF). Differences are the LR guard minus the RF guard.

Each threshold reuses the same training seeds. The fallback can change the selected predictions only on rejection. When both guards accept every candidate, zero observed differences tell us nothing about how the two fallback models would compare if used.

On split `s0` at prediction seed 3000, 30 of 30 planned seed pairs were evaluable on 1,443 test rows. The systems differed on at least one test decision in 1 matched pairs.

Changes are percentage points. Higher balanced accuracy and a smaller equalized-odds gap favor the first system. All intervals are pointwise 95% intervals. Both means use matched seeds.

| Endpoint | Guard-LR[100] (%) | Guard-RF[100] (%) | Change | Fixed-test interval | Combined interval | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 63.32 | 63.23 | +0.09 | [+0.00, +0.27] | [+0.00, +0.37] | 10,000 / 10,000 |
| Equalized-odds gap | 30.67 | 30.60 | +0.07 | [+0.00, +0.22] | [-0.30, +0.46] | 10,000 / 10,000 |

## Validation choices and test outcomes

The first two counts use all decisions. Deterioration means the accepted candidate had lower test balanced accuracy or a wider test gap than its declared fallback. The denominator requires both test results. The last column counts failures among selected fallbacks. Brackets give Wilson intervals in percent. Fixed choices have no interval. A dash means there were no evaluable trials.

| Policy | Accepted | Fallback | Deterioration after acceptance | Selected fallback failures |
| --- | ---: | ---: | ---: | ---: |
| Guard-LR[100] | 29/30 [83.3, 99.4] | 1/30 [0.6, 16.7] | 29/29 [88.3, 100.0] | 0/1 [0.0, 79.3] |
| Guard-RF[100] | 29/30 [83.3, 99.4] | 1/30 [0.6, 16.7] | 29/29 [88.3, 100.0] | 0/1 [0.0, 79.3] |

A single acceptance can worsen both metrics. The last column counts it once.

| Policy vs its fallback | Lower balanced accuracy | Wider gap | Either |
| --- | ---: | ---: | ---: |
| Guard-LR[100] | 8/29 | 29/29 | 29/29 |
| Guard-RF[100] | 3/29 | 29/29 | 29/29 |

Both guards rejected the same 1 candidates. Raw candidate failures occurred on 0 of those seeds. The source records retain these failures.

## Run accounting

| Stage | Planned | Attempted | Completed | Failed | Blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| Guard-LR[100] policy decisions | 30 | 30 | 30 | 0 | 0 |
| Guard-RF[100] policy decisions | 30 | 30 | 30 | 0 | 0 |

The fixed-test bootstrap resamples matched training seeds for all 80 endpoints. The combined view also resamples rows within group and outcome for the two endpoints above. Every paired run shares the same test draw. Each view uses 10,000 draws at bootstrap seed 4000 when at least two pairs are available.

Regenerate from the repository root in the reference environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.sensitivity_a --contrast S1 --dataset compas
```
