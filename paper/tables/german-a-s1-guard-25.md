# German Credit · Experiment A S1, τ = 25

[All four datasets](experiment-a-s1.md) · [All endpoints, policy decisions and source receipts](german-a-s1-guard-25-4fc70bdf99462cda.json)

Both guards evaluate the same weighted calibrated equalized odds candidate after adversarial debiasing, CEO(ADB). They require validation accuracy at least as high as the majority-class rate, balanced accuracy of at least 55%, a favorable prediction rate of 2%–98% inclusive and at least τ observations in each validation group. At τ = 0 only the size check is off. On rejection or candidate failure the first guard uses reweighted logistic regression (RW-LR) and the second uses a reweighted random forest (RW-RF). Differences are the LR guard minus the RF guard.

Each threshold reuses the same training seeds. The fallback can change the selected predictions only on rejection. When both guards accept every candidate, zero observed differences tell us nothing about how the two fallback models would compare if used.

On split `s0` at prediction seed 3000, 30 of 30 planned seed pairs were evaluable on 200 test rows. The systems differed on at least one test decision in 5 matched pairs.

Changes are percentage points. Higher balanced accuracy and a smaller equalized-odds gap favor the first system. All intervals are pointwise 95% intervals. Both means use matched seeds.

| Endpoint | Guard-LR[25] (%) | Guard-RF[25] (%) | Change | Fixed-test interval | Combined interval | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 59.87 | 60.44 | -0.58 | [-1.16, -0.11] | [-1.82, +0.33] | 10,000 / 10,000 |
| Equalized-odds gap | 25.03 | 26.90 | -1.88 | [-3.71, -0.42] | [-7.69, +4.72] | 10,000 / 10,000 |

## Validation choices and test outcomes

The first two counts use all decisions. Deterioration means the accepted candidate had lower test balanced accuracy or a wider test gap than its declared fallback. The denominator requires both test results. The last column counts failures among selected fallbacks. Brackets give Wilson intervals in percent. Fixed choices have no interval. A dash means there were no evaluable trials.

| Policy | Accepted | Fallback | Deterioration after acceptance | Selected fallback failures |
| --- | ---: | ---: | ---: | ---: |
| Guard-LR[25] | 25/30 [66.4, 92.7] | 5/30 [7.3, 33.6] | 25/25 [86.7, 100.0] | 0/5 [0.0, 43.4] |
| Guard-RF[25] | 25/30 [66.4, 92.7] | 5/30 [7.3, 33.6] | 25/25 [86.7, 100.0] | 0/5 [0.0, 43.4] |

A single acceptance can worsen both metrics. The last column counts it once.

| Policy vs its fallback | Lower balanced accuracy | Wider gap | Either |
| --- | ---: | ---: | ---: |
| Guard-LR[25] | 21/25 | 22/25 | 25/25 |
| Guard-RF[25] | 24/25 | 15/25 | 25/25 |

Both guards rejected the same 5 candidates. Raw candidate failures occurred on 1 of those seeds. The source records retain these failures.

## Run accounting

| Stage | Planned | Attempted | Completed | Failed | Blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| Guard-LR[25] policy decisions | 30 | 30 | 30 | 0 | 0 |
| Guard-RF[25] policy decisions | 30 | 30 | 30 | 0 | 0 |

The fixed-test bootstrap resamples matched training seeds for all 80 endpoints. The combined view also resamples rows within group and outcome for the two endpoints above. Every paired run shares the same test draw. Each view uses 10,000 draws at bootstrap seed 4000 when at least two pairs are available.

Regenerate from the repository root in the reference environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.sensitivity_a --contrast S1 --dataset german
```
