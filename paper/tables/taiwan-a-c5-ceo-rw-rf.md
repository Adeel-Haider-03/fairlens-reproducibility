# Taiwan Credit CEO(RW-RF) versus RW-RF, Experiment A

Calibrated Equalized Odds uses the validation scores of each fitted RW-RF parent. Contrast C5 pairs CEO(RW-RF) with that same parent on split `s0` at prediction seed 3000. The registered test set has 6000 held-out observations.

Differences are CEO(RW-RF) minus RW-RF, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor CEO(RW-RF).

| Endpoint | RW-RF mean (%) | CEO(RW-RF) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 65.94 | 62.77 | -3.16 | [-3.24, -3.09] | [-3.85, -2.50] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 1.99 | 15.35 | +13.36 | [+13.06, +13.66] | [+7.59, +15.21] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| CEO(RW-RF) fits | 30 | 30 | 30 | 0 | 0 |
| CEO(RW-RF) predictions | 30 | 30 | 30 | 0 | 0 |
| RW-RF fits | 30 | 30 | 30 | 0 | 0 |
| RW-RF predictions | 30 | 30 | 30 | 0 | 0 |

CEO reports sampled postprocessed outcome scores. Its Brier score uses those returned scores.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C5 --dataset taiwan --comparison ceo-rw-rf
```

[Full-precision estimates, input checksums and run accounting](taiwan-a-c5-ceo-rw-rf-f8ae12d14e586cd1.json)
