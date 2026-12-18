# Adult Census CEO(RW-RF) versus RW-RF, Experiment A

Calibrated Equalized Odds uses the validation scores of each fitted RW-RF parent. Contrast C5 pairs CEO(RW-RF) with that same parent on split `s0` at prediction seed 3000. The registered test set has 9769 held-out observations.

Differences are CEO(RW-RF) minus RW-RF, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor CEO(RW-RF).

| Endpoint | RW-RF mean (%) | CEO(RW-RF) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 77.92 | 76.59 | -1.33 | [-1.34, -1.32] | [-1.62, -1.05] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 8.46 | 41.50 | +33.04 | [+32.79, +33.30] | [+27.11, +38.18] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| CEO(RW-RF) fits | 30 | 30 | 30 | 0 | 0 |
| CEO(RW-RF) predictions | 30 | 30 | 30 | 0 | 0 |
| RW-RF fits | 30 | 30 | 30 | 0 | 0 |
| RW-RF predictions | 30 | 30 | 30 | 0 | 0 |

CEO reports sampled postprocessed outcome scores. Its Brier score uses those returned scores.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples whole identical-record blocks within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C5 --dataset adult --comparison ceo-rw-rf
```

[Full-precision estimates, input checksums and run accounting](adult-a-c5-ceo-rw-rf-ca73e3e1adfe0b2b.json)
