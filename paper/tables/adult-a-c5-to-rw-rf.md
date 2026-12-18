# Adult Census TO(RW-RF) versus RW-RF, Experiment A

ThresholdOptimizer uses the validation scores of each fitted RW-RF parent. Contrast C5 pairs TO(RW-RF) with that same parent on split `s0` at prediction seed 3000. The registered test set has 9769 held-out observations.

Differences are TO(RW-RF) minus RW-RF, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor TO(RW-RF).

| Endpoint | RW-RF mean (%) | TO(RW-RF) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 77.92 | 75.93 | -1.99 | [-2.39, -1.61] | [-2.52, -1.50] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 8.46 | 1.71 | -6.75 | [-7.35, -6.14] | [-10.89, +1.99] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| TO(RW-RF) fits | 30 | 30 | 30 | 0 | 0 |
| TO(RW-RF) predictions | 30 | 30 | 30 | 0 | 0 |
| RW-RF fits | 30 | 30 | 30 | 0 | 0 |
| RW-RF predictions | 30 | 30 | 30 | 0 | 0 |

ThresholdOptimizer supplies favorable-decision probabilities. Its Brier score and the paired Brier difference are undefined because Brier scoring requires outcome probabilities.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples whole identical-record blocks within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C5 --dataset adult --comparison to-rw-rf
```

[Full-precision estimates, input checksums and run accounting](adult-a-c5-to-rw-rf-f53877f5e5baa02c.json)
