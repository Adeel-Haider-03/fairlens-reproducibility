# Adult Census TO(B-RF) versus B-RF, Experiment A

ThresholdOptimizer uses the validation scores of each fitted B-RF parent. Contrast C5 pairs TO(B-RF) with that same parent on split `s0` at prediction seed 3000. The registered test set has 9769 held-out observations.

Differences are TO(B-RF) minus B-RF, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor TO(B-RF).

| Endpoint | B-RF mean (%) | TO(B-RF) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 77.95 | 76.24 | -1.71 | [-2.09, -1.35] | [-2.21, -1.25] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 8.74 | 2.04 | -6.69 | [-7.30, -6.11] | [-11.33, +2.44] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| TO(B-RF) fits | 30 | 30 | 30 | 0 | 0 |
| TO(B-RF) predictions | 30 | 30 | 30 | 0 | 0 |
| B-RF fits | 30 | 30 | 30 | 0 | 0 |
| B-RF predictions | 30 | 30 | 30 | 0 | 0 |

ThresholdOptimizer supplies favorable-decision probabilities. Its Brier score and the paired Brier difference are undefined because Brier scoring requires outcome probabilities.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples whole identical-record blocks within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C5 --dataset adult --comparison to-b-rf
```

[Full-precision estimates, input checksums and run accounting](adult-a-c5-to-b-rf-71f09b0244df1bc3.json)
