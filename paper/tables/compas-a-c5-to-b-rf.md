# COMPAS TO(B-RF) versus B-RF, Experiment A

ThresholdOptimizer uses the validation scores of each fitted B-RF parent. Contrast C5 pairs TO(B-RF) with that same parent on split `s0` at prediction seed 3000. The registered test set has 1443 held-out observations.

Differences are TO(B-RF) minus B-RF, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor TO(B-RF).

| Endpoint | B-RF mean (%) | TO(B-RF) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 60.95 | 59.74 | -1.21 | [-1.62, -0.82] | [-2.47, +0.04] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 9.44 | 3.92 | -5.52 | [-6.24, -4.76] | [-9.83, +4.41] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| TO(B-RF) fits | 30 | 30 | 30 | 0 | 0 |
| TO(B-RF) predictions | 30 | 30 | 30 | 0 | 0 |
| B-RF fits | 30 | 30 | 30 | 0 | 0 |
| B-RF predictions | 30 | 30 | 30 | 0 | 0 |

ThresholdOptimizer supplies favorable-decision probabilities. Its Brier score and the paired Brier difference are undefined because Brier scoring requires outcome probabilities.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C5 --dataset compas --comparison to-b-rf
```

[Full-precision estimates, input checksums and run accounting](compas-a-c5-to-b-rf-c2a9add791f838f1.json)
