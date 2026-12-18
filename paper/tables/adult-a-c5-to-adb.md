# Adult Census TO(ADB) versus ADB, Experiment A

ThresholdOptimizer uses the validation scores of each fitted ADB parent. Contrast C5 pairs TO(ADB) with that same parent on split `s0` at prediction seed 3000. The registered test set has 9769 held-out observations.

Differences are TO(ADB) minus ADB, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor TO(ADB).

| Endpoint | ADB mean (%) | TO(ADB) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 76.56 | 76.28 | -0.28 | [-0.80, +0.21] | [-0.83, +0.25] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 10.91 | 2.17 | -8.74 | [-9.98, -7.47] | [-11.20, -1.43] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| TO(ADB) fits | 30 | 30 | 30 | 0 | 0 |
| TO(ADB) predictions | 30 | 30 | 30 | 0 | 0 |
| ADB fits | 30 | 30 | 30 | 0 | 0 |
| ADB predictions | 30 | 30 | 30 | 0 | 0 |

ThresholdOptimizer supplies favorable-decision probabilities. Its Brier score and the paired Brier difference are undefined because Brier scoring requires outcome probabilities.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples whole identical-record blocks within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C5 --dataset adult --comparison to-adb
```

[Full-precision estimates, input checksums and run accounting](adult-a-c5-to-adb-01d8ec9bde1d533d.json)
