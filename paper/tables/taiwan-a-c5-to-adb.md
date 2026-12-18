# Taiwan Credit TO(ADB) versus ADB, Experiment A

ThresholdOptimizer uses the validation scores of each fitted ADB parent. Contrast C5 pairs TO(ADB) with that same parent on split `s0` at prediction seed 3000. The registered test set has 6000 held-out observations.

Differences are TO(ADB) minus ADB, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor TO(ADB).

| Endpoint | ADB mean (%) | TO(ADB) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 65.66 | 65.19 | -0.48 | [-0.99, +0.05] | [-1.03, +0.09] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 3.89 | 1.66 | -2.23 | [-3.64, -0.99] | [-4.30, +0.71] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| TO(ADB) fits | 30 | 30 | 30 | 0 | 0 |
| TO(ADB) predictions | 30 | 30 | 30 | 0 | 0 |
| ADB fits | 30 | 30 | 30 | 0 | 0 |
| ADB predictions | 30 | 30 | 30 | 0 | 0 |

ThresholdOptimizer supplies favorable-decision probabilities. Its Brier score and the paired Brier difference are undefined because Brier scoring requires outcome probabilities.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C5 --dataset taiwan --comparison to-adb
```

[Full-precision estimates, input checksums and run accounting](taiwan-a-c5-to-adb-ec90c45f11ff1dec.json)
