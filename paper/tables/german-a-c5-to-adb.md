# German Credit TO(ADB) versus ADB, Experiment A

ThresholdOptimizer uses the validation scores of each fitted ADB parent. Contrast C5 pairs TO(ADB) with that same parent on split `s0` at prediction seed 3000. The registered test set has 200 held-out observations.

Differences are TO(ADB) minus ADB, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor TO(ADB).

| Endpoint | ADB mean (%) | TO(ADB) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 62.71 | 60.50 | -2.20 | [-3.65, -0.67] | [-5.18, +0.84] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 28.01 | 19.76 | -8.25 | [-16.68, -0.67] | [-27.18, +8.79] | 30 / 30 | 10,000 / 10,000 |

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
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C5 --dataset german --comparison to-adb
```

[Full-precision estimates, input checksums and run accounting](german-a-c5-to-adb-88ffc71cc0a1a22d.json)
