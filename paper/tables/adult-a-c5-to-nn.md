# Adult Census TO(NN) versus NN, Experiment A

ThresholdOptimizer uses the validation scores of each fitted NN parent. Contrast C5 pairs TO(NN) with that same parent on split `s0` at prediction seed 3000. The registered test set has 9769 held-out observations.

Differences are TO(NN) minus NN, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor TO(NN).

| Endpoint | NN mean (%) | TO(NN) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 77.89 | 76.54 | -1.34 | [-1.73, -0.95] | [-1.86, -0.84] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 12.12 | 3.09 | -9.03 | [-9.77, -8.27] | [-15.75, +2.35] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| TO(NN) fits | 30 | 30 | 30 | 0 | 0 |
| TO(NN) predictions | 30 | 30 | 30 | 0 | 0 |
| NN fits | 30 | 30 | 30 | 0 | 0 |
| NN predictions | 30 | 30 | 30 | 0 | 0 |

ThresholdOptimizer supplies favorable-decision probabilities. Its Brier score and the paired Brier difference are undefined because Brier scoring requires outcome probabilities.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples whole identical-record blocks within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C5 --dataset adult --comparison to-nn
```

[Full-precision estimates, input checksums and run accounting](adult-a-c5-to-nn-51cecc14da725eb7.json)
