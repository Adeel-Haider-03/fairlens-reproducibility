# COMPAS TO(NN) versus NN, Experiment A

ThresholdOptimizer uses the validation scores of each fitted NN parent. Contrast C5 pairs TO(NN) with that same parent on split `s0` at prediction seed 3000. The registered test set has 1443 held-out observations.

Differences are TO(NN) minus NN, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor TO(NN).

| Endpoint | NN mean (%) | TO(NN) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 65.04 | 63.43 | -1.60 | [-1.86, -1.35] | [-2.87, -0.34] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 23.41 | 6.71 | -16.70 | [-17.43, -15.95] | [-22.15, -7.01] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| TO(NN) fits | 30 | 30 | 30 | 0 | 0 |
| TO(NN) predictions | 30 | 30 | 30 | 0 | 0 |
| NN fits | 30 | 30 | 30 | 0 | 0 |
| NN predictions | 30 | 30 | 30 | 0 | 0 |

ThresholdOptimizer supplies favorable-decision probabilities. Its Brier score and the paired Brier difference are undefined because Brier scoring requires outcome probabilities.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C5 --dataset compas --comparison to-nn
```

[Full-precision estimates, input checksums and run accounting](compas-a-c5-to-nn-e5def55a0a479d67.json)
