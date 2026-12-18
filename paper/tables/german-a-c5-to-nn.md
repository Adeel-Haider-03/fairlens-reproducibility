# German Credit TO(NN) versus NN, Experiment A

ThresholdOptimizer uses the validation scores of each fitted NN parent. Contrast C5 pairs TO(NN) with that same parent on split `s0` at prediction seed 3000. The registered test set has 200 held-out observations.

Differences are TO(NN) minus NN, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor TO(NN).

| Endpoint | NN mean (%) | TO(NN) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 63.61 | 60.13 | -3.48 | [-4.10, -2.80] | [-6.64, -0.50] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 12.47 | 19.36 | +6.90 | [+5.19, +8.74] | [-23.51, +25.70] | 30 / 30 | 10,000 / 10,000 |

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
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C5 --dataset german --comparison to-nn
```

[Full-precision estimates, input checksums and run accounting](german-a-c5-to-nn-db9a964459fa18b0.json)
