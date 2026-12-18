# COMPAS TO(RW-LR) versus RW-LR, Experiment A

ThresholdOptimizer uses the validation scores of each fitted RW-LR parent. Contrast C5 pairs TO(RW-LR) with that same parent on split `s0` at prediction seed 3000. The registered test set has 1443 held-out observations.

Differences are TO(RW-LR) minus RW-LR, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor TO(RW-LR).

| Endpoint | RW-LR mean (%) | TO(RW-LR) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 63.15 | 63.17 | +0.02 | +0.02 (single conditional value) | [-0.95, +1.00] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 7.54 | 6.53 | -1.01 | -1.01 (single conditional value) | [-2.76, +1.89] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| TO(RW-LR) fits | 30 | 30 | 30 | 0 | 0 |
| TO(RW-LR) predictions | 30 | 30 | 30 | 0 | 0 |
| RW-LR fits | 30 | 30 | 30 | 0 | 0 |
| RW-LR predictions | 30 | 30 | 30 | 0 | 0 |

ThresholdOptimizer supplies favorable-decision probabilities. Its Brier score and the paired Brier difference are undefined because Brier scoring requires outcome probabilities.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C5 --dataset compas --comparison to-rw-lr
```

[Full-precision estimates, input checksums and run accounting](compas-a-c5-to-rw-lr-34fe48a5eacc13fb.json)
