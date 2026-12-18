# COMPAS TO(B-LR) versus B-LR, Experiment A

ThresholdOptimizer uses the validation scores of each fitted B-LR parent. Contrast C5 pairs TO(B-LR) with that same parent on split `s0` at prediction seed 3000. The registered test set has 1443 held-out observations.

Differences are TO(B-LR) minus B-LR, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor TO(B-LR).

| Endpoint | B-LR mean (%) | TO(B-LR) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 64.99 | 63.24 | -1.75 | -1.75 (single conditional value) | [-3.05, -0.46] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 20.20 | 5.05 | -15.15 | -15.15 (single conditional value) | [-19.23, -4.97] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| TO(B-LR) fits | 30 | 30 | 30 | 0 | 0 |
| TO(B-LR) predictions | 30 | 30 | 30 | 0 | 0 |
| B-LR fits | 30 | 30 | 30 | 0 | 0 |
| B-LR predictions | 30 | 30 | 30 | 0 | 0 |

ThresholdOptimizer supplies favorable-decision probabilities. Its Brier score and the paired Brier difference are undefined because Brier scoring requires outcome probabilities.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C5 --dataset compas --comparison to-b-lr
```

[Full-precision estimates, input checksums and run accounting](compas-a-c5-to-b-lr-3a41bb489be90eac.json)
