# German Credit TO(B-LR) versus B-LR, Experiment A

ThresholdOptimizer uses the validation scores of each fitted B-LR parent. Contrast C5 pairs TO(B-LR) with that same parent on split `s0` at prediction seed 3000. The registered test set has 200 held-out observations.

Differences are TO(B-LR) minus B-LR, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor TO(B-LR).

| Endpoint | B-LR mean (%) | TO(B-LR) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 62.86 | 60.00 | -2.86 | -2.86 (single conditional value) | [-6.07, -0.12] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 5.11 | 13.64 | +8.52 | +8.52 (single conditional value) | [-21.51, +25.00] | 30 / 30 | 10,000 / 10,000 |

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
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C5 --dataset german --comparison to-b-lr
```

[Full-precision estimates, input checksums and run accounting](german-a-c5-to-b-lr-cac57a348607fb3e.json)
