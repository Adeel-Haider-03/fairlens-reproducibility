# Adult Census TO(B-LR) versus B-LR, Experiment A

ThresholdOptimizer uses the validation scores of each fitted B-LR parent. Contrast C5 pairs TO(B-LR) with that same parent on split `s0` at prediction seed 3000. The registered test set has 9769 held-out observations.

Differences are TO(B-LR) minus B-LR, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor TO(B-LR).

| Endpoint | B-LR mean (%) | TO(B-LR) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 76.23 | 76.54 | +0.32 | +0.32 (single conditional value) | [+0.01, +0.62] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 14.97 | 0.57 | -14.40 | -14.40 (single conditional value) | [-18.61, -3.14] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| TO(B-LR) fits | 30 | 30 | 30 | 0 | 0 |
| TO(B-LR) predictions | 30 | 30 | 30 | 0 | 0 |
| B-LR fits | 30 | 30 | 30 | 0 | 0 |
| B-LR predictions | 30 | 30 | 30 | 0 | 0 |

ThresholdOptimizer supplies favorable-decision probabilities. Its Brier score and the paired Brier difference are undefined because Brier scoring requires outcome probabilities.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples whole identical-record blocks within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C5 --dataset adult --comparison to-b-lr
```

[Full-precision estimates, input checksums and run accounting](adult-a-c5-to-b-lr-cc4eed5829d7b203.json)
