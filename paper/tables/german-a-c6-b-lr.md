# German Credit CEO(B-LR) versus TO(B-LR), Experiment A

Contrast C6 compares Calibrated Equalized Odds (CEO) with ThresholdOptimizer (TO). For each training seed, both postprocessors use validation scores from the same fitted B-LR parent and are evaluated on split `s0` at prediction seed 3000. The registered test set has 200 held-out observations.

Differences are CEO(B-LR) minus TO(B-LR), in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor CEO(B-LR).

| Endpoint | TO(B-LR) mean (%) | CEO(B-LR) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 60.00 | 58.57 | -1.43 | -1.43 (single conditional value) | [-7.14, +4.17] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 13.64 | 25.57 | +11.93 | +11.93 (single conditional value) | [-25.25, +40.91] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| CEO(B-LR) fits | 30 | 30 | 30 | 0 | 0 |
| CEO(B-LR) predictions | 30 | 30 | 30 | 0 | 0 |
| TO(B-LR) fits | 30 | 30 | 30 | 0 | 0 |
| TO(B-LR) predictions | 30 | 30 | 30 | 0 | 0 |

The linked single-arm summaries use every completed prediction for each postprocessor. CEO returns sampled outcome scores. TO returns the probability of a favorable decision. CEO's Brier score uses its returned scores, while TO's Brier score and the paired Brier difference are undefined.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C6 --dataset german --comparison b-lr
```

[Full-precision estimates, input checksums and run accounting](german-a-c6-b-lr-8bf780e410e0e56c.json)
