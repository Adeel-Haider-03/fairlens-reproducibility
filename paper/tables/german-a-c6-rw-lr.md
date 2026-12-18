# German Credit CEO(RW-LR) versus TO(RW-LR), Experiment A

Contrast C6 compares Calibrated Equalized Odds (CEO) with ThresholdOptimizer (TO). For each training seed, both postprocessors use validation scores from the same fitted RW-LR parent and are evaluated on split `s0` at prediction seed 3000. The registered test set has 200 held-out observations.

Differences are CEO(RW-LR) minus TO(RW-LR), in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor CEO(RW-LR).

| Endpoint | TO(RW-LR) mean (%) | CEO(RW-LR) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 59.17 | 59.05 | -0.12 | -0.12 (single conditional value) | [-5.71, +5.36] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 11.36 | 6.25 | -5.11 | -5.11 (single conditional value) | [-24.66, +20.45] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| CEO(RW-LR) fits | 30 | 30 | 30 | 0 | 0 |
| CEO(RW-LR) predictions | 30 | 30 | 30 | 0 | 0 |
| TO(RW-LR) fits | 30 | 30 | 30 | 0 | 0 |
| TO(RW-LR) predictions | 30 | 30 | 30 | 0 | 0 |

The linked single-arm summaries use every completed prediction for each postprocessor. CEO returns sampled outcome scores. TO returns the probability of a favorable decision. CEO's Brier score uses its returned scores, while TO's Brier score and the paired Brier difference are undefined.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C6 --dataset german --comparison rw-lr
```

[Full-precision estimates, input checksums and run accounting](german-a-c6-rw-lr-6f290fb9a0e0b792.json)
