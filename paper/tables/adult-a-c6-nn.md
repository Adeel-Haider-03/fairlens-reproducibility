# Adult Census CEO(NN) versus TO(NN), Experiment A

Contrast C6 compares Calibrated Equalized Odds (CEO) with ThresholdOptimizer (TO). For each training seed, both postprocessors use validation scores from the same fitted NN parent and are evaluated on split `s0` at prediction seed 3000. The registered test set has 9769 held-out observations.

Differences are CEO(NN) minus TO(NN), in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor CEO(NN).

| Endpoint | TO(NN) mean (%) | CEO(NN) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 76.54 | 76.64 | +0.09 | [-0.28, +0.47] | [-0.45, +0.66] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 3.09 | 43.31 | +40.22 | [+39.28, +41.13] | [+30.37, +46.02] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| CEO(NN) fits | 30 | 30 | 30 | 0 | 0 |
| CEO(NN) predictions | 30 | 30 | 30 | 0 | 0 |
| TO(NN) fits | 30 | 30 | 30 | 0 | 0 |
| TO(NN) predictions | 30 | 30 | 30 | 0 | 0 |

The linked single-arm summaries use every completed prediction for each postprocessor. CEO returns sampled outcome scores. TO returns the probability of a favorable decision. CEO's Brier score uses its returned scores, while TO's Brier score and the paired Brier difference are undefined.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples whole identical-record blocks within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C6 --dataset adult --comparison nn
```

[Full-precision estimates, input checksums and run accounting](adult-a-c6-nn-6b279ba030a59d86.json)
