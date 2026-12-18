# Adult Census CEO(B-RF) versus TO(B-RF), Experiment A

Contrast C6 compares Calibrated Equalized Odds (CEO) with ThresholdOptimizer (TO). For each training seed, both postprocessors use validation scores from the same fitted B-RF parent and are evaluated on split `s0` at prediction seed 3000. The registered test set has 9769 held-out observations.

Differences are CEO(B-RF) minus TO(B-RF), in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor CEO(B-RF).

| Endpoint | TO(B-RF) mean (%) | CEO(B-RF) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 76.24 | 76.62 | +0.39 | [+0.03, +0.76] | [-0.16, +0.96] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 2.04 | 41.67 | +39.62 | [+39.11, +40.15] | [+29.98, +44.43] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| CEO(B-RF) fits | 30 | 30 | 30 | 0 | 0 |
| CEO(B-RF) predictions | 30 | 30 | 30 | 0 | 0 |
| TO(B-RF) fits | 30 | 30 | 30 | 0 | 0 |
| TO(B-RF) predictions | 30 | 30 | 30 | 0 | 0 |

The linked single-arm summaries use every completed prediction for each postprocessor. CEO returns sampled outcome scores. TO returns the probability of a favorable decision. CEO's Brier score uses its returned scores, while TO's Brier score and the paired Brier difference are undefined.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples whole identical-record blocks within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C6 --dataset adult --comparison b-rf
```

[Full-precision estimates, input checksums and run accounting](adult-a-c6-b-rf-466fab78687744c5.json)
