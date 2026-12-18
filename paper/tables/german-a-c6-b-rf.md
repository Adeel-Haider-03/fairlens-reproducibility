# German Credit CEO(B-RF) versus TO(B-RF), Experiment A

Contrast C6 compares Calibrated Equalized Odds (CEO) with ThresholdOptimizer (TO). For each training seed, both postprocessors use validation scores from the same fitted B-RF parent and are evaluated on split `s0` at prediction seed 3000. The registered test set has 200 held-out observations.

Differences are CEO(B-RF) minus TO(B-RF), in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor CEO(B-RF).

| Endpoint | TO(B-RF) mean (%) | CEO(B-RF) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 62.68 | 57.69 | -4.99 | [-6.12, -3.99] | [-10.76, +0.83] | 13 / 13 | 10,000 / 10,000 |
| Equalized-odds gap | 13.75 | 50.48 | +36.73 | [+31.30, +42.04] | [-0.26, +55.50] | 13 / 13 | 10,000 / 10,000 |

Both arms produced predictions for 13 of the 30 planned seed pairs.

These valid-only estimates use the available matched pairs. 17 failed postprocessor fit attempts (research.methods.postprocessing.PostprocessingFitError, CEO fitted invalid mixing probabilities/base rates; raw failure retained without clamping).

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| CEO(B-RF) fits | 30 | 30 | 13 | 17 | 0 |
| CEO(B-RF) predictions | 30 | 13 | 13 | 0 | 17 |
| TO(B-RF) fits | 30 | 30 | 30 | 0 | 0 |
| TO(B-RF) predictions | 30 | 30 | 30 | 0 | 0 |

The linked single-arm summaries use every completed prediction for each postprocessor. CEO returns sampled outcome scores. TO returns the probability of a favorable decision. CEO's Brier score uses its returned scores, while TO's Brier score and the paired Brier difference are undefined.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C6 --dataset german --comparison b-rf
```

[Full-precision estimates, input checksums and run accounting](german-a-c6-b-rf-4d153599b87897c8.json)
