# German Credit CEO(RW-RF) versus TO(RW-RF), Experiment A

Contrast C6 compares Calibrated Equalized Odds (CEO) with ThresholdOptimizer (TO). For each training seed, both postprocessors use validation scores from the same fitted RW-RF parent and are evaluated on split `s0` at prediction seed 3000. The registered test set has 200 held-out observations.

Differences are CEO(RW-RF) minus TO(RW-RF), in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor CEO(RW-RF).

| Endpoint | TO(RW-RF) mean (%) | CEO(RW-RF) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 63.24 | 58.22 | -5.02 | [-6.46, -3.53] | [-10.66, +0.63] | 16 / 16 | 10,000 / 10,000 |
| Equalized-odds gap | 12.08 | 50.25 | +38.17 | [+34.26, +41.90] | [+1.08, +56.05] | 16 / 16 | 10,000 / 10,000 |

Both arms produced predictions for 16 of the 30 planned seed pairs.

These valid-only estimates use the available matched pairs. 14 failed postprocessor fit attempts (research.methods.postprocessing.PostprocessingFitError, CEO fitted invalid mixing probabilities/base rates; raw failure retained without clamping).

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| CEO(RW-RF) fits | 30 | 30 | 16 | 14 | 0 |
| CEO(RW-RF) predictions | 30 | 16 | 16 | 0 | 14 |
| TO(RW-RF) fits | 30 | 30 | 30 | 0 | 0 |
| TO(RW-RF) predictions | 30 | 30 | 30 | 0 | 0 |

The linked single-arm summaries use every completed prediction for each postprocessor. CEO returns sampled outcome scores. TO returns the probability of a favorable decision. CEO's Brier score uses its returned scores, while TO's Brier score and the paired Brier difference are undefined.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C6 --dataset german --comparison rw-rf
```

[Full-precision estimates, input checksums and run accounting](german-a-c6-rw-rf-1cebd84f34b67473.json)
