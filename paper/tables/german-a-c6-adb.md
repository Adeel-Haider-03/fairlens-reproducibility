# German Credit CEO(ADB) versus TO(ADB), Experiment A

Contrast C6 compares Calibrated Equalized Odds (CEO) with ThresholdOptimizer (TO). For each training seed, both postprocessors use validation scores from the same fitted ADB parent and are evaluated on split `s0` at prediction seed 3000. The registered test set has 200 held-out observations.

Differences are CEO(ADB) minus TO(ADB), in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor CEO(ADB).

| Endpoint | TO(ADB) mean (%) | CEO(ADB) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 60.73 | 60.49 | -0.24 | [-1.76, +1.34] | [-4.47, +3.82] | 29 / 29 | 10,000 / 10,000 |
| Equalized-odds gap | 20.09 | 32.06 | +11.97 | [+5.44, +18.80] | [-9.75, +32.65] | 29 / 29 | 10,000 / 10,000 |

Both arms produced predictions for 29 of the 30 planned seed pairs.

These valid-only estimates use the available matched pairs. 1 failed postprocessor fit attempt (research.methods.postprocessing.PostprocessingFitError, CEO fitted invalid mixing probabilities/base rates; raw failure retained without clamping).

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| CEO(ADB) fits | 30 | 30 | 29 | 1 | 0 |
| CEO(ADB) predictions | 30 | 29 | 29 | 0 | 1 |
| TO(ADB) fits | 30 | 30 | 30 | 0 | 0 |
| TO(ADB) predictions | 30 | 30 | 30 | 0 | 0 |

The linked single-arm summaries use every completed prediction for each postprocessor. CEO returns sampled outcome scores. TO returns the probability of a favorable decision. CEO's Brier score uses its returned scores, while TO's Brier score and the paired Brier difference are undefined.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C6 --dataset german --comparison adb
```

[Full-precision estimates, input checksums and run accounting](german-a-c6-adb-bfa3ea127bd9e7e7.json)
