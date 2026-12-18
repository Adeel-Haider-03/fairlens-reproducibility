# German Credit CEO(B-RF) versus B-RF, Experiment A

Calibrated Equalized Odds uses the validation scores of each fitted B-RF parent. Contrast C5 pairs CEO(B-RF) with that same parent on split `s0` at prediction seed 3000. The registered test set has 200 held-out observations.

Differences are CEO(B-RF) minus B-RF, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor CEO(B-RF).

| Endpoint | B-RF mean (%) | CEO(B-RF) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 64.46 | 57.69 | -6.77 | [-7.69, -5.78] | [-11.75, -1.94] | 13 / 13 | 10,000 / 10,000 |
| Equalized-odds gap | 21.98 | 50.48 | +28.50 | [+25.52, +31.12] | [+14.42, +38.81] | 13 / 13 | 10,000 / 10,000 |

Both arms produced predictions for 13 of the 30 planned seed pairs.

These valid-only estimates use the available matched pairs. 17 failed postprocessor fit attempts (research.methods.postprocessing.PostprocessingFitError, CEO fitted invalid mixing probabilities/base rates; raw failure retained without clamping).

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| CEO(B-RF) fits | 30 | 30 | 13 | 17 | 0 |
| CEO(B-RF) predictions | 30 | 13 | 13 | 0 | 17 |
| B-RF fits | 30 | 30 | 30 | 0 | 0 |
| B-RF predictions | 30 | 30 | 30 | 0 | 0 |

CEO reports sampled postprocessed outcome scores. Its Brier score uses those returned scores.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C5 --dataset german --comparison ceo-b-rf
```

[Full-precision estimates, input checksums and run accounting](german-a-c5-ceo-b-rf-786336c7045864d7.json)
