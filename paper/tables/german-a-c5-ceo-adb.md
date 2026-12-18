# German Credit CEO(ADB) versus ADB, Experiment A

Calibrated Equalized Odds uses the validation scores of each fitted ADB parent. Contrast C5 pairs CEO(ADB) with that same parent on split `s0` at prediction seed 3000. The registered test set has 200 held-out observations.

Differences are CEO(ADB) minus ADB, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor CEO(ADB).

| Endpoint | ADB mean (%) | CEO(ADB) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 63.20 | 60.49 | -2.71 | [-3.25, -2.15] | [-5.45, -0.38] | 29 / 29 | 10,000 / 10,000 |
| Equalized-odds gap | 25.83 | 32.06 | +6.23 | [+3.22, +8.97] | [-2.90, +12.60] | 29 / 29 | 10,000 / 10,000 |

Both arms produced predictions for 29 of the 30 planned seed pairs.

These valid-only estimates use the available matched pairs. 1 failed postprocessor fit attempt (research.methods.postprocessing.PostprocessingFitError, CEO fitted invalid mixing probabilities/base rates; raw failure retained without clamping).

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| CEO(ADB) fits | 30 | 30 | 29 | 1 | 0 |
| CEO(ADB) predictions | 30 | 29 | 29 | 0 | 1 |
| ADB fits | 30 | 30 | 30 | 0 | 0 |
| ADB predictions | 30 | 30 | 30 | 0 | 0 |

CEO reports sampled postprocessed outcome scores. Its Brier score uses those returned scores.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C5 --dataset german --comparison ceo-adb
```

[Full-precision estimates, input checksums and run accounting](german-a-c5-ceo-adb-ef65e2679508f3c6.json)
