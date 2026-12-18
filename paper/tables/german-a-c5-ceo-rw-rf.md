# German Credit CEO(RW-RF) versus RW-RF, Experiment A

Calibrated Equalized Odds uses the validation scores of each fitted RW-RF parent. Contrast C5 pairs CEO(RW-RF) with that same parent on split `s0` at prediction seed 3000. The registered test set has 200 held-out observations.

Differences are CEO(RW-RF) minus RW-RF, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor CEO(RW-RF).

| Endpoint | RW-RF mean (%) | CEO(RW-RF) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 65.28 | 58.22 | -7.05 | [-7.67, -6.42] | [-11.96, -2.26] | 16 / 16 | 10,000 / 10,000 |
| Equalized-odds gap | 20.85 | 50.25 | +29.40 | [+27.56, +31.39] | [+14.91, +39.88] | 16 / 16 | 10,000 / 10,000 |

Both arms produced predictions for 16 of the 30 planned seed pairs.

These valid-only estimates use the available matched pairs. 14 failed postprocessor fit attempts (research.methods.postprocessing.PostprocessingFitError, CEO fitted invalid mixing probabilities/base rates; raw failure retained without clamping).

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| CEO(RW-RF) fits | 30 | 30 | 16 | 14 | 0 |
| CEO(RW-RF) predictions | 30 | 16 | 16 | 0 | 14 |
| RW-RF fits | 30 | 30 | 30 | 0 | 0 |
| RW-RF predictions | 30 | 30 | 30 | 0 | 0 |

CEO reports sampled postprocessed outcome scores. Its Brier score uses those returned scores.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C5 --dataset german --comparison ceo-rw-rf
```

[Full-precision estimates, input checksums and run accounting](german-a-c5-ceo-rw-rf-a10f2678e429265e.json)
