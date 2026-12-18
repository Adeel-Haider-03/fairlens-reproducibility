# COMPAS CEO(B-RF) versus B-RF, Experiment A

Calibrated Equalized Odds uses the validation scores of each fitted B-RF parent. Contrast C5 pairs CEO(B-RF) with that same parent on split `s0` at prediction seed 3000. The registered test set has 1443 held-out observations.

Differences are CEO(B-RF) minus B-RF, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor CEO(B-RF).

| Endpoint | B-RF mean (%) | CEO(B-RF) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 60.95 | 60.86 | -0.09 | [-0.14, -0.05] | [-0.70, +0.49] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 9.44 | 14.93 | +5.50 | [+5.24, +5.79] | [+2.58, +8.51] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| CEO(B-RF) fits | 30 | 30 | 30 | 0 | 0 |
| CEO(B-RF) predictions | 30 | 30 | 30 | 0 | 0 |
| B-RF fits | 30 | 30 | 30 | 0 | 0 |
| B-RF predictions | 30 | 30 | 30 | 0 | 0 |

CEO reports sampled postprocessed outcome scores. Its Brier score uses those returned scores.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C5 --dataset compas --comparison ceo-b-rf
```

[Full-precision estimates, input checksums and run accounting](compas-a-c5-ceo-b-rf-35b2df326f7494c5.json)
