# COMPAS CEO(B-LR) versus B-LR, Experiment A

Calibrated Equalized Odds uses the validation scores of each fitted B-LR parent. Contrast C5 pairs CEO(B-LR) with that same parent on split `s0` at prediction seed 3000. The registered test set has 1443 held-out observations.

Differences are CEO(B-LR) minus B-LR, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor CEO(B-LR).

| Endpoint | B-LR mean (%) | CEO(B-LR) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 64.99 | 64.20 | -0.79 | -0.79 (single conditional value) | [-1.60, -0.02] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 20.20 | 31.03 | +10.82 | +10.82 (single conditional value) | [+6.70, +15.46] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| CEO(B-LR) fits | 30 | 30 | 30 | 0 | 0 |
| CEO(B-LR) predictions | 30 | 30 | 30 | 0 | 0 |
| B-LR fits | 30 | 30 | 30 | 0 | 0 |
| B-LR predictions | 30 | 30 | 30 | 0 | 0 |

CEO reports sampled postprocessed outcome scores. Its Brier score uses those returned scores.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C5 --dataset compas --comparison ceo-b-lr
```

[Full-precision estimates, input checksums and run accounting](compas-a-c5-ceo-b-lr-22cbb05fdf2ee974.json)
