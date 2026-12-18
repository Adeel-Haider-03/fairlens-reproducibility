# Taiwan Credit CEO(NN) versus NN, Experiment A

Calibrated Equalized Odds uses the validation scores of each fitted NN parent. Contrast C5 pairs CEO(NN) with that same parent on split `s0` at prediction seed 3000. The registered test set has 6000 held-out observations.

Differences are CEO(NN) minus NN, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor CEO(NN).

| Endpoint | NN mean (%) | CEO(NN) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 65.75 | 62.50 | -3.24 | [-3.34, -3.14] | [-3.94, -2.58] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 1.16 | 14.28 | +13.12 | [+12.67, +13.57] | [+5.63, +15.05] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| CEO(NN) fits | 30 | 30 | 30 | 0 | 0 |
| CEO(NN) predictions | 30 | 30 | 30 | 0 | 0 |
| NN fits | 30 | 30 | 30 | 0 | 0 |
| NN predictions | 30 | 30 | 30 | 0 | 0 |

CEO reports sampled postprocessed outcome scores. Its Brier score uses those returned scores.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C5 --dataset taiwan --comparison ceo-nn
```

[Full-precision estimates, input checksums and run accounting](taiwan-a-c5-ceo-nn-8bc907784e31337b.json)
