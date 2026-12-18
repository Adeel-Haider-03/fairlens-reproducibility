# German Credit CEO(NN) versus NN, Experiment A

Calibrated Equalized Odds uses the validation scores of each fitted NN parent. Contrast C5 pairs CEO(NN) with that same parent on split `s0` at prediction seed 3000. The registered test set has 200 held-out observations.

Differences are CEO(NN) minus NN, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor CEO(NN).

| Endpoint | NN mean (%) | CEO(NN) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 63.61 | 60.35 | -3.25 | [-3.43, -3.10] | [-7.04, +0.10] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 12.47 | 22.25 | +9.78 | [+8.48, +11.01] | [-4.70, +18.44] | 30 / 30 | 10,000 / 10,000 |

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
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C5 --dataset german --comparison ceo-nn
```

[Full-precision estimates, input checksums and run accounting](german-a-c5-ceo-nn-ed335f15db2dcf7d.json)
