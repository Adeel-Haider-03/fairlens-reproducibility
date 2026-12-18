# Adult Census CEO(ADB) versus ADB, Experiment A

Calibrated Equalized Odds uses the validation scores of each fitted ADB parent. Contrast C5 pairs CEO(ADB) with that same parent on split `s0` at prediction seed 3000. The registered test set has 9769 held-out observations.

Differences are CEO(ADB) minus ADB, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor CEO(ADB).

| Endpoint | ADB mean (%) | CEO(ADB) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 76.56 | 75.10 | -1.46 | [-1.48, -1.44] | [-1.75, -1.17] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 10.91 | 27.74 | +16.83 | [+14.42, +19.31] | [+6.37, +27.04] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| CEO(ADB) fits | 30 | 30 | 30 | 0 | 0 |
| CEO(ADB) predictions | 30 | 30 | 30 | 0 | 0 |
| ADB fits | 30 | 30 | 30 | 0 | 0 |
| ADB predictions | 30 | 30 | 30 | 0 | 0 |

CEO reports sampled postprocessed outcome scores. Its Brier score uses those returned scores.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples whole identical-record blocks within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C5 --dataset adult --comparison ceo-adb
```

[Full-precision estimates, input checksums and run accounting](adult-a-c5-ceo-adb-c17277b81138763d.json)
