# Taiwan Credit CEO(RW-LR) versus RW-LR, Experiment A

Calibrated Equalized Odds uses the validation scores of each fitted RW-LR parent. Contrast C5 pairs CEO(RW-LR) with that same parent on split `s0` at prediction seed 3000. The registered test set has 6000 held-out observations.

Differences are CEO(RW-LR) minus RW-LR, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor CEO(RW-LR).

| Endpoint | RW-LR mean (%) | CEO(RW-LR) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 60.84 | 58.75 | -2.09 | -2.09 (single conditional value) | [-2.65, -1.55] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 1.96 | 6.28 | +4.32 | +4.32 (single conditional value) | [-4.44, +8.91] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| CEO(RW-LR) fits | 30 | 30 | 30 | 0 | 0 |
| CEO(RW-LR) predictions | 30 | 30 | 30 | 0 | 0 |
| RW-LR fits | 30 | 30 | 30 | 0 | 0 |
| RW-LR predictions | 30 | 30 | 30 | 0 | 0 |

CEO reports sampled postprocessed outcome scores. Its Brier score uses those returned scores.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C5 --dataset taiwan --comparison ceo-rw-lr
```

[Full-precision estimates, input checksums and run accounting](taiwan-a-c5-ceo-rw-lr-f833f133b6ee1d87.json)
