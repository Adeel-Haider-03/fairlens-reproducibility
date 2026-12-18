# German Credit CEO(RW-LR) versus RW-LR, Experiment A

Calibrated Equalized Odds uses the validation scores of each fitted RW-LR parent. Contrast C5 pairs CEO(RW-LR) with that same parent on split `s0` at prediction seed 3000. The registered test set has 200 held-out observations.

Differences are CEO(RW-LR) minus RW-LR, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor CEO(RW-LR).

| Endpoint | RW-LR mean (%) | CEO(RW-LR) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 62.02 | 59.05 | -2.98 | -2.98 (single conditional value) | [-7.50, +1.19] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 9.66 | 6.25 | -3.41 | -3.41 (single conditional value) | [-22.69, +19.97] | 30 / 30 | 10,000 / 10,000 |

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
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C5 --dataset german --comparison ceo-rw-lr
```

[Full-precision estimates, input checksums and run accounting](german-a-c5-ceo-rw-lr-101d43dc5e4ebb08.json)
