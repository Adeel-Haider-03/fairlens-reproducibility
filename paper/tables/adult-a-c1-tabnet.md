# Adult Census TabNet, Experiment A

Contrast C1 compares reweighted with baseline TabNet on split `s0` at prediction seed 3000. Both arms use the same 9769 held-out observations.

Differences are reweighted minus baseline, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor reweighting.

| Endpoint | Baseline mean (%) | Reweighted mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 76.12 | 75.41 | -0.71 | [-1.57, +0.20] | [-1.59, +0.23] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 10.82 | 3.51 | -7.31 | [-8.56, -5.99] | [-12.87, +2.23] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples whole identical-record blocks within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --dataset adult --family TabNet
```

[Full-precision estimates, input checksums and run accounting](adult-a-c1-tabnet-a5f3ff133c067463.json)
