# Adult Census EG-RF versus RW-RF, Experiment A

Contrast C4 compares the equalized-odds Exponentiated Gradient reduction (EG-RF) with its reweighted random forest comparator (RW-RF) on split `s0` at prediction seed 3000. Both arms use the same 9769 held-out observations.

Differences are EG-RF minus RW-RF, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor EG-RF.

| Endpoint | RW-RF mean (%) | EG-RF mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 77.92 | 77.71 | -0.21 | [-0.29, -0.13] | [-0.36, -0.07] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 8.46 | 8.71 | +0.25 | [-0.25, +0.75] | [-0.62, +1.17] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

The reduction and comparator share the forest seed within each pair. The reduction score is the probability of a favorable decision. Its Brier scores and the paired Brier differences are undefined because Brier scoring requires an outcome probability.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples whole identical-record blocks within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C4 --dataset adult --comparison eg-rf-rw
```

[Full-precision estimates, input checksums and run accounting](adult-a-c4-eg-rf-rw-3af9773a3abbf5cd.json)
