# Adult Census EG-RF versus B-RF, Experiment A

Contrast C4 compares the equalized-odds Exponentiated Gradient reduction (EG-RF) with its baseline random forest comparator (B-RF) on split `s0` at prediction seed 3000. Both arms use the same 9769 held-out observations.

Differences are EG-RF minus B-RF, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor EG-RF.

| Endpoint | B-RF mean (%) | EG-RF mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 77.95 | 77.71 | -0.24 | [-0.31, -0.16] | [-0.37, -0.11] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 8.74 | 8.71 | -0.03 | [-0.43, +0.36] | [-0.67, +0.69] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

The reduction and comparator share the forest seed within each pair. The reduction score is the probability of a favorable decision. Its Brier scores and the paired Brier differences are undefined because Brier scoring requires an outcome probability.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples whole identical-record blocks within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C4 --dataset adult --comparison eg-rf-b
```

[Full-precision estimates, input checksums and run accounting](adult-a-c4-eg-rf-b-fc11fc7cb5b3a3a2.json)
