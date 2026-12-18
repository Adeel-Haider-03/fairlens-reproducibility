# Adult Census logistic regression, Experiment A

Contrast C1 compares reweighted with baseline logistic regression on split `s0` at prediction seed 3000. Both arms use the same 9769 held-out observations.

Differences are reweighted minus baseline, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor reweighting.

| Endpoint | Baseline mean (%) | Reweighted mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 76.23 | 76.00 | -0.23 | -0.23 (single conditional value) | [-0.58, +0.14] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 14.97 | 1.33 | -13.64 | -13.64 (single conditional value) | [-17.54, -2.58] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples whole identical-record blocks within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --dataset adult --family LR
```

[Full-precision estimates, input checksums and run accounting](adult-a-c1-lr-b8b48233c59b80ad.json)
