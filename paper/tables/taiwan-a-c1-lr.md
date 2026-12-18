# Taiwan Credit logistic regression, Experiment A

Contrast C1 compares reweighted with baseline logistic regression on split `s0` at prediction seed 3000. Both arms use the same 6000 held-out observations.

Differences are reweighted minus baseline, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor reweighting.

| Endpoint | Baseline mean (%) | Reweighted mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 61.20 | 60.84 | -0.37 | -0.37 (single conditional value) | [-0.83, +0.10] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 4.34 | 1.96 | -2.38 | -2.38 (single conditional value) | [-7.19, +4.96] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --dataset taiwan --family LR
```

[Full-precision estimates, input checksums and run accounting](taiwan-a-c1-lr-871be82f987a4af3.json)
