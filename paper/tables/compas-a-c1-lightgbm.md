# COMPAS LightGBM, Experiment A

Contrast C1 compares reweighted with baseline LightGBM on split `s0` at prediction seed 3000. Both arms use the same 1443 held-out observations.

Differences are reweighted minus baseline, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor reweighting.

| Endpoint | Baseline mean (%) | Reweighted mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 63.96 | 64.04 | +0.08 | [+0.08, +0.08] | [-1.20, +1.36] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 17.19 | 1.82 | -15.37 | [-15.37, -15.37] | [-20.87, -0.93] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --dataset compas --family LightGBM
```

[Full-precision estimates, input checksums and run accounting](compas-a-c1-lightgbm-5f3f08661fe8eac8.json)
