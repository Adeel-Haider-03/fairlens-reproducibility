# COMPAS TabNet, Experiment A

Contrast C1 compares reweighted with baseline TabNet on split `s0` at prediction seed 3000. Both arms use the same 1443 held-out observations.

Differences are reweighted minus baseline, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor reweighting.

| Endpoint | Baseline mean (%) | Reweighted mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 63.69 | 63.66 | -0.03 | [-0.41, +0.39] | [-0.70, +0.66] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 21.29 | 11.22 | -10.07 | [-12.24, -8.04] | [-12.94, -6.25] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --dataset compas --family TabNet
```

[Full-precision estimates, input checksums and run accounting](compas-a-c1-tabnet-4144689b46ae3419.json)
