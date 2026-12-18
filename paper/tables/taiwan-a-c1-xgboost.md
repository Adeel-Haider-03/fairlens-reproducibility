# Taiwan Credit XGBoost, Experiment A

Contrast C1 compares reweighted with baseline XGBoost on split `s0` at prediction seed 3000. Both arms use the same 6000 held-out observations.

Differences are reweighted minus baseline, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor reweighting.

| Endpoint | Baseline mean (%) | Reweighted mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 65.35 | 64.66 | -0.70 | [-0.70, -0.70] | [-1.57, +0.17] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 1.41 | 2.44 | +1.03 | [+1.03, +1.03] | [-3.26, +4.25] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --dataset taiwan --family XGBoost
```

[Full-precision estimates, input checksums and run accounting](taiwan-a-c1-xgboost-85fbeb4ec45005a5.json)
