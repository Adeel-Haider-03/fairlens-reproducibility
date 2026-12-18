# German Credit random forests, Experiment A

Contrast C1 compares reweighted with baseline random forests on split `s0` at prediction seed 3000. Both arms use the same 200 held-out observations.

Differences are reweighted minus baseline, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor reweighting.

| Endpoint | Baseline mean (%) | Reweighted mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 65.03 | 65.25 | +0.22 | [-0.51, +0.98] | [-1.08, +1.54] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 22.25 | 20.70 | -1.55 | [-3.67, +0.55] | [-5.75, +2.42] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --dataset german --family RF
```

[Full-precision estimates, input checksums and run accounting](german-a-c1-rf-700d8e8cc020142f.json)
