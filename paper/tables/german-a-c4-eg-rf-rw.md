# German Credit EG-RF versus RW-RF, Experiment A

Contrast C4 compares the equalized-odds Exponentiated Gradient reduction (EG-RF) with its reweighted random forest comparator (RW-RF) on split `s0` at prediction seed 3000. Both arms use the same 200 held-out observations.

Differences are EG-RF minus RW-RF, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor EG-RF.

| Endpoint | RW-RF mean (%) | EG-RF mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 65.25 | 65.32 | +0.07 | [-0.68, +0.80] | [-1.22, +1.45] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 20.70 | 21.61 | +0.91 | [-1.16, +3.05] | [-3.17, +6.00] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

The reduction and comparator share the forest seed within each pair. The reduction score is the probability of a favorable decision. Its Brier scores and the paired Brier differences are undefined because Brier scoring requires an outcome probability.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C4 --dataset german --comparison eg-rf-rw
```

[Full-precision estimates, input checksums and run accounting](german-a-c4-eg-rf-rw-6e28b004aa8006d5.json)
