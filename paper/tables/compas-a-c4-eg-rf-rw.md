# COMPAS EG-RF versus RW-RF, Experiment A

Contrast C4 compares the equalized-odds Exponentiated Gradient reduction (EG-RF) with its reweighted random forest comparator (RW-RF) on split `s0` at prediction seed 3000. Both arms use the same 1443 held-out observations.

Differences are EG-RF minus RW-RF, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor EG-RF.

| Endpoint | RW-RF mean (%) | EG-RF mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 61.14 | 61.10 | -0.04 | [-0.20, +0.12] | [-0.40, +0.33] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 5.40 | 7.03 | +1.64 | [+1.08, +2.20] | [-1.70, +2.75] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

The reduction and comparator share the forest seed within each pair. The reduction score is the probability of a favorable decision. Its Brier scores and the paired Brier differences are undefined because Brier scoring requires an outcome probability.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C4 --dataset compas --comparison eg-rf-rw
```

[Full-precision estimates, input checksums and run accounting](compas-a-c4-eg-rf-rw-b8279e868d79902e.json)
