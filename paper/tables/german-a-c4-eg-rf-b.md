# German Credit EG-RF versus B-RF, Experiment A

Contrast C4 compares the equalized-odds Exponentiated Gradient reduction (EG-RF) with its baseline random forest comparator (B-RF) on split `s0` at prediction seed 3000. Both arms use the same 200 held-out observations.

Differences are EG-RF minus B-RF, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor EG-RF.

| Endpoint | B-RF mean (%) | EG-RF mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 65.03 | 65.32 | +0.29 | [-0.02, +0.60] | [-0.35, +1.03] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 22.25 | 21.61 | -0.64 | [-1.80, +0.64] | [-2.69, +2.25] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

The reduction and comparator share the forest seed within each pair. The reduction score is the probability of a favorable decision. Its Brier scores and the paired Brier differences are undefined because Brier scoring requires an outcome probability.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C4 --dataset german --comparison eg-rf-b
```

[Full-precision estimates, input checksums and run accounting](german-a-c4-eg-rf-b-110a0220046691ff.json)
