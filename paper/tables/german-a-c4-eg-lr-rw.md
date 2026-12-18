# German Credit EG-LR versus RW-LR, Experiment A

Contrast C4 compares the equalized-odds Exponentiated Gradient reduction (EG-LR) with its reweighted logistic regression comparator (RW-LR) on split `s0` at prediction seed 3000. Both arms use the same 200 held-out observations.

Differences are EG-LR minus RW-LR, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor EG-LR.

| Endpoint | RW-LR mean (%) | EG-LR mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 62.02 | 60.60 | -1.43 | -1.43 (single conditional value) | [-5.83, +3.10] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 9.66 | 9.66 | +0.00 | +0.00 (single conditional value) | [-15.34, +16.28] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

The two arms use the same training-seed assignments and fixed prediction seed. The reduction score is the probability of a favorable decision. Its Brier scores and the paired Brier differences are undefined because Brier scoring requires an outcome probability.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C4 --dataset german --comparison eg-lr-rw
```

[Full-precision estimates, input checksums and run accounting](german-a-c4-eg-lr-rw-0c332215ae8f4b76.json)
