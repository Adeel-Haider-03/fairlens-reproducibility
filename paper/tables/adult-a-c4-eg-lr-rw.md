# Adult Census EG-LR versus RW-LR, Experiment A

Contrast C4 compares the equalized-odds Exponentiated Gradient reduction (EG-LR) with its reweighted logistic regression comparator (RW-LR) on split `s0` at prediction seed 3000. Both arms use the same 9769 held-out observations.

Differences are EG-LR minus RW-LR, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor EG-LR.

| Endpoint | RW-LR mean (%) | EG-LR mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 76.00 | 75.63 | -0.37 | -0.37 (single conditional value) | [-0.73, -0.01] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 1.33 | 10.17 | +8.84 | +8.84 (single conditional value) | [-2.15, +12.79] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

The two arms use the same training-seed assignments and fixed prediction seed. The reduction score is the probability of a favorable decision. Its Brier scores and the paired Brier differences are undefined because Brier scoring requires an outcome probability.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples whole identical-record blocks within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C4 --dataset adult --comparison eg-lr-rw
```

[Full-precision estimates, input checksums and run accounting](adult-a-c4-eg-lr-rw-578c81e94e461f1c.json)
