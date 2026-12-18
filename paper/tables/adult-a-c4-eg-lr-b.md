# Adult Census EG-LR versus B-LR, Experiment A

Contrast C4 compares the equalized-odds Exponentiated Gradient reduction (EG-LR) with its baseline logistic regression comparator (B-LR) on split `s0` at prediction seed 3000. Both arms use the same 9769 held-out observations.

Differences are EG-LR minus B-LR, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor EG-LR.

| Endpoint | B-LR mean (%) | EG-LR mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 76.23 | 75.63 | -0.60 | -0.60 (single conditional value) | [-0.88, -0.32] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 14.97 | 10.17 | -4.80 | -4.80 (single conditional value) | [-7.39, -2.61] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

The two arms use the same training-seed assignments and fixed prediction seed. The reduction score is the probability of a favorable decision. Its Brier scores and the paired Brier differences are undefined because Brier scoring requires an outcome probability.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples whole identical-record blocks within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C4 --dataset adult --comparison eg-lr-b
```

[Full-precision estimates, input checksums and run accounting](adult-a-c4-eg-lr-b-1bf40725bd689656.json)
