# German Credit TO(B-RF) versus B-RF, Experiment A

ThresholdOptimizer uses the validation scores of each fitted B-RF parent. Contrast C5 pairs TO(B-RF) with that same parent on split `s0` at prediction seed 3000. The registered test set has 200 held-out observations.

Differences are TO(B-RF) minus B-RF, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor TO(B-RF).

| Endpoint | B-RF mean (%) | TO(B-RF) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 65.03 | 63.17 | -1.86 | [-2.88, -0.83] | [-4.85, +1.16] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 22.25 | 11.65 | -10.60 | [-13.47, -7.54] | [-27.69, +18.50] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| TO(B-RF) fits | 30 | 30 | 30 | 0 | 0 |
| TO(B-RF) predictions | 30 | 30 | 30 | 0 | 0 |
| B-RF fits | 30 | 30 | 30 | 0 | 0 |
| B-RF predictions | 30 | 30 | 30 | 0 | 0 |

ThresholdOptimizer supplies favorable-decision probabilities. Its Brier score and the paired Brier difference are undefined because Brier scoring requires outcome probabilities.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C5 --dataset german --comparison to-b-rf
```

[Full-precision estimates, input checksums and run accounting](german-a-c5-to-b-rf-37f4b3416c2aac90.json)
