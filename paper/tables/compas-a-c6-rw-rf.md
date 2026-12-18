# COMPAS CEO(RW-RF) versus TO(RW-RF), Experiment A

Contrast C6 compares Calibrated Equalized Odds (CEO) with ThresholdOptimizer (TO). For each training seed, both postprocessors use validation scores from the same fitted RW-RF parent and are evaluated on split `s0` at prediction seed 3000. The registered test set has 1443 held-out observations.

Differences are CEO(RW-RF) minus TO(RW-RF), in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor CEO(RW-RF).

| Endpoint | TO(RW-RF) mean (%) | CEO(RW-RF) mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 59.27 | 61.13 | +1.86 | [+1.37, +2.39] | [+0.39, +3.39] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 4.11 | 8.79 | +4.68 | [+3.77, +5.57] | [-4.58, +10.08] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| CEO(RW-RF) fits | 30 | 30 | 30 | 0 | 0 |
| CEO(RW-RF) predictions | 30 | 30 | 30 | 0 | 0 |
| TO(RW-RF) fits | 30 | 30 | 30 | 0 | 0 |
| TO(RW-RF) predictions | 30 | 30 | 30 | 0 | 0 |

The linked single-arm summaries use every completed prediction for each postprocessor. CEO returns sampled outcome scores. TO returns the probability of a favorable decision. CEO's Brier score uses its returned scores, while TO's Brier score and the paired Brier difference are undefined.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C6 --dataset compas --comparison rw-rf
```

[Full-precision estimates, input checksums and run accounting](compas-a-c6-rw-rf-33e546cdae23eeda.json)
