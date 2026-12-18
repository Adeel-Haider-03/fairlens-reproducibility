# German Credit guard at threshold 25 versus CEO(ADB), Experiment A

Both validation groups must have at least 25 observations. The guard selects raw CEO(ADB) when its validation utility checks and any enabled group size check pass. Otherwise it selects RW-RF. Contrast C7 compares the guard with CEO(ADB) on split `s0` at prediction seed 3000. The registered test set has 200 held-out observations.

Differences are Guard[25] minus CEO(ADB), in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor the guard.

| Endpoint | CEO(ADB) mean (%) | Guard[25] mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 60.49 | 60.34 | -0.15 | [-0.62, +0.29] | [-1.37, +0.90] | 29 / 29 | 10,000 / 10,000 |
| Equalized-odds gap | 32.06 | 26.99 | -5.07 | [-10.31, -1.10] | [-13.11, +0.71] | 29 / 29 | 10,000 / 10,000 |

Both arms produced predictions for 29 of the 30 planned seed pairs.

These valid-only estimates use the available matched pairs. 1 failed postprocessor fit attempt (research.methods.postprocessing.PostprocessingFitError, CEO fitted invalid mixing probabilities/base rates; raw failure retained without clamping).

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| Guard[25] policy decisions | 30 | 30 | 30 | 0 | 0 |
| CEO(ADB) fits | 30 | 30 | 29 | 1 | 0 |
| CEO(ADB) predictions | 30 | 29 | 29 | 0 | 1 |

Across 30 recorded validation decisions, the guard selected CEO(ADB) 25 times and RW-RF 5 times. Raw candidate failures totaled 1. Selected-source failures totaled 0. Each arm's marginal summary uses every completed prediction for that arm.

Recorded fallback triggers were accuracy (4), candidate failed (1). A decision can have multiple triggers.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C7 --dataset german --comparison guard-25-ceo
```

[Full-precision estimates, input checksums and run accounting](german-a-c7-guard-25-ceo-13b3cdf0af8768ca.json)
