# German Credit guard at threshold 100 versus RW-RF, Experiment A

Both validation groups must have at least 100 observations. The guard selects raw CEO(ADB) when its validation utility checks and any enabled group size check pass. Otherwise it selects RW-RF. Contrast C7 compares the guard with RW-RF on split `s0` at prediction seed 3000. The registered test set has 200 held-out observations.

Differences are Guard[100] minus RW-RF, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor the guard.

| Endpoint | RW-RF mean (%) | Guard[100] mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 65.25 | 65.25 | +0.00 | [+0.00, +0.00] | [+0.00, +0.00] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 20.70 | 20.70 | +0.00 | [+0.00, +0.00] | [+0.00, +0.00] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| Guard[100] policy decisions | 30 | 30 | 30 | 0 | 0 |
| RW-RF fits | 30 | 30 | 30 | 0 | 0 |
| RW-RF predictions | 30 | 30 | 30 | 0 | 0 |

Across 30 recorded validation decisions, the guard selected CEO(ADB) 0 times and RW-RF 30 times. Raw candidate failures totaled 1. Selected-source failures totaled 0. Each arm's marginal summary uses every completed prediction for that arm.
The smaller validation group fell below the support threshold on every seed.

Recorded fallback triggers were accuracy (4), candidate failed (1), support (30). A decision can have multiple triggers.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C7 --dataset german --comparison guard-100-rw-rf
```

[Full-precision estimates, input checksums and run accounting](german-a-c7-guard-100-rw-rf-82068a5c7ee82cf0.json)
