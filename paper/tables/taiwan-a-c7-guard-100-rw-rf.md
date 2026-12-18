# Taiwan Credit guard at threshold 100 versus RW-RF, Experiment A

Both validation groups must have at least 100 observations. The guard selects raw CEO(ADB) when its validation utility checks and any enabled group size check pass. Otherwise it selects RW-RF. Contrast C7 compares the guard with RW-RF on split `s0` at prediction seed 3000. The registered test set has 6000 held-out observations.

Differences are Guard[100] minus RW-RF, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor the guard.

| Endpoint | RW-RF mean (%) | Guard[100] mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 65.94 | 62.81 | -3.13 | [-3.57, -2.65] | [-4.08, -2.16] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 1.99 | 14.49 | +12.51 | [+10.38, +14.64] | [+7.64, +15.25] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |
| --- | ---: | ---: | ---: | ---: | ---: |
| Guard[100] policy decisions | 30 | 30 | 30 | 0 | 0 |
| RW-RF fits | 30 | 30 | 30 | 0 | 0 |
| RW-RF predictions | 30 | 30 | 30 | 0 | 0 |

Across 30 recorded validation decisions, the guard selected CEO(ADB) 30 times and RW-RF 0 times. Raw candidate failures totaled 0. Selected-source failures totaled 0. Each arm's marginal summary uses every completed prediction for that arm.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C7 --dataset taiwan --comparison guard-100-rw-rf
```

[Full-precision estimates, input checksums and run accounting](taiwan-a-c7-guard-100-rw-rf-4231435b21e30a74.json)
