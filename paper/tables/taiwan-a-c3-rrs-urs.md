# Taiwan Credit RRS-ADB versus URS-ADB, Experiment A

RRS-ADB samples training rows with reweighing probabilities, URS-ADB samples uniformly, and ADB uses the original rows. The two resampled fits use common random draws at sampler seed 5000 and train with unit weights. Contrast C3 compares RRS-ADB with URS-ADB on split `s0` at prediction seed 3000. Both arms use the same 6000 held-out observations.

Differences are RRS-ADB minus URS-ADB, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor RRS-ADB.

| Endpoint | URS-ADB mean (%) | RRS-ADB mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 65.12 | 65.15 | +0.04 | [-0.31, +0.37] | [-0.52, +0.60] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 3.46 | 2.87 | -0.60 | [-2.09, +0.68] | [-3.62, +2.41] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C3 --dataset taiwan --comparison rrs-urs
```

[Full-precision estimates, input checksums and run accounting](taiwan-a-c3-rrs-urs-8463d786e074d299.json)
