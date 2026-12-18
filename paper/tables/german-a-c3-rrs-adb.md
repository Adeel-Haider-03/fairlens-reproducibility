# German Credit RRS-ADB versus ADB, Experiment A

RRS-ADB samples training rows with reweighing probabilities, URS-ADB samples uniformly, and ADB uses the original rows. The two resampled fits use common random draws at sampler seed 5000 and train with unit weights. Contrast C3 compares RRS-ADB with ADB on split `s0` at prediction seed 3000. Both arms use the same 200 held-out observations.

Differences are RRS-ADB minus ADB, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor RRS-ADB.

| Endpoint | ADB mean (%) | RRS-ADB mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 62.71 | 60.42 | -2.29 | [-3.29, -1.10] | [-5.14, +0.53] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 28.01 | 19.79 | -8.22 | [-12.17, -4.13] | [-17.59, +0.71] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C3 --dataset german --comparison rrs-adb
```

[Full-precision estimates, input checksums and run accounting](german-a-c3-rrs-adb-16e039ce9349c19a.json)
