# Adult Census adversarial debiasing versus the matched neural network, Experiment A

Both neural networks trained for 50 epochs. Contrast C2 compares adversarial debiasing (ADB, adversary loss weight 0.1) with the matched neural network (NN) on split `s0` at prediction seed 3000. Both arms use the same 9769 held-out observations.

Differences are ADB minus NN, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor adversarial debiasing.

| Endpoint | NN mean (%) | ADB mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 77.89 | 76.56 | -1.33 | [-1.58, -1.10] | [-1.76, -0.91] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 12.12 | 10.91 | -1.21 | [-2.37, -0.02] | [-12.48, +9.91] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples whole identical-record blocks within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C2 --dataset adult
```

[Full-precision estimates, input checksums and run accounting](adult-a-c2-244c63c5a60d43d7.json)
