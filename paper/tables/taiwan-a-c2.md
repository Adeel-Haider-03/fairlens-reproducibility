# Taiwan Credit adversarial debiasing versus the matched neural network, Experiment A

Both neural networks trained for 50 epochs. Contrast C2 compares adversarial debiasing (ADB, adversary loss weight 0.1) with the matched neural network (NN) on split `s0` at prediction seed 3000. Both arms use the same 6000 held-out observations.

Differences are ADB minus NN, in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor adversarial debiasing.

| Endpoint | NN mean (%) | ADB mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced accuracy | 65.75 | 65.66 | -0.08 | [-0.18, +0.02] | [-0.26, +0.08] | 30 / 30 | 10,000 / 10,000 |
| Equalized-odds gap | 1.16 | 3.89 | +2.72 | [+1.45, +4.15] | [-0.07, +4.20] | 30 / 30 | 10,000 / 10,000 |

Both arms produced predictions for 30 of the 30 planned seed pairs.

Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise 95% percentile intervals. The fixed-test view resamples paired training seeds. The combined view also resamples test rows within group and outcome, using the same test draw for every arm and seed.

Regenerate from the repository root using the reference Python environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --contrast C2 --dataset taiwan
```

[Full-precision estimates, input checksums and run accounting](taiwan-a-c2-24aa52331003e59c.json)
