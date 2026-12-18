# Adversarial debiasing versus the matched neural network

Experiment A contrast C2 compares adversarial debiasing (ADB, adversary loss weight 0.1) with the matched neural network (NN). Both use 50 epochs, split `s0`, prediction seed 3000 and the same 30 planned training seeds. Differences are ADB minus NN in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor ADB.

Brackets give pointwise 95% combined bootstrap intervals. Each draw resamples matched training seeds and uses a common resample of the held-out observations for both arms and all seeds. The linked dataset tables also report fixed-test intervals, which resample paired seeds on the original test observations.

| Dataset | Test rows | Matched seeds | Balanced accuracy Δ (pp) | Equalized-odds gap Δ (pp) |
| --- | ---: | ---: | ---: | ---: |
| [German Credit](german-a-c2.md) | 200 | 30 / 30 | -0.90 [-3.87, +1.88] | +15.54 [+2.07, +25.08] |
| [COMPAS](compas-a-c2.md) | 1,443 | 30 / 30 | -1.09 [-2.16, -0.25] | +1.03 [-3.39, +6.90] |
| [Taiwan Credit](taiwan-a-c2.md) | 6,000 | 30 / 30 | -0.08 [-0.26, +0.08] | +2.72 [-0.07, +4.20] |
| [Adult Census](adult-a-c2.md) | 9,769 | 30 / 30 | -1.33 [-1.76, -0.91] | -1.21 [-12.48, +9.91] |

The Adult Census combined interval resamples 9,758 entities, keeping identical records together.

Regenerate all four comparisons from the repository root.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --all-c2
```
