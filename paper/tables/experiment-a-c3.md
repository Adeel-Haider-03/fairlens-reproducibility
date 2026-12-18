# Weighted and uniform resampling for adversarial debiasing

Experiment A contrast C3 compares three ways to train adversarial debiasing. RRS-ADB samples rows with probabilities proportional to their reweighing weights. URS-ADB samples uniformly. ADB uses the original training rows. The two resampling methods draw with replacement using the same random uniforms at sampler seed 5000. The training draw for each method stays fixed across the 30 training seeds. All three methods use split `s0` and prediction seed 3000.

Differences are the first method minus the second in percentage points. Higher balanced accuracy and a lower equalized-odds gap favor the first method. Brackets show pointwise 95% combined bootstrap intervals from matched training seeds and a shared test resample. Each comparison links to its fixed-test interval, secondary endpoints and input evidence.

## German Credit

200 held-out observations.

| Comparison | Matched seeds | Balanced accuracy Δ (pp) | Equalized-odds gap Δ (pp) |
| --- | ---: | ---: | ---: |
| [RRS-ADB − URS-ADB](german-a-c3-rrs-urs.md) | 30 / 30 | -2.15 [-5.04, +0.60] | -9.93 [-17.78, -0.18] |
| [RRS-ADB − ADB](german-a-c3-rrs-adb.md) | 30 / 30 | -2.29 [-5.14, +0.53] | -8.22 [-17.59, +0.71] |
| [URS-ADB − ADB](german-a-c3-urs-adb.md) | 30 / 30 | -0.14 [-3.02, +2.91] | +1.71 [-7.99, +9.36] |

## COMPAS

1,443 held-out observations.

| Comparison | Matched seeds | Balanced accuracy Δ (pp) | Equalized-odds gap Δ (pp) |
| --- | ---: | ---: | ---: |
| [RRS-ADB − URS-ADB](compas-a-c3-rrs-urs.md) | 30 / 30 | -0.26 [-1.37, +0.80] | -6.38 [-10.93, -2.03] |
| [RRS-ADB − ADB](compas-a-c3-rrs-adb.md) | 30 / 30 | -0.74 [-1.78, +0.22] | -9.14 [-13.39, -4.85] |
| [URS-ADB − ADB](compas-a-c3-urs-adb.md) | 30 / 30 | -0.48 [-1.22, +0.24] | -2.76 [-5.82, +0.40] |

## Taiwan Credit

6,000 held-out observations.

| Comparison | Matched seeds | Balanced accuracy Δ (pp) | Equalized-odds gap Δ (pp) |
| --- | ---: | ---: | ---: |
| [RRS-ADB − URS-ADB](taiwan-a-c3-rrs-urs.md) | 30 / 30 | +0.04 [-0.52, +0.60] | -0.60 [-3.62, +2.41] |
| [RRS-ADB − ADB](taiwan-a-c3-rrs-adb.md) | 30 / 30 | -0.51 [-1.00, -0.04] | -1.02 [-3.52, +1.67] |
| [URS-ADB − ADB](taiwan-a-c3-urs-adb.md) | 30 / 30 | -0.55 [-1.08, -0.03] | -0.42 [-2.34, +1.44] |

## Adult Census

9,769 held-out observations. The combined view resamples 9,758 entities, keeping identical records together.

| Comparison | Matched seeds | Balanced accuracy Δ (pp) | Equalized-odds gap Δ (pp) |
| --- | ---: | ---: | ---: |
| [RRS-ADB − URS-ADB](adult-a-c3-rrs-urs.md) | 30 / 30 | +2.45 [+1.73, +3.14] | -11.61 [-15.92, -4.26] |
| [RRS-ADB − ADB](adult-a-c3-rrs-adb.md) | 30 / 30 | +0.33 [-0.23, +0.89] | -4.88 [-8.31, +1.59] |
| [URS-ADB − ADB](adult-a-c3-urs-adb.md) | 30 / 30 | -2.12 [-2.80, -1.49] | +6.73 [+3.34, +10.08] |

Regenerate all 12 comparisons from the repository root.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --all-c3
```
