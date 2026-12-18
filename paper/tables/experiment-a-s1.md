# Experiment A S1 · Changing the validation guard’s fallback

Both guards evaluate the same weighted calibrated equalized odds candidate after adversarial debiasing, CEO(ADB). They require validation accuracy at least as high as the majority-class rate, balanced accuracy of at least 55%, a favorable prediction rate of 2%–98% inclusive and at least τ observations in each validation group. At τ = 0 only the size check is off. On rejection or candidate failure the first guard uses reweighted logistic regression (RW-LR) and the second uses a reweighted random forest (RW-RF). Differences are the LR guard minus the RF guard.

Each comparison uses split `s0`, training seeds 1000–1029 and prediction seed 3000. Changes are percentage points. Higher balanced accuracy and a smaller equalized-odds gap favor the first system. All intervals are pointwise 95% intervals. Brackets show combined bootstrap intervals over matched training seeds and test observations, keeping identical Adult records together. Each dataset link gives fixed-test intervals, policy decisions and full-precision evidence.

Each threshold reuses the same training seeds. The fallback can change the selected predictions only on rejection. When both guards accept every candidate, zero observed differences tell us nothing about how the two fallback models would compare if used.

The fallback column counts selections per guard. The next column counts pairs with at least one different test decision.

| Dataset | τ | Matched pairs | Fallback | Different decisions | Balanced accuracy Δ | Equalized-odds gap Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [German Credit](german-a-s1-guard-0.md) | 0 | 30/30 | 5 | 5 | -0.58 [-1.82, +0.33] | -1.88 [-7.69, +4.72] |
| [German Credit](german-a-s1-guard-25.md) | 25 | 30/30 | 5 | 5 | -0.58 [-1.82, +0.33] | -1.88 [-7.69, +4.72] |
| [German Credit](german-a-s1-guard-50.md) | 50 | 30/30 | 30 | 30 | -3.22 [-8.18, +1.80] | -11.04 [-37.29, +25.03] |
| [German Credit](german-a-s1-guard-100.md) | 100 | 30/30 | 30 | 30 | -3.22 [-8.18, +1.80] | -11.04 [-37.29, +25.03] |
| [COMPAS](compas-a-s1-guard-0.md) | 0 | 30/30 | 1 | 1 | +0.09 [+0.00, +0.37] | +0.07 [-0.30, +0.46] |
| [COMPAS](compas-a-s1-guard-25.md) | 25 | 30/30 | 1 | 1 | +0.09 [+0.00, +0.37] | +0.07 [-0.30, +0.46] |
| [COMPAS](compas-a-s1-guard-50.md) | 50 | 30/30 | 1 | 1 | +0.09 [+0.00, +0.37] | +0.07 [-0.30, +0.46] |
| [COMPAS](compas-a-s1-guard-100.md) | 100 | 30/30 | 1 | 1 | +0.09 [+0.00, +0.37] | +0.07 [-0.30, +0.46] |
| [Taiwan Credit](taiwan-a-s1-guard-0.md) | 0 | 30/30 | 0 | 0 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| [Taiwan Credit](taiwan-a-s1-guard-25.md) | 25 | 30/30 | 0 | 0 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| [Taiwan Credit](taiwan-a-s1-guard-50.md) | 50 | 30/30 | 0 | 0 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| [Taiwan Credit](taiwan-a-s1-guard-100.md) | 100 | 30/30 | 0 | 0 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| [Adult Census](adult-a-s1-guard-0.md) | 0 | 30/30 | 0 | 0 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| [Adult Census](adult-a-s1-guard-25.md) | 25 | 30/30 | 0 | 0 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| [Adult Census](adult-a-s1-guard-50.md) | 50 | 30/30 | 0 | 0 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| [Adult Census](adult-a-s1-guard-100.md) | 100 | 30/30 | 0 | 0 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |

Regenerate from the repository root in the reference environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.sensitivity_a --contrast S1
```
