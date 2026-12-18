# Experiment A S2 · Adaptive versus fixed calibrated equalized odds

Differences are the legacy adaptive policy minus raw weighted calibrated equalized odds, CEO(ADB). Both use the same fitted adversarial debiasing model. The adaptive policy clips its scores to [0.001, 0.999] and fits three CEO variants on validation rows. It requires at least 50 observations in each validation group, accuracy at least as high as the majority-class rate (tolerance 10⁻⁹), balanced accuracy of at least 55% and a favorable prediction rate of 2%–98% inclusive. Among eligible variants it minimizes the absolute validation statistical parity difference after rounding to four decimals. Ties favor false-negative rate (FNR), then false-positive rate (FPR), then weighted cost. If none qualify it uses the reweighted random forest (RW-RF). The raw comparator uses unclipped scores and strict mixing-rate checks.

Each comparison uses split `s0`, training seeds 1000–1029 and prediction seed 3000. Changes are percentage points. Higher balanced accuracy and a smaller equalized-odds gap favor the first system. All intervals are pointwise 95% intervals. Brackets show combined bootstrap intervals over matched training seeds and test observations, keeping identical Adult records together. Each dataset link gives fixed-test intervals, policy decisions and full-precision evidence.

The legacy implementation compares uniform draws directly with fitted mixing rates, even when those rates fall outside the probability domain. The tables flag these fits and selections separately from execution failures. This comparison measures the entire policy on controlled parents. It cannot isolate the effect of choosing a cost function.

| Dataset | Matched pairs | Balanced accuracy Δ | Equalized-odds gap Δ |
| --- | ---: | ---: | ---: |
| [German Credit](german-a-s2-adaptive-ceo.md) | 29/30 (valid-only) | +4.82 [+0.14, +9.56] | -11.49 [-27.38, +5.66] |
| [COMPAS](compas-a-s2-adaptive-ceo.md) | 30/30 | -4.94 [-7.34, -2.65] | -6.19 [-15.36, +3.39] |
| [Taiwan Credit](taiwan-a-s2-adaptive-ceo.md) | 30/30 | +1.18 [+0.38, +2.05] | -8.57 [-14.91, -1.94] |
| [Adult Census](adult-a-s2-adaptive-ceo.md) | 30/30 | +0.88 [+0.49, +1.23] | -25.45 [-30.51, -14.63] |

## What the adaptive policy selected

FNR, FPR, weighted and RW-RF count selections over all decisions. Each seed contributes three candidate fits. A dataset with only fallback decisions evaluates the forest against raw CEO.

| Dataset | FNR | FPR | Weighted | RW-RF | Fits with invalid rates | Selected with invalid rates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| German Credit | 0 | 0 | 0 | 30 | 33/90 | 0 |
| COMPAS | 1 | 20 | 9 | 0 | 32/90 | 0 |
| Taiwan Credit | 1 | 28 | 1 | 0 | 2/90 | 0 |
| Adult Census | 28 | 2 | 0 | 0 | 0/90 | 0 |

## Accepted candidates versus the forest fallback

The comparator here is RW-RF. A candidate can outperform raw CEO and still lose balanced accuracy or widen the gap relative to RW-RF. The last column counts each affected acceptance once. A dash means there were no evaluable acceptances.

| Dataset | Lower balanced accuracy | Wider gap | Either |
| --- | ---: | ---: | ---: |
| German Credit | — | — | — |
| COMPAS | 21/30 | 30/30 | 30/30 |
| Taiwan Credit | 28/30 | 29/30 | 30/30 |
| Adult Census | 30/30 | 1/30 | 30/30 |

Regenerate from the repository root in the reference environment.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.sensitivity_a --contrast S2
```
