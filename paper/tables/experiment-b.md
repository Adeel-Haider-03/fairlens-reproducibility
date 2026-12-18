# Experiment B · sensitivity to data splits

[Registered procedure](../../research/analysis_plan.md#6-procedures-by-experiment) · [COMPAS screening-date sensitivity](compas-d21.md)

The same training seed (1000) and prediction seed (3000) apply to ten partitions of each dataset. Each difference compares systems on the same split. Means give each available pair equal weight. Brackets give pointwise 95% percentile intervals from 10,000 paired split draws (PCG64, seed 4000). They describe variation under this partition procedure on the available dataset. Test sets overlap. The shared s0/m0 run also appears in Experiment A.

Estimates are percentage points, left minus right. Higher balanced accuracy (BA) and a smaller equalized-odds gap (EO gap) favor the left system. **Joint** counts splits on which the gap narrowed and BA fell by at most 2 points or rose. **Recall loss** counts splits on which either group's recall fell by more than 2 points. The events can overlap. Frequencies are descriptive.

| Dataset | All 44 comparisons | Main split figure | All 80 endpoints | Raw fit failures | Blocked predictions |
| --- | --- | --- | --- | ---: | ---: |
| German Credit | [Results and policies](german-b.md) | [View figure](../figures/german-b-splits.png) | [TSV](german-b-endpoints.tsv) | 27 | 27 |
| COMPAS | [Results and policies](compas-b.md) | [View figure](../figures/compas-b-splits.png) | [TSV](compas-b-endpoints.tsv) | 0 | 0 |
| Taiwan Credit | [Results and policies](taiwan-b.md) | [View figure](../figures/taiwan-b-splits.png) | [TSV](taiwan-b-endpoints.tsv) | 0 | 0 |
| Adult Census | [Results and policies](adult-b.md) | [View figure](../figures/adult-b-splits.png) | [TSV](adult-b-endpoints.tsv) | 0 | 0 |

## C1 · Reweighing versus baseline

Reweighing narrowed the mean EO gap in **19 of 20 comparisons**. In 12 of 20, the pointwise gap interval was entirely below zero. Mean BA fell in 14 of 20 comparisons. Each comparison used all ten splits. These counts summarize related comparisons across five model families and four datasets.

Both intervals favored reweighing for random forests on German Credit. BA changed by +1.60 [+0.07, +3.05] points and the EO gap by −3.02 [−6.00, −0.44] points.

On COMPAS, the joint criterion was met on every split while reference-group recall also fell by more than 2 points on every split for logistic regression (−9.35 points on average) and LightGBM (−7.43 points on average). The joint criterion limits overall BA loss. It sets no floor for either group's recall.

| Dataset | Model family | BA | EO gap | Joint | Recall loss |
| --- | --- | ---: | ---: | ---: | ---: |
| German Credit | logistic regression | −0.62 [−1.85, +0.65] | −3.54 [−9.86, +3.28] | 5/10 | 1/10 |
| German Credit | random forests | +1.60 [+0.07, +3.05] | −3.02 [−6.00, −0.44] | 7/10 | 4/10 |
| German Credit | XGBoost | +0.39 [−0.87, +1.57] | −5.54 [−10.48, −0.38] | 5/10 | 2/10 |
| German Credit | LightGBM | −0.39 [−1.83, +1.04] | −3.98 [−8.01, −0.49] | 5/10 | 3/10 |
| German Credit | TabNet | −0.45 [−3.73, +2.61] | −2.08 [−8.88, +4.72] | 3/10 | 7/10 |
| COMPAS | logistic regression | −0.96 [−1.25, −0.68] | −16.64 [−18.14, −15.06] | 10/10 | 10/10 |
| COMPAS | random forests | −0.17 [−0.59, +0.19] | −4.32 [−5.32, −3.15] | 10/10 | 2/10 |
| COMPAS | XGBoost | −0.58 [−1.18, +0.00217] | −10.49 [−12.02, −8.95] | 9/10 | 10/10 |
| COMPAS | LightGBM | −0.43 [−0.76, −0.16] | −12.93 [−14.61, −10.99] | 10/10 | 10/10 |
| COMPAS | TabNet | −0.72 [−1.34, −0.12] | −9.95 [−13.68, −5.95] | 8/10 | 5/10 |
| Taiwan Credit | logistic regression | −0.17 [−0.30, −0.02] | −2.30 [−3.96, −0.58] | 7/10 | 0/10 |
| Taiwan Credit | random forests | +0.16 [+0.00065, +0.32] | +0.35 [−0.45, +1.23] | 4/10 | 0/10 |
| Taiwan Credit | XGBoost | −0.10 [−0.38, +0.15] | −1.79 [−2.97, −0.69] | 8/10 | 0/10 |
| Taiwan Credit | LightGBM | −0.00279 [−0.18, +0.17] | −1.45 [−2.09, −0.87] | 10/10 | 0/10 |
| Taiwan Credit | TabNet | +0.47 [−0.03, +0.95] | −0.17 [−0.99, +0.53] | 5/10 | 0/10 |
| Adult Census | logistic regression | −0.34 [−0.47, −0.22] | −1.58 [−6.69, +3.09] | 4/10 | 4/10 |
| Adult Census | random forests | +0.05 [−0.08, +0.19] | −0.11 [−0.71, +0.42] | 5/10 | 0/10 |
| Adult Census | XGBoost | +0.04 [−0.15, +0.21] | −1.46 [−5.16, +2.20] | 4/10 | 1/10 |
| Adult Census | LightGBM | −0.36 [−0.45, −0.27] | −0.76 [−3.85, +2.26] | 4/10 | 3/10 |
| Adult Census | TabNet | −0.46 [−1.97, +1.03] | −4.21 [−8.14, −0.02] | 5/10 | 5/10 |

## Other comparisons

B and RW denote baseline and reweighted training. LR is logistic regression and RF is random forest. ADB is adversarial debiasing and NN its neural-network control. RRS and URS use reweighted and uniform training draws at sampler seed 5000. EG is the Exponentiated Gradient reduction. CEO is calibrated equalized odds and TO is threshold optimization. Parentheses identify the fitted parent.

A dagger (†) marks an estimate conditional on the available pairs or completed runs. A dash denotes an unavailable value. Failure of a raw model remains visible even when a policy uses its fallback.

The raw CEO fits that fail on German Credit leave fewer pairs in some contrasts. OFF returns the candidate's raw status. Active policies can instead choose their fallback. On German Credit the smaller validation group has 38 rows. At thresholds 50 and 100 the guards always fall back, as does the legacy adaptive selector.

<details><summary>C2 · Adversarial debiasing</summary>

| Dataset | Comparison | Pairs | BA | EO gap |
| --- | --- | ---: | ---: | ---: |
| German Credit | C2 · ADB − NN | 10/10 | −11.06 [−12.82, −9.42] | +37.00 [+32.17, +42.13] |
| COMPAS | C2 · ADB − NN | 10/10 | +0.06 [−0.13, +0.26] | +2.63 [+1.00, +4.11] |
| Taiwan Credit | C2 · ADB − NN | 10/10 | −0.18 [−0.53, +0.13] | +4.16 [+0.52, +8.15] |
| Adult Census | C2 · ADB − NN | 10/10 | −0.53 [−0.80, −0.26] | −2.68 [−4.78, −0.53] |

</details>

<details><summary>C3 · Training-row resampling</summary>

| Dataset | Comparison | Pairs | BA | EO gap |
| --- | --- | ---: | ---: | ---: |
| German Credit | C3 · RRS-ADB − URS-ADB | 10/10 | −1.86 [−2.96, −0.76] | −12.78 [−20.28, −5.97] |
| German Credit | C3 · RRS-ADB − ADB | 10/10 | −1.95 [−2.50, −1.35] | −12.67 [−20.06, −5.11] |
| German Credit | C3 · URS-ADB − ADB | 10/10 | −0.10 [−1.18, +1.05] | +0.11 [−5.57, +5.40] |
| COMPAS | C3 · RRS-ADB − URS-ADB | 10/10 | +0.41 [+0.14, +0.67] | −0.23 [−4.58, +3.96] |
| COMPAS | C3 · RRS-ADB − ADB | 10/10 | −0.08 [−0.48, +0.31] | −1.00 [−4.01, +1.73] |
| COMPAS | C3 · URS-ADB − ADB | 10/10 | −0.49 [−0.72, −0.26] | −0.77 [−3.63, +1.86] |
| Taiwan Credit | C3 · RRS-ADB − URS-ADB | 10/10 | −0.26 [−1.05, +0.61] | −1.60 [−5.30, +1.98] |
| Taiwan Credit | C3 · RRS-ADB − ADB | 10/10 | −0.82 [−1.59, −0.04] | −4.78 [−7.04, −2.13] |
| Taiwan Credit | C3 · URS-ADB − ADB | 10/10 | −0.55 [−0.96, −0.16] | −3.18 [−7.52, +1.03] |
| Adult Census | C3 · RRS-ADB − URS-ADB | 10/10 | +1.94 [+0.61, +3.25] | −11.43 [−17.55, −4.63] |
| Adult Census | C3 · RRS-ADB − ADB | 10/10 | −1.10 [−1.60, −0.61] | +5.99 [+2.27, +10.41] |
| Adult Census | C3 · URS-ADB − ADB | 10/10 | −3.05 [−4.26, −1.84] | +17.41 [+12.78, +22.28] |

</details>

<details><summary>C4 · Equalized-odds reductions</summary>

| Dataset | Comparison | Pairs | BA | EO gap |
| --- | --- | ---: | ---: | ---: |
| German Credit | C4 · EG-LR − B-LR | 10/10 | −0.73 [−2.35, +1.18] | −4.34 [−9.27, +0.53] |
| German Credit | C4 · EG-LR − RW-LR | 10/10 | −0.11 [−1.18, +0.94] | −0.80 [−6.07, +5.21] |
| German Credit | C4 · EG-RF − B-RF | 10/10 | +0.69 [+0.21, +1.17] | +1.15 [−1.68, +4.57] |
| German Credit | C4 · EG-RF − RW-RF | 10/10 | −0.90 [−2.24, +0.49] | +4.17 [+0.28, +8.89] |
| COMPAS | C4 · EG-LR − B-LR | 10/10 | −2.47 [−3.22, −1.76] | −18.43 [−20.91, −15.78] |
| COMPAS | C4 · EG-LR − RW-LR | 10/10 | −1.51 [−2.14, −0.95] | −1.79 [−3.22, −0.41] |
| COMPAS | C4 · EG-RF − B-RF | 10/10 | −0.04 [−0.42, +0.35] | −3.35 [−4.93, −1.45] |
| COMPAS | C4 · EG-RF − RW-RF | 10/10 | +0.13 [−0.14, +0.43] | +0.97 [−0.18, +2.18] |
| Taiwan Credit | C4 · EG-LR − B-LR | 10/10 | −0.17 [−0.26, −0.08] | −2.56 [−3.36, −1.75] |
| Taiwan Credit | C4 · EG-LR − RW-LR | 10/10 | −4.6e−05 [−0.08, +0.08] | −0.26 [−1.45, +1.00] |
| Taiwan Credit | C4 · EG-RF − B-RF | 10/10 | +0.31 [+0.16, +0.46] | +0.28 [−0.19, +0.77] |
| Taiwan Credit | C4 · EG-RF − RW-RF | 10/10 | +0.15 [−0.02, +0.35] | −0.07 [−0.71, +0.52] |
| Adult Census | C4 · EG-LR − B-LR | 10/10 | −0.27 [−0.38, −0.16] | −3.09 [−5.71, −0.41] |
| Adult Census | C4 · EG-LR − RW-LR | 10/10 | +0.07 [−0.10, +0.23] | −1.50 [−4.63, +2.33] |
| Adult Census | C4 · EG-RF − B-RF | 10/10 | −0.27 [−0.41, −0.13] | +0.37 [−0.18, +0.95] |
| Adult Census | C4 · EG-RF − RW-RF | 10/10 | −0.32 [−0.45, −0.20] | +0.48 [−0.29, +1.26] |

</details>

<details><summary>C5 · Postprocessors against their parent</summary>

| Dataset | Comparison | Pairs | BA | EO gap |
| --- | --- | ---: | ---: | ---: |
| German Credit | C5 · CEO(B-LR) − B-LR | 7/10 | −6.63 [−8.84, −4.71] † | +19.29 [+11.22, +28.31] † |
| German Credit | C5 · TO(B-LR) − B-LR | 10/10 | −5.57 [−9.39, −2.08] | −0.82 [−6.55, +5.92] |
| German Credit | C5 · CEO(RW-LR) − RW-LR | 7/10 | −7.11 [−9.42, −5.10] † | −0.74 [−9.07, +9.79] † |
| German Credit | C5 · TO(RW-LR) − RW-LR | 10/10 | −5.71 [−9.24, −2.44] | +2.47 [−1.65, +6.54] |
| German Credit | C5 · CEO(B-RF) − B-RF | 3/10 | −9.17 [−10.36, −7.86] † | +16.65 [+6.82, +23.29] † |
| German Credit | C5 · TO(B-RF) − B-RF | 10/10 | +0.29 [−1.11, +1.77] | +1.73 [−6.22, +8.58] |
| German Credit | C5 · CEO(RW-RF) − RW-RF | 5/10 | −9.45 [−12.31, −7.60] † | +24.06 [+14.51, +31.80] † |
| German Credit | C5 · TO(RW-RF) − RW-RF | 10/10 | −1.73 [−2.81, −0.51] | +3.05 [−3.26, +9.71] |
| German Credit | C5 · CEO(NN) − NN | 8/10 | −8.24 [−11.53, −5.55] † | +14.21 [+6.65, +22.48] † |
| German Credit | C5 · TO(NN) − NN | 10/10 | −3.55 [−7.63, −0.33] | −0.25 [−4.64, +3.62] |
| German Credit | C5 · CEO(ADB) − ADB | 3/10 | −1.94 [−2.50, −0.83] † | +5.30 [+2.27, +6.82] † |
| German Credit | C5 · TO(ADB) − ADB | 10/10 | +6.46 [+3.69, +9.20] | −38.17 [−45.32, −31.06] |
| COMPAS | C5 · CEO(B-LR) − B-LR | 10/10 | −0.88 [−1.54, −0.38] | +1.94 [−2.24, +6.03] |
| COMPAS | C5 · TO(B-LR) − B-LR | 10/10 | −3.00 [−3.95, −1.98] | −17.04 [−19.92, −13.88] |
| COMPAS | C5 · CEO(RW-LR) − RW-LR | 10/10 | −1.48 [−2.36, −0.68] | +2.97 [+0.46, +5.53] |
| COMPAS | C5 · TO(RW-LR) − RW-LR | 10/10 | −2.15 [−3.17, −1.02] | −0.38 [−2.56, +2.24] |
| COMPAS | C5 · CEO(B-RF) − B-RF | 10/10 | −0.73 [−1.09, −0.39] | −1.06 [−4.50, +2.57] |
| COMPAS | C5 · TO(B-RF) − B-RF | 10/10 | −2.41 [−3.33, −1.57] | −6.98 [−9.22, −4.59] |
| COMPAS | C5 · CEO(RW-RF) − RW-RF | 10/10 | −1.10 [−1.81, −0.43] | −1.84 [−5.00, +1.17] |
| COMPAS | C5 · TO(RW-RF) − RW-RF | 10/10 | −2.48 [−3.75, −1.49] | −2.90 [−5.77, −0.07] |
| COMPAS | C5 · CEO(NN) − NN | 10/10 | −1.04 [−1.93, −0.34] | −1.66 [−4.85, +1.67] |
| COMPAS | C5 · TO(NN) − NN | 10/10 | −1.94 [−2.76, −1.22] | −17.42 [−19.37, −15.27] |
| COMPAS | C5 · CEO(ADB) − ADB | 10/10 | −1.60 [−2.53, −0.80] | −5.51 [−8.53, −2.18] |
| COMPAS | C5 · TO(ADB) − ADB | 10/10 | −1.86 [−2.70, −1.20] | −19.70 [−22.08, −17.30] |
| Taiwan Credit | C5 · CEO(B-LR) − B-LR | 10/10 | −3.79 [−4.06, −3.52] | +14.84 [+13.82, +15.86] |
| Taiwan Credit | C5 · TO(B-LR) − B-LR | 10/10 | +3.81 [+2.98, +4.52] | −2.17 [−3.90, −0.37] |
| Taiwan Credit | C5 · CEO(RW-LR) − RW-LR | 10/10 | −2.75 [−3.06, −2.44] | +6.45 [+4.37, +8.65] |
| Taiwan Credit | C5 · TO(RW-LR) − RW-LR | 10/10 | +4.13 [+3.30, +4.84] | −0.08 [−0.99, +0.90] |
| Taiwan Credit | C5 · CEO(B-RF) − B-RF | 10/10 | −3.78 [−4.14, −3.45] | +15.48 [+13.91, +17.02] |
| Taiwan Credit | C5 · TO(B-RF) − B-RF | 10/10 | −1.27 [−2.78, +0.18] | −0.99 [−2.39, +0.20] |
| Taiwan Credit | C5 · CEO(RW-RF) − RW-RF | 10/10 | −3.67 [−3.90, −3.44] | +15.00 [+13.85, +16.06] |
| Taiwan Credit | C5 · TO(RW-RF) − RW-RF | 10/10 | −1.15 [−2.62, −0.06] | −0.75 [−1.42, −0.10] |
| Taiwan Credit | C5 · CEO(NN) − NN | 10/10 | −3.71 [−4.09, −3.36] | +15.07 [+13.69, +16.55] |
| Taiwan Credit | C5 · TO(NN) − NN | 10/10 | −0.49 [−1.28, +0.31] | −1.21 [−2.50, +0.06] |
| Taiwan Credit | C5 · CEO(ADB) − ADB | 10/10 | −2.73 [−3.99, −1.55] | +9.97 [+4.30, +15.86] |
| Taiwan Credit | C5 · TO(ADB) − ADB | 10/10 | −0.30 [−1.10, +0.46] | −5.32 [−8.53, −2.47] |
| Adult Census | C5 · CEO(B-LR) − B-LR | 10/10 | −1.36 [−1.47, −1.24] | +33.55 [+31.02, +36.02] |
| Adult Census | C5 · TO(B-LR) − B-LR | 10/10 | −0.15 [−0.55, +0.18] | −3.76 [−7.10, −0.65] |
| Adult Census | C5 · CEO(RW-LR) − RW-LR | 10/10 | −1.39 [−1.49, −1.28] | +23.59 [+18.79, +28.10] |
| Adult Census | C5 · TO(RW-LR) − RW-LR | 10/10 | +0.30 [−0.29, +0.84] | −2.65 [−5.16, +0.57] |
| Adult Census | C5 · CEO(B-RF) − B-RF | 10/10 | −1.34 [−1.43, −1.27] | +31.50 [+29.21, +33.34] |
| Adult Census | C5 · TO(B-RF) − B-RF | 10/10 | −2.36 [−2.74, −2.04] | −1.94 [−3.66, −0.49] |
| Adult Census | C5 · CEO(RW-RF) − RW-RF | 10/10 | −1.37 [−1.47, −1.30] | +31.71 [+28.84, +33.87] |
| Adult Census | C5 · TO(RW-RF) − RW-RF | 10/10 | −2.16 [−2.79, −1.66] | −2.32 [−4.36, −0.43] |
| Adult Census | C5 · CEO(NN) − NN | 10/10 | −1.34 [−1.44, −1.25] | +32.76 [+30.88, +34.78] |
| Adult Census | C5 · TO(NN) − NN | 10/10 | −1.47 [−2.13, −0.86] | −2.49 [−5.23, +0.61] |
| Adult Census | C5 · CEO(ADB) − ADB | 10/10 | −1.44 [−1.55, −1.35] | +31.57 [+28.16, +35.14] |
| Adult Census | C5 · TO(ADB) − ADB | 10/10 | −1.17 [−2.18, −0.09] | +0.02 [−2.33, +2.59] |

</details>

<details><summary>C6 · Postprocessors on a shared parent</summary>

| Dataset | Comparison | Pairs | BA | EO gap |
| --- | --- | ---: | ---: | ---: |
| German Credit | C6 · CEO(B-LR) − TO(B-LR) | 7/10 | −3.42 [−6.65, +0.90] † | +17.90 [+11.53, +27.60] † |
| German Credit | C6 · CEO(RW-LR) − TO(RW-LR) | 7/10 | −4.05 [−8.03, +0.26] † | −3.17 [−11.11, +8.19] † |
| German Credit | C6 · CEO(B-RF) − TO(B-RF) | 3/10 | −10.87 [−14.52, −7.98] † | +9.09 [+2.84, +14.20] † |
| German Credit | C6 · CEO(RW-RF) − TO(RW-RF) | 5/10 | −7.74 [−10.33, −5.62] † | +22.16 [+9.66, +35.36] † |
| German Credit | C6 · CEO(NN) − TO(NN) | 8/10 | −6.79 [−9.84, −3.76] † | +14.69 [+3.46, +26.44] † |
| German Credit | C6 · CEO(ADB) − TO(ADB) | 3/10 | −9.44 [−15.48, −1.55] † | +39.95 [+31.25, +51.14] † |
| COMPAS | C6 · CEO(B-LR) − TO(B-LR) | 10/10 | +2.12 [+1.15, +3.14] | +18.99 [+14.24, +23.26] |
| COMPAS | C6 · CEO(RW-LR) − TO(RW-LR) | 10/10 | +0.67 [−0.23, +1.63] | +3.36 [+1.19, +5.56] |
| COMPAS | C6 · CEO(B-RF) − TO(B-RF) | 10/10 | +1.68 [+0.91, +2.63] | +5.92 [+2.47, +9.38] |
| COMPAS | C6 · CEO(RW-RF) − TO(RW-RF) | 10/10 | +1.38 [+0.41, +2.84] | +1.06 [−2.17, +4.74] |
| COMPAS | C6 · CEO(NN) − TO(NN) | 10/10 | +0.90 [−0.11, +1.77] | +15.77 [+11.99, +19.56] |
| COMPAS | C6 · CEO(ADB) − TO(ADB) | 10/10 | +0.25 [−0.63, +1.01] | +14.20 [+10.78, +17.68] |
| Taiwan Credit | C6 · CEO(B-LR) − TO(B-LR) | 10/10 | −7.60 [−8.39, −6.80] | +17.01 [+14.88, +19.15] |
| Taiwan Credit | C6 · CEO(RW-LR) − TO(RW-LR) | 10/10 | −6.89 [−7.68, −6.07] | +6.53 [+4.21, +8.95] |
| Taiwan Credit | C6 · CEO(B-RF) − TO(B-RF) | 10/10 | −2.51 [−3.88, −1.02] | +16.47 [+14.78, +18.04] |
| Taiwan Credit | C6 · CEO(RW-RF) − TO(RW-RF) | 10/10 | −2.52 [−3.62, −1.01] | +15.76 [+14.46, +16.77] |
| Taiwan Credit | C6 · CEO(NN) − TO(NN) | 10/10 | −3.21 [−3.99, −2.45] | +16.28 [+14.57, +18.03] |
| Taiwan Credit | C6 · CEO(ADB) − TO(ADB) | 10/10 | −2.43 [−3.88, −0.98] | +15.29 [+9.22, +21.78] |
| Adult Census | C6 · CEO(B-LR) − TO(B-LR) | 10/10 | −1.21 [−1.60, −0.77] | +37.32 [+34.07, +40.23] |
| Adult Census | C6 · CEO(RW-LR) − TO(RW-LR) | 10/10 | −1.69 [−2.27, −1.06] | +26.24 [+22.59, +29.56] |
| Adult Census | C6 · CEO(B-RF) − TO(B-RF) | 10/10 | +1.02 [+0.71, +1.40] | +33.44 [+30.13, +36.38] |
| Adult Census | C6 · CEO(RW-RF) − TO(RW-RF) | 10/10 | +0.79 [+0.28, +1.43] | +34.03 [+31.11, +36.66] |
| Adult Census | C6 · CEO(NN) − TO(NN) | 10/10 | +0.13 [−0.47, +0.78] | +35.25 [+32.54, +38.13] |
| Adult Census | C6 · CEO(ADB) − TO(ADB) | 10/10 | −0.28 [−1.31, +0.69] | +31.55 [+28.75, +34.93] |

</details>

<details><summary>C7 · Guard thresholds</summary>

| Dataset | Comparison | Pairs | BA | EO gap |
| --- | --- | ---: | ---: | ---: |
| German Credit | C7 · Guard[0] − CEO(ADB) | 3/10 | 0.00 [0.00, 0.00] † | 0.00 [0.00, 0.00] † |
| German Credit | C7 · Guard[0] − RW-RF | 10/10 | −3.06 [−6.12, 0.00] | +13.00 [0.00, +26.91] |
| German Credit | C7 · Guard[25] − CEO(ADB) | 3/10 | 0.00 [0.00, 0.00] † | 0.00 [0.00, 0.00] † |
| German Credit | C7 · Guard[25] − RW-RF | 10/10 | −3.06 [−6.12, 0.00] | +13.00 [0.00, +26.91] |
| German Credit | C7 · Guard[50] − CEO(ADB) | 3/10 | +10.20 [+9.52, +10.83] † | −43.34 [−55.64, −27.84] † |
| German Credit | C7 · Guard[50] − RW-RF | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| German Credit | C7 · Guard[100] − CEO(ADB) | 3/10 | +10.20 [+9.52, +10.83] † | −43.34 [−55.64, −27.84] † |
| German Credit | C7 · Guard[100] − RW-RF | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| COMPAS | C7 · Guard[0] − CEO(ADB) | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| COMPAS | C7 · Guard[0] − RW-RF | 10/10 | +3.56 [+2.45, +4.75] | +11.95 [+7.27, +16.55] |
| COMPAS | C7 · Guard[25] − CEO(ADB) | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| COMPAS | C7 · Guard[25] − RW-RF | 10/10 | +3.56 [+2.45, +4.75] | +11.95 [+7.27, +16.55] |
| COMPAS | C7 · Guard[50] − CEO(ADB) | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| COMPAS | C7 · Guard[50] − RW-RF | 10/10 | +3.56 [+2.45, +4.75] | +11.95 [+7.27, +16.55] |
| COMPAS | C7 · Guard[100] − CEO(ADB) | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| COMPAS | C7 · Guard[100] − RW-RF | 10/10 | +3.56 [+2.45, +4.75] | +11.95 [+7.27, +16.55] |
| Taiwan Credit | C7 · Guard[0] − CEO(ADB) | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Taiwan Credit | C7 · Guard[0] − RW-RF | 10/10 | −3.02 [−4.10, −2.05] | +14.69 [+8.76, +21.38] |
| Taiwan Credit | C7 · Guard[25] − CEO(ADB) | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Taiwan Credit | C7 · Guard[25] − RW-RF | 10/10 | −3.02 [−4.10, −2.05] | +14.69 [+8.76, +21.38] |
| Taiwan Credit | C7 · Guard[50] − CEO(ADB) | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Taiwan Credit | C7 · Guard[50] − RW-RF | 10/10 | −3.02 [−4.10, −2.05] | +14.69 [+8.76, +21.38] |
| Taiwan Credit | C7 · Guard[100] − CEO(ADB) | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Taiwan Credit | C7 · Guard[100] − RW-RF | 10/10 | −3.02 [−4.10, −2.05] | +14.69 [+8.76, +21.38] |
| Adult Census | C7 · Guard[0] − CEO(ADB) | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Adult Census | C7 · Guard[0] − RW-RF | 10/10 | −1.82 [−2.20, −1.51] | +30.89 [+28.01, +34.00] |
| Adult Census | C7 · Guard[25] − CEO(ADB) | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Adult Census | C7 · Guard[25] − RW-RF | 10/10 | −1.82 [−2.20, −1.51] | +30.89 [+28.01, +34.00] |
| Adult Census | C7 · Guard[50] − CEO(ADB) | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Adult Census | C7 · Guard[50] − RW-RF | 10/10 | −1.82 [−2.20, −1.51] | +30.89 [+28.01, +34.00] |
| Adult Census | C7 · Guard[100] − CEO(ADB) | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Adult Census | C7 · Guard[100] − RW-RF | 10/10 | −1.82 [−2.20, −1.51] | +30.89 [+28.01, +34.00] |

</details>

<details><summary>S1 · Logistic versus forest fallback</summary>

| Dataset | Comparison | Pairs | BA | EO gap |
| --- | --- | ---: | ---: | ---: |
| German Credit | S1 · Guard-LR[0] − Guard[0] | 10/10 | +0.45 [−0.96, +1.92] | +6.51 [+0.87, +12.73] |
| German Credit | S1 · Guard-LR[25] − Guard[25] | 10/10 | +0.45 [−0.96, +1.92] | +6.51 [+0.87, +12.73] |
| German Credit | S1 · Guard-LR[50] − Guard[50] | 10/10 | +0.88 [−0.93, +2.67] | +6.33 [−0.40, +13.09] |
| German Credit | S1 · Guard-LR[100] − Guard[100] | 10/10 | +0.88 [−0.93, +2.67] | +6.33 [−0.40, +13.09] |
| COMPAS | S1 · Guard-LR[0] − Guard[0] | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| COMPAS | S1 · Guard-LR[25] − Guard[25] | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| COMPAS | S1 · Guard-LR[50] − Guard[50] | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| COMPAS | S1 · Guard-LR[100] − Guard[100] | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Taiwan Credit | S1 · Guard-LR[0] − Guard[0] | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Taiwan Credit | S1 · Guard-LR[25] − Guard[25] | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Taiwan Credit | S1 · Guard-LR[50] − Guard[50] | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Taiwan Credit | S1 · Guard-LR[100] − Guard[100] | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Adult Census | S1 · Guard-LR[0] − Guard[0] | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Adult Census | S1 · Guard-LR[25] − Guard[25] | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Adult Census | S1 · Guard-LR[50] − Guard[50] | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Adult Census | S1 · Guard-LR[100] − Guard[100] | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |

</details>

<details><summary>S2 · Legacy adaptive versus raw CEO</summary>

| Dataset | Comparison | Pairs | BA | EO gap |
| --- | --- | ---: | ---: | ---: |
| German Credit | S2 · Legacy adaptive CEO − CEO(ADB) | 3/10 | +10.20 [+9.52, +10.83] † | −43.34 [−55.64, −27.84] † |
| COMPAS | S2 · Legacy adaptive CEO − CEO(ADB) | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Taiwan Credit | S2 · Legacy adaptive CEO − CEO(ADB) | 10/10 | +0.02 [−1.96, +1.79] | −13.45 [−19.54, −7.50] |
| Adult Census | S2 · Legacy adaptive CEO − CEO(ADB) | 10/10 | +0.17 [−0.85, +1.13] | −30.77 [−33.73, −27.74] |

</details>

## Reproduction

Run from the project root in the reference environment on laptop A. The first command rechecks the campaign attempts before reusing a matching estimate. Add `--recompute` for fresh split draws. The second command rebuilds the split figures.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_b
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_b
```
