# German Credit · Experiment B

[Four-dataset overview](experiment-b.md) · [Split figure](../figures/german-b-splits.png) · [All 80 endpoints by split](german-b-endpoints.tsv) · [Estimates and campaign receipts](german-b-1f7abbc7b2cfe2f4.json)

The same training seed (1000) and prediction seed (3000) apply to ten partitions of each dataset. Each difference compares systems on the same split. Means give each available pair equal weight. Brackets give pointwise 95% percentile intervals from 10,000 paired split draws (PCG64, seed 4000). They describe variation under this partition procedure on the available dataset. Test sets overlap. The shared s0/m0 run also appears in Experiment A.

Estimates are percentage points, left minus right. Higher balanced accuracy (BA) and a smaller equalized-odds gap (EO gap) favor the left system. **Joint** counts splits on which the gap narrowed and BA fell by at most 2 points or rose. **Recall loss** counts splits on which either group's recall fell by more than 2 points. The events can overlap. Frequencies are descriptive.

B and RW denote baseline and reweighted training. LR is logistic regression and RF is random forest. ADB is adversarial debiasing and NN its neural-network control. RRS and URS use reweighted and uniform training draws at sampler seed 5000. EG is the Exponentiated Gradient reduction. CEO is calibrated equalized odds and TO is threshold optimization. Parentheses identify the fitted parent.

A dagger (†) marks an estimate conditional on the available pairs or completed runs. A dash denotes an unavailable value. Failure of a raw model remains visible even when a policy uses its fallback.

## Main comparisons

| Comparison | Pairs | BA | EO gap | Joint | Recall loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| C1 · RW-LR − B-LR | 10/10 | −0.62 [−1.85, +0.65] | −3.54 [−9.86, +3.28] | 5/10 | 1/10 |
| C1 · RW-RF − B-RF | 10/10 | +1.60 [+0.07, +3.05] | −3.02 [−6.00, −0.44] | 7/10 | 4/10 |
| C1 · RW-XGBoost − B-XGBoost | 10/10 | +0.39 [−0.87, +1.57] | −5.54 [−10.48, −0.38] | 5/10 | 2/10 |
| C1 · RW-LightGBM − B-LightGBM | 10/10 | −0.39 [−1.83, +1.04] | −3.98 [−8.01, −0.49] | 5/10 | 3/10 |
| C1 · RW-TabNet − B-TabNet | 10/10 | −0.45 [−3.73, +2.61] | −2.08 [−8.88, +4.72] | 3/10 | 7/10 |
| C2 · ADB − NN | 10/10 | −11.06 [−12.82, −9.42] | +37.00 [+32.17, +42.13] | 0/10 | 8/10 |
| C3 · RRS-ADB − URS-ADB | 10/10 | −1.86 [−2.96, −0.76] | −12.78 [−20.28, −5.97] | 5/10 | 2/10 |
| C3 · RRS-ADB − ADB | 10/10 | −1.95 [−2.50, −1.35] | −12.67 [−20.06, −5.11] | 4/10 | 0/10 |
| C3 · URS-ADB − ADB | 10/10 | −0.10 [−1.18, +1.05] | +0.11 [−5.57, +5.40] | 2/10 | 3/10 |
| C4 · EG-LR − B-LR | 10/10 | −0.73 [−2.35, +1.18] | −4.34 [−9.27, +0.53] | 5/10 | 2/10 |
| C4 · EG-LR − RW-LR | 10/10 | −0.11 [−1.18, +0.94] | −0.80 [−6.07, +5.21] | 6/10 | 6/10 |
| C4 · EG-RF − B-RF | 10/10 | +0.69 [+0.21, +1.17] | +1.15 [−1.68, +4.57] | 4/10 | 5/10 |
| C4 · EG-RF − RW-RF | 10/10 | −0.90 [−2.24, +0.49] | +4.17 [+0.28, +8.89] | 2/10 | 3/10 |
| C5 · CEO(B-LR) − B-LR | 7/10 | −6.63 [−8.84, −4.71] † | +19.29 [+11.22, +28.31] † | 0/7 † | 0/7 † |
| C5 · TO(B-LR) − B-LR | 10/10 | −5.57 [−9.39, −2.08] | −0.82 [−6.55, +5.92] | 1/10 | 3/10 |
| C5 · CEO(RW-LR) − RW-LR | 7/10 | −7.11 [−9.42, −5.10] † | −0.74 [−9.07, +9.79] † | 0/7 † | 0/7 † |
| C5 · TO(RW-LR) − RW-LR | 10/10 | −5.71 [−9.24, −2.44] | +2.47 [−1.65, +6.54] | 1/10 | 4/10 |
| C5 · CEO(B-RF) − B-RF | 3/10 | −9.17 [−10.36, −7.86] † | +16.65 [+6.82, +23.29] † | 0/3 † | 0/3 † |
| C5 · TO(B-RF) − B-RF | 10/10 | +0.29 [−1.11, +1.77] | +1.73 [−6.22, +8.58] | 1/10 | 4/10 |
| C5 · CEO(RW-RF) − RW-RF | 5/10 | −9.45 [−12.31, −7.60] † | +24.06 [+14.51, +31.80] † | 0/5 † | 0/5 † |
| C5 · TO(RW-RF) − RW-RF | 10/10 | −1.73 [−2.81, −0.51] | +3.05 [−3.26, +9.71] | 2/10 | 5/10 |
| C5 · CEO(NN) − NN | 8/10 | −8.24 [−11.53, −5.55] † | +14.21 [+6.65, +22.48] † | 0/8 † | 0/8 † |
| C5 · TO(NN) − NN | 10/10 | −3.55 [−7.63, −0.33] | −0.25 [−4.64, +3.62] | 2/10 | 4/10 |
| C5 · CEO(ADB) − ADB | 3/10 | −1.94 [−2.50, −0.83] † | +5.30 [+2.27, +6.82] † | 0/3 † | 0/3 † |
| C5 · TO(ADB) − ADB | 10/10 | +6.46 [+3.69, +9.20] | −38.17 [−45.32, −31.06] | 10/10 | 9/10 |
| C6 · CEO(B-LR) − TO(B-LR) | 7/10 | −3.42 [−6.65, +0.90] † | +17.90 [+11.53, +27.60] † | 0/7 † | 4/7 † |
| C6 · CEO(RW-LR) − TO(RW-LR) | 7/10 | −4.05 [−8.03, +0.26] † | −3.17 [−11.11, +8.19] † | 3/7 † | 4/7 † |
| C6 · CEO(B-RF) − TO(B-RF) | 3/10 | −10.87 [−14.52, −7.98] † | +9.09 [+2.84, +14.20] † | 0/3 † | 2/3 † |
| C6 · CEO(RW-RF) − TO(RW-RF) | 5/10 | −7.74 [−10.33, −5.62] † | +22.16 [+9.66, +35.36] † | 0/5 † | 3/5 † |
| C6 · CEO(NN) − TO(NN) | 8/10 | −6.79 [−9.84, −3.76] † | +14.69 [+3.46, +26.44] † | 1/8 † | 7/8 † |
| C6 · CEO(ADB) − TO(ADB) | 3/10 | −9.44 [−15.48, −1.55] † | +39.95 [+31.25, +51.14] † | 0/3 † | 2/3 † |
| C7 · Guard[0] − CEO(ADB) | 3/10 | 0.00 [0.00, 0.00] † | 0.00 [0.00, 0.00] † | 0/3 † | 0/3 † |
| C7 · Guard[0] − RW-RF | 10/10 | −3.06 [−6.12, 0.00] | +13.00 [0.00, +26.91] | 0/10 | 3/10 |
| C7 · Guard[25] − CEO(ADB) | 3/10 | 0.00 [0.00, 0.00] † | 0.00 [0.00, 0.00] † | 0/3 † | 0/3 † |
| C7 · Guard[25] − RW-RF | 10/10 | −3.06 [−6.12, 0.00] | +13.00 [0.00, +26.91] | 0/10 | 3/10 |
| C7 · Guard[50] − CEO(ADB) | 3/10 | +10.20 [+9.52, +10.83] † | −43.34 [−55.64, −27.84] † | 3/3 † | 3/3 † |
| C7 · Guard[50] − RW-RF | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0/10 | 0/10 |
| C7 · Guard[100] − CEO(ADB) | 3/10 | +10.20 [+9.52, +10.83] † | −43.34 [−55.64, −27.84] † | 3/3 † | 3/3 † |
| C7 · Guard[100] − RW-RF | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0/10 | 0/10 |

## Sensitivity comparisons

| Comparison | Pairs | BA | EO gap |
| --- | ---: | ---: | ---: |
| S1 · Guard-LR[0] − Guard[0] | 10/10 | +0.45 [−0.96, +1.92] | +6.51 [+0.87, +12.73] |
| S1 · Guard-LR[25] − Guard[25] | 10/10 | +0.45 [−0.96, +1.92] | +6.51 [+0.87, +12.73] |
| S1 · Guard-LR[50] − Guard[50] | 10/10 | +0.88 [−0.93, +2.67] | +6.33 [−0.40, +13.09] |
| S1 · Guard-LR[100] − Guard[100] | 10/10 | +0.88 [−0.93, +2.67] | +6.33 [−0.40, +13.09] |
| S2 · Legacy adaptive CEO − CEO(ADB) | 3/10 | +10.20 [+9.52, +10.83] † | −43.34 [−55.64, −27.84] † |

## Validation decisions

Guard[t] uses CEO(ADB) with the RW-RF fallback. Guard-LR[t] changes only the fallback to RW-LR. The threshold t specifies minimum validation rows per group. Zero disables that support test. The legacy adaptive policy clips scores, evaluates three CEO costs and can fall back to RW-RF. A deterioration means lower test BA or a wider test EO gap than the fallback on an accepted split. Fallback failures use selected fallbacks as their denominator. Thresholds reuse splits.

| Policy | Accepted | Fallback | Worse on acceptance | Failed fallback | Support ruled out acceptance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Guard[0] | 3/10 | 7/10 | 3/3 | 0/7 | 0/10 |
| Guard[25] | 3/10 | 7/10 | 3/3 | 0/7 | 0/10 |
| Guard[50] | 0/10 | 10/10 | — | 0/10 | 10/10 |
| Guard[100] | 0/10 | 10/10 | — | 0/10 | 10/10 |
| Guard-LR[0] | 3/10 | 7/10 | 3/3 | 0/7 | 0/10 |
| Guard-LR[25] | 3/10 | 7/10 | 3/3 | 0/7 | 0/10 |
| Guard-LR[50] | 0/10 | 10/10 | — | 0/10 | 10/10 |
| Guard-LR[100] | 0/10 | 10/10 | — | 0/10 | 10/10 |
| Legacy adaptive CEO | 0/10 | 10/10 | — | 0/10 | 10/10 |

The smaller validation group always has 38 rows. Both guard variants at 50 and 100 and the adaptive policy therefore always use their fallbacks. These comparisons measure fallback behavior.

Legacy candidate fits can return invalid mixing rates under the historical comparison rule. The three rows count candidates separately. The S2 contrast measures the entire adaptive policy.

| Cost | Completed | Invalid rates | Selected | Selected with invalid rates |
| --- | ---: | ---: | ---: | ---: |
| FNR | 10 | 10 | 0 | 0 |
| FPR | 10 | 10 | 0 | 0 |
| Weighted | 10 | 7 | 0 | 0 |

## Individual systems and failed attempts

Means and intervals here are percentages over each system's own completed splits. They use a single-system bootstrap. The paired comparison above can have fewer splits. Blocked predictions are separate from the failed fits that caused them. Each fitted system has ten planned fits. Policies copy a selected output. Constant and near-constant counts use completed outputs.

| System | Runs | Failed fits | Blocked predictions | BA | EO gap | Constant | Near constant |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ADB | 10/10 | 0/10 | 0 | 57.64 [56.94, 58.33] | 57.61 [52.50, 63.24] | 0/10 | 0/10 |
| B-LR | 10/10 | 0/10 | 0 | 68.51 [66.32, 70.46] | 22.48 [16.39, 28.94] | 0/10 | 0/10 |
| B-LightGBM | 10/10 | 0/10 | 0 | 67.77 [66.02, 69.46] | 20.12 [15.87, 24.26] | 0/10 | 0/10 |
| B-RF | 10/10 | 0/10 | 0 | 65.42 [64.05, 66.89] | 15.63 [10.98, 20.49] | 0/10 | 0/10 |
| B-TabNet | 10/10 | 0/10 | 0 | 56.44 [53.94, 59.26] | 18.67 [15.32, 21.90] | 0/10 | 0/10 |
| B-XGBoost | 10/10 | 0/10 | 0 | 68.55 [66.33, 71.06] | 17.90 [12.86, 23.47] | 0/10 | 0/10 |
| CEO(ADB) | 3/10 | 7/10 | 7 | 55.00 [54.52, 55.83] † | 56.25 [50.00, 62.50] † | 0/3 † | 0/3 † |
| CEO(B-LR) | 7/10 | 3/10 | 3 | 60.58 [58.67, 62.70] † | 40.42 [30.84, 50.81] † | 0/7 † | 0/7 † |
| CEO(B-RF) | 3/10 | 7/10 | 7 | 55.87 [53.57, 58.81] † | 26.52 [20.45, 32.95] † | 0/3 † | 0/3 † |
| CEO(NN) | 8/10 | 2/10 | 2 | 59.54 [57.37, 61.74] † | 36.45 [25.13, 48.30] † | 0/8 † | 0/8 † |
| CEO(RW-LR) | 7/10 | 3/10 | 3 | 59.39 [57.14, 61.80] † | 17.30 [8.21, 27.04] † | 0/7 † | 0/7 † |
| CEO(RW-RF) | 5/10 | 5/10 | 5 | 56.71 [55.76, 57.67] † | 36.48 [24.43, 48.07] † | 0/5 † | 0/5 † |
| EG-LR | 10/10 | 0/10 | 0 | 67.79 [65.86, 69.38] | 18.14 [12.55, 23.48] | 0/10 | 0/10 |
| EG-RF | 10/10 | 0/10 | 0 | 66.11 [64.71, 67.60] | 16.79 [11.94, 22.12] | 0/10 | 0/10 |
| Guard-LR[0] | 10/10 | — | 0 | 64.40 [60.29, 68.29] | 32.12 [21.56, 42.97] | 0/10 | 0/10 |
| Guard-LR[100] | 10/10 | — | 0 | 67.89 [65.98, 69.80] | 18.94 [13.94, 24.10] | 0/10 | 0/10 |
| Guard-LR[25] | 10/10 | — | 0 | 64.40 [60.29, 68.29] | 32.12 [21.56, 42.97] | 0/10 | 0/10 |
| Guard-LR[50] | 10/10 | — | 0 | 67.89 [65.98, 69.80] | 18.94 [13.94, 24.10] | 0/10 | 0/10 |
| Guard[0] | 10/10 | — | 0 | 63.95 [59.86, 67.76] | 25.61 [13.83, 38.84] | 0/10 | 0/10 |
| Guard[100] | 10/10 | — | 0 | 67.01 [65.11, 68.92] | 12.61 [9.72, 15.70] | 0/10 | 0/10 |
| Guard[25] | 10/10 | — | 0 | 63.95 [59.86, 67.76] | 25.61 [13.83, 38.84] | 0/10 | 0/10 |
| Guard[50] | 10/10 | — | 0 | 67.01 [65.11, 68.92] | 12.61 [9.72, 15.70] | 0/10 | 0/10 |
| Legacy adaptive CEO | 10/10 | — | 0 | 67.01 [65.11, 68.92] | 12.61 [9.72, 15.70] | 0/10 | 0/10 |
| NN | 10/10 | 0/10 | 0 | 68.70 [66.65, 70.81] | 20.61 [15.46, 26.43] | 0/10 | 0/10 |
| RRS-ADB | 10/10 | 0/10 | 0 | 55.69 [54.94, 56.52] | 44.94 [39.66, 50.00] | 0/10 | 0/10 |
| RW-LR | 10/10 | 0/10 | 0 | 67.89 [65.98, 69.80] | 18.94 [13.94, 24.10] | 0/10 | 0/10 |
| RW-LightGBM | 10/10 | 0/10 | 0 | 67.38 [64.51, 70.19] | 16.14 [11.40, 21.28] | 0/10 | 0/10 |
| RW-RF | 10/10 | 0/10 | 0 | 67.01 [65.11, 68.92] | 12.61 [9.72, 15.70] | 0/10 | 0/10 |
| RW-TabNet | 10/10 | 0/10 | 0 | 55.99 [54.13, 57.81] | 16.59 [10.11, 23.36] | 0/10 | 0/10 |
| RW-XGBoost | 10/10 | 0/10 | 0 | 68.94 [67.05, 70.80] | 12.36 [7.70, 18.28] | 0/10 | 0/10 |
| TO(ADB) | 10/10 | 0/10 | 0 | 64.11 [61.32, 66.82] | 19.45 [12.39, 28.03] | 0/10 | 0/10 |
| TO(B-LR) | 10/10 | 0/10 | 0 | 62.94 [59.76, 66.19] | 21.66 [16.04, 28.05] | 0/10 | 0/10 |
| TO(B-RF) | 10/10 | 0/10 | 0 | 65.70 [63.54, 68.13] | 17.37 [13.02, 21.72] | 0/10 | 0/10 |
| TO(NN) | 10/10 | 0/10 | 0 | 65.15 [62.50, 67.54] | 20.36 [17.14, 23.70] | 0/10 | 0/10 |
| TO(RW-LR) | 10/10 | 0/10 | 0 | 62.18 [59.88, 64.56] | 21.41 [16.06, 26.98] | 0/10 | 0/10 |
| TO(RW-RF) | 10/10 | 0/10 | 0 | 65.29 [63.01, 67.65] | 15.66 [9.55, 22.97] | 0/10 | 0/10 |
| URS-ADB | 10/10 | 0/10 | 0 | 57.55 [56.68, 58.46] | 57.73 [52.39, 63.92] | 0/10 | 0/10 |

**Splits without a prediction**

- CEO(ADB) on s2, s3, s4, s5, s6, s7, s8
- CEO(B-LR) on s2, s5, s8
- CEO(B-RF) on s0, s2, s4, s5, s6, s7, s8
- CEO(NN) on s5, s8
- CEO(RW-LR) on s2, s5, s8
- CEO(RW-RF) on s2, s5, s6, s7, s8

## All split differences

Columns s0–s9 correspond to split seeds 2000–2009. Values are percentage points.

<details><summary>Balanced accuracy · 44 comparisons</summary>

| Comparison | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | s9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 · RW-LR − B-LR | −0.83 | +1.55 | +1.55 | +2.86 | −3.45 | −0.12 | −2.62 | −2.50 | −2.62 | 0.00 |
| C1 · RW-RF − B-RF | +2.38 | −2.02 | +2.02 | +1.67 | +5.12 | +4.64 | −2.74 | +1.67 | +2.98 | +0.24 |
| C1 · RW-XGBoost − B-XGBoost | +2.50 | −2.50 | +2.26 | −2.50 | +2.14 | −0.12 | +2.14 | −2.50 | +1.19 | +1.31 |
| C1 · RW-LightGBM − B-LightGBM | −0.48 | +3.33 | −1.55 | +0.95 | −1.55 | +1.67 | −2.14 | −2.26 | +2.62 | −4.52 |
| C1 · RW-TabNet − B-TabNet | +1.79 | −1.31 | −1.07 | −4.52 | −3.81 | +5.00 | −10.95 | +5.24 | −1.90 | +7.02 |
| C2 · ADB − NN | −7.02 | −8.69 | −14.64 | −10.83 | −9.17 | −15.95 | −13.45 | −9.29 | −12.38 | −9.17 |
| C3 · RRS-ADB − URS-ADB | −1.31 | −2.14 | −4.64 | −4.52 | −0.36 | +1.43 | −1.67 | −1.07 | −3.10 | −1.19 |
| C3 · RRS-ADB − ADB | −1.31 | −2.14 | −1.90 | −1.90 | −2.86 | −0.83 | −3.10 | −2.74 | −2.74 | 0.00 |
| C3 · URS-ADB − ADB | 0.00 | 0.00 | +2.74 | +2.62 | −2.50 | −2.26 | −1.43 | −1.67 | +0.36 | +1.19 |
| C4 · EG-LR − B-LR | −2.26 | +3.33 | −0.36 | +5.60 | −3.93 | −3.33 | −2.86 | −0.95 | −2.50 | 0.00 |
| C4 · EG-LR − RW-LR | −1.43 | +1.79 | −1.90 | +2.74 | −0.48 | −3.21 | −0.24 | +1.55 | +0.12 | 0.00 |
| C4 · EG-RF − B-RF | +0.95 | 0.00 | +1.67 | −0.24 | +0.95 | +1.67 | +0.12 | +0.48 | −0.36 | +1.67 |
| C4 · EG-RF − RW-RF | −1.43 | +2.02 | −0.36 | −1.90 | −4.17 | −2.98 | +2.86 | −1.19 | −3.33 | +1.43 |
| C5 · CEO(B-LR) − B-LR | −4.29 | −3.81 | — | −5.00 | −12.02 | — | −4.88 | −9.40 | — | −7.02 |
| C5 · TO(B-LR) − B-LR | −2.86 | +3.69 | −5.71 | −4.76 | −4.29 | −17.14 | −12.38 | −2.26 | −10.36 | +0.36 |
| C5 · CEO(RW-LR) − RW-LR | −2.98 | −5.48 | — | −7.14 | −12.50 | — | −5.71 | −10.12 | — | −5.83 |
| C5 · TO(RW-LR) − RW-LR | −2.86 | −9.64 | −9.76 | +1.19 | −1.19 | −17.02 | −8.10 | −1.55 | −8.93 | +0.71 |
| C5 · CEO(B-RF) − B-RF | — | −9.29 | — | −7.86 | — | — | — | — | — | −10.36 |
| C5 · TO(B-RF) − B-RF | +3.21 | +5.24 | +1.31 | +0.12 | −0.12 | −2.98 | −2.50 | −1.07 | −0.12 | −0.24 |
| C5 · CEO(RW-RF) − RW-RF | −7.38 | −8.21 | — | −9.17 | −15.00 | — | — | — | — | −7.50 |
| C5 · TO(RW-RF) − RW-RF | −2.26 | −0.24 | +2.02 | −4.05 | −2.14 | −3.69 | −2.86 | −0.83 | −3.33 | +0.12 |
| C5 · CEO(NN) − NN | −3.10 | −3.81 | −17.62 | −10.00 | −10.60 | — | −6.43 | −8.21 | — | −6.19 |
| C5 · TO(NN) − NN | −1.90 | +1.79 | −4.76 | +3.21 | −5.12 | −18.45 | −5.83 | −1.90 | −5.36 | +2.86 |
| C5 · CEO(ADB) − ADB | −0.83 | −2.50 | — | — | — | — | — | — | — | −2.50 |
| C5 · TO(ADB) − ADB | +0.71 | +12.98 | +10.95 | +11.43 | +1.67 | −0.71 | +7.02 | +6.19 | +5.60 | +8.81 |
| C6 · CEO(B-LR) − TO(B-LR) | −1.43 | −7.50 | — | −0.24 | −7.74 | — | +7.50 | −7.14 | — | −7.38 |
| C6 · CEO(RW-LR) − TO(RW-LR) | −0.12 | +4.17 | — | −8.33 | −11.31 | — | +2.38 | −8.57 | — | −6.55 |
| C6 · CEO(B-RF) − TO(B-RF) | — | −14.52 | — | −7.98 | — | — | — | — | — | −10.12 |
| C6 · CEO(RW-RF) − TO(RW-RF) | −5.12 | −7.98 | — | −5.12 | −12.86 | — | — | — | — | −7.62 |
| C6 · CEO(NN) − TO(NN) | −1.19 | −5.60 | −12.86 | −13.21 | −5.48 | — | −0.60 | −6.31 | — | −9.05 |
| C6 · CEO(ADB) − TO(ADB) | −1.55 | −15.48 | — | — | — | — | — | — | — | −11.31 |
| C7 · Guard[0] − CEO(ADB) | 0.00 | 0.00 | — | — | — | — | — | — | — | 0.00 |
| C7 · Guard[0] − RW-RF | −10.83 | −10.24 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | −9.52 |
| C7 · Guard[25] − CEO(ADB) | 0.00 | 0.00 | — | — | — | — | — | — | — | 0.00 |
| C7 · Guard[25] − RW-RF | −10.83 | −10.24 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | −9.52 |
| C7 · Guard[50] − CEO(ADB) | +10.83 | +10.24 | — | — | — | — | — | — | — | +9.52 |
| C7 · Guard[50] − RW-RF | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C7 · Guard[100] − CEO(ADB) | +10.83 | +10.24 | — | — | — | — | — | — | — | +9.52 |
| C7 · Guard[100] − RW-RF | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S1 · Guard-LR[0] − Guard[0] | 0.00 | 0.00 | +0.48 | +0.24 | −3.21 | +4.05 | +3.69 | +2.50 | −3.21 | 0.00 |
| S1 · Guard-LR[25] − Guard[25] | 0.00 | 0.00 | +0.48 | +0.24 | −3.21 | +4.05 | +3.69 | +2.50 | −3.21 | 0.00 |
| S1 · Guard-LR[50] − Guard[50] | −3.33 | +4.17 | +0.48 | +0.24 | −3.21 | +4.05 | +3.69 | +2.50 | −3.21 | +3.45 |
| S1 · Guard-LR[100] − Guard[100] | −3.33 | +4.17 | +0.48 | +0.24 | −3.21 | +4.05 | +3.69 | +2.50 | −3.21 | +3.45 |
| S2 · Legacy adaptive CEO − CEO(ADB) | +10.83 | +10.24 | — | — | — | — | — | — | — | +9.52 |

</details>

<details><summary>Equalized-odds gap · 44 comparisons</summary>

| Comparison | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | s9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 · RW-LR − B-LR | +4.55 | −6.82 | −14.48 | −9.94 | +6.73 | −14.48 | +7.63 | −17.56 | +15.29 | −6.30 |
| C1 · RW-RF − B-RF | −4.55 | +4.01 | +0.85 | −3.44 | −5.04 | −13.64 | +0.90 | −4.55 | −0.85 | −3.93 |
| C1 · RW-XGBoost − B-XGBoost | +7.03 | −13.57 | −17.64 | 0.00 | +4.55 | −9.09 | −10.31 | +4.21 | −10.80 | −9.74 |
| C1 · RW-LightGBM − B-LightGBM | −6.25 | +1.14 | −1.69 | +3.70 | −17.87 | −7.99 | −8.89 | +2.27 | −2.27 | −1.90 |
| C1 · RW-TabNet − B-TabNet | +5.11 | −14.77 | −0.51 | −1.14 | −21.49 | +17.58 | −11.81 | +1.70 | −4.55 | +9.09 |
| C2 · ADB − NN | +36.86 | +34.34 | +22.40 | +34.05 | +35.43 | +51.12 | +31.22 | +51.14 | +38.30 | +35.18 |
| C3 · RRS-ADB − URS-ADB | −12.50 | −1.70 | −28.98 | −32.95 | −8.52 | 0.00 | −3.98 | −27.27 | −5.68 | −6.25 |
| C3 · RRS-ADB − ADB | −3.98 | −1.70 | −25.00 | −25.00 | −20.45 | −16.48 | −5.68 | −31.25 | −5.68 | +8.52 |
| C3 · URS-ADB − ADB | +8.52 | 0.00 | +3.98 | +7.95 | −11.93 | −16.48 | −1.70 | −3.98 | 0.00 | +14.77 |
| C4 · EG-LR − B-LR | +4.55 | −16.43 | −6.24 | −12.79 | −4.06 | 0.00 | +1.38 | −3.98 | +9.04 | −14.82 |
| C4 · EG-LR − RW-LR | 0.00 | −9.61 | +8.24 | −2.85 | −10.80 | +14.48 | −6.25 | +13.58 | −6.25 | −8.52 |
| C4 · EG-RF − B-RF | −4.55 | 0.00 | 0.00 | +13.64 | −5.04 | +3.98 | +1.74 | −2.27 | +4.55 | −0.54 |
| C4 · EG-RF − RW-RF | 0.00 | −4.01 | −0.85 | +17.07 | 0.00 | +17.61 | +0.85 | +2.27 | +5.39 | +3.39 |
| C5 · CEO(B-LR) − B-LR | +20.45 | +11.36 | — | +5.93 | +36.28 | — | +13.88 | +36.36 | — | +10.75 |
| C5 · TO(B-LR) − B-LR | +8.52 | −1.70 | −11.94 | −13.10 | +23.21 | −0.30 | −3.17 | −7.95 | −5.70 | +3.93 |
| C5 · CEO(RW-LR) − RW-LR | −3.41 | −12.46 | — | +6.78 | −7.95 | — | −12.48 | +26.65 | — | −2.27 |
| C5 · TO(RW-LR) − RW-LR | +1.70 | 0.00 | +2.00 | +5.70 | +6.25 | +14.19 | −6.25 | −0.63 | −8.52 | +10.23 |
| C5 · CEO(B-RF) − B-RF | — | +23.29 | — | +19.86 | — | — | — | — | — | +6.82 |
| C5 · TO(B-RF) − B-RF | −17.23 | +13.06 | +4.55 | +5.65 | +4.55 | −23.05 | +18.75 | +6.82 | +0.25 | +3.98 |
| C5 · CEO(RW-RF) − RW-RF | +31.82 | +17.01 | — | +31.82 | +31.74 | — | — | — | — | +7.91 |
| C5 · TO(RW-RF) − RW-RF | −13.07 | +15.87 | +21.34 | −1.14 | +14.13 | −5.68 | +6.49 | −4.55 | +3.37 | −6.30 |
| C5 · CEO(NN) − NN | +2.54 | +0.85 | +22.97 | +23.26 | +18.38 | — | +2.54 | +34.09 | — | +9.04 |
| C5 · TO(NN) − NN | +6.75 | +8.77 | −7.70 | −15.02 | +3.04 | −3.43 | −0.03 | +0.57 | +4.78 | −0.23 |
| C5 · CEO(ADB) − ADB | +2.27 | +6.82 | — | — | — | — | — | — | — | +6.82 |
| C5 · TO(ADB) − ADB | −28.98 | −44.32 | −39.43 | −25.81 | −18.18 | −52.84 | −46.02 | −55.11 | −40.34 | −30.63 |
| C6 · CEO(B-LR) − TO(B-LR) | +11.93 | +13.07 | — | +19.03 | +13.07 | — | +17.05 | +44.32 | — | +6.82 |
| C6 · CEO(RW-LR) − TO(RW-LR) | −5.11 | −12.46 | — | +1.08 | −14.20 | — | −6.23 | +27.27 | — | −12.50 |
| C6 · CEO(B-RF) − TO(B-RF) | — | +10.23 | — | +14.20 | — | — | — | — | — | +2.84 |
| C6 · CEO(RW-RF) − TO(RW-RF) | +44.89 | +1.14 | — | +32.95 | +17.61 | — | — | — | — | +14.20 |
| C6 · CEO(NN) − TO(NN) | −4.21 | −7.93 | +30.67 | +38.28 | +15.34 | — | +2.57 | +33.52 | — | +9.27 |
| C6 · CEO(ADB) − TO(ADB) | +31.25 | +51.14 | — | — | — | — | — | — | — | +37.45 |
| C7 · Guard[0] − CEO(ADB) | 0.00 | 0.00 | — | — | — | — | — | — | — | 0.00 |
| C7 · Guard[0] − RW-RF | +27.84 | +55.64 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | +46.54 |
| C7 · Guard[25] − CEO(ADB) | 0.00 | 0.00 | — | — | — | — | — | — | — | 0.00 |
| C7 · Guard[25] − RW-RF | +27.84 | +55.64 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | +46.54 |
| C7 · Guard[50] − CEO(ADB) | −27.84 | −55.64 | — | — | — | — | — | — | — | −46.54 |
| C7 · Guard[50] − RW-RF | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C7 · Guard[100] − CEO(ADB) | −27.84 | −55.64 | — | — | — | — | — | — | — | −46.54 |
| C7 · Guard[100] − RW-RF | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S1 · Guard-LR[0] − Guard[0] | 0.00 | 0.00 | +4.01 | +21.08 | +14.13 | −5.09 | +12.17 | −3.92 | +22.69 | 0.00 |
| S1 · Guard-LR[25] − Guard[25] | 0.00 | 0.00 | +4.01 | +21.08 | +14.13 | −5.09 | +12.17 | −3.92 | +22.69 | 0.00 |
| S1 · Guard-LR[50] − Guard[50] | −12.50 | +7.92 | +4.01 | +21.08 | +14.13 | −5.09 | +12.17 | −3.92 | +22.69 | +2.79 |
| S1 · Guard-LR[100] − Guard[100] | −12.50 | +7.92 | +4.01 | +21.08 | +14.13 | −5.09 | +12.17 | −3.92 | +22.69 | +2.79 |
| S2 · Legacy adaptive CEO − CEO(ADB) | −27.84 | −55.64 | — | — | — | — | — | — | — | −46.54 |

</details>

## Reading the endpoint file

The [tab-separated file](german-b-endpoints.tsv) contains one row per system or comparison and endpoint. Rates and differences use the original scale. Counts stay in observations. The estimate uses all completed splits for that system or pair. Descriptives use metric-valid values. Empty cells denote missing values. Unavailable splits identify failed or blocked runs. Undefined reasons follow the left and right arm order.

A draw containing an undefined metric is invalid. Only valid-only bounds can be shown when some draws are invalid. Log-DI requires positive selection rates in every completed block. The evidence lists zero-rate cases, source attempts and the score semantics for each split. EG scores are probabilities of decisions, so outcome Brier scores are undefined.

## Reproduction

Run from the project root in the reference environment on laptop A. The first command rechecks the campaign attempts before reusing a matching estimate. Add `--recompute` for fresh split draws. The second command rebuilds the split figures.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_b
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_b
```
