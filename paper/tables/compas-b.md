# COMPAS · Experiment B

[Four-dataset overview](experiment-b.md) · [Split figure](../figures/compas-b-splits.png) · [All 80 endpoints by split](compas-b-endpoints.tsv) · [Estimates and campaign receipts](compas-b-61962fd45c5f6ab1.json)

The same training seed (1000) and prediction seed (3000) apply to ten partitions of each dataset. Each difference compares systems on the same split. Means give each available pair equal weight. Brackets give pointwise 95% percentile intervals from 10,000 paired split draws (PCG64, seed 4000). They describe variation under this partition procedure on the available dataset. Test sets overlap. The shared s0/m0 run also appears in Experiment A.

Estimates are percentage points, left minus right. Higher balanced accuracy (BA) and a smaller equalized-odds gap (EO gap) favor the left system. **Joint** counts splits on which the gap narrowed and BA fell by at most 2 points or rose. **Recall loss** counts splits on which either group's recall fell by more than 2 points. The events can overlap. Frequencies are descriptive.

B and RW denote baseline and reweighted training. LR is logistic regression and RF is random forest. ADB is adversarial debiasing and NN its neural-network control. RRS and URS use reweighted and uniform training draws at sampler seed 5000. EG is the Exponentiated Gradient reduction. CEO is calibrated equalized odds and TO is threshold optimization. Parentheses identify the fitted parent.

A dagger (†) marks an estimate conditional on the available pairs or completed runs. A dash denotes an unavailable value. Failure of a raw model remains visible even when a policy uses its fallback.

## Main comparisons

| Comparison | Pairs | BA | EO gap | Joint | Recall loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| C1 · RW-LR − B-LR | 10/10 | −0.96 [−1.25, −0.68] | −16.64 [−18.14, −15.06] | 10/10 | 10/10 |
| C1 · RW-RF − B-RF | 10/10 | −0.17 [−0.59, +0.19] | −4.32 [−5.32, −3.15] | 10/10 | 2/10 |
| C1 · RW-XGBoost − B-XGBoost | 10/10 | −0.58 [−1.18, +0.00217] | −10.49 [−12.02, −8.95] | 9/10 | 10/10 |
| C1 · RW-LightGBM − B-LightGBM | 10/10 | −0.43 [−0.76, −0.16] | −12.93 [−14.61, −10.99] | 10/10 | 10/10 |
| C1 · RW-TabNet − B-TabNet | 10/10 | −0.72 [−1.34, −0.12] | −9.95 [−13.68, −5.95] | 8/10 | 5/10 |
| C2 · ADB − NN | 10/10 | +0.06 [−0.13, +0.26] | +2.63 [+1.00, +4.11] | 1/10 | 1/10 |
| C3 · RRS-ADB − URS-ADB | 10/10 | +0.41 [+0.14, +0.67] | −0.23 [−4.58, +3.96] | 5/10 | 8/10 |
| C3 · RRS-ADB − ADB | 10/10 | −0.08 [−0.48, +0.31] | −1.00 [−4.01, +1.73] | 4/10 | 7/10 |
| C3 · URS-ADB − ADB | 10/10 | −0.49 [−0.72, −0.26] | −0.77 [−3.63, +1.86] | 4/10 | 5/10 |
| C4 · EG-LR − B-LR | 10/10 | −2.47 [−3.22, −1.76] | −18.43 [−20.91, −15.78] | 3/10 | 10/10 |
| C4 · EG-LR − RW-LR | 10/10 | −1.51 [−2.14, −0.95] | −1.79 [−3.22, −0.41] | 6/10 | 7/10 |
| C4 · EG-RF − B-RF | 10/10 | −0.04 [−0.42, +0.35] | −3.35 [−4.93, −1.45] | 9/10 | 4/10 |
| C4 · EG-RF − RW-RF | 10/10 | +0.13 [−0.14, +0.43] | +0.97 [−0.18, +2.18] | 3/10 | 1/10 |
| C5 · CEO(B-LR) − B-LR | 10/10 | −0.88 [−1.54, −0.38] | +1.94 [−2.24, +6.03] | 3/10 | 0/10 |
| C5 · TO(B-LR) − B-LR | 10/10 | −3.00 [−3.95, −1.98] | −17.04 [−19.92, −13.88] | 3/10 | 7/10 |
| C5 · CEO(RW-LR) − RW-LR | 10/10 | −1.48 [−2.36, −0.68] | +2.97 [+0.46, +5.53] | 2/10 | 0/10 |
| C5 · TO(RW-LR) − RW-LR | 10/10 | −2.15 [−3.17, −1.02] | −0.38 [−2.56, +2.24] | 2/10 | 6/10 |
| C5 · CEO(B-RF) − B-RF | 10/10 | −0.73 [−1.09, −0.39] | −1.06 [−4.50, +2.57] | 6/10 | 0/10 |
| C5 · TO(B-RF) − B-RF | 10/10 | −2.41 [−3.33, −1.57] | −6.98 [−9.22, −4.59] | 4/10 | 2/10 |
| C5 · CEO(RW-RF) − RW-RF | 10/10 | −1.10 [−1.81, −0.43] | −1.84 [−5.00, +1.17] | 3/10 | 0/10 |
| C5 · TO(RW-RF) − RW-RF | 10/10 | −2.48 [−3.75, −1.49] | −2.90 [−5.77, −0.07] | 2/10 | 2/10 |
| C5 · CEO(NN) − NN | 10/10 | −1.04 [−1.93, −0.34] | −1.66 [−4.85, +1.67] | 5/10 | 0/10 |
| C5 · TO(NN) − NN | 10/10 | −1.94 [−2.76, −1.22] | −17.42 [−19.37, −15.27] | 6/10 | 8/10 |
| C5 · CEO(ADB) − ADB | 10/10 | −1.60 [−2.53, −0.80] | −5.51 [−8.53, −2.18] | 6/10 | 0/10 |
| C5 · TO(ADB) − ADB | 10/10 | −1.86 [−2.70, −1.20] | −19.70 [−22.08, −17.30] | 7/10 | 8/10 |
| C6 · CEO(B-LR) − TO(B-LR) | 10/10 | +2.12 [+1.15, +3.14] | +18.99 [+14.24, +23.26] | 0/10 | 6/10 |
| C6 · CEO(RW-LR) − TO(RW-LR) | 10/10 | +0.67 [−0.23, +1.63] | +3.36 [+1.19, +5.56] | 2/10 | 5/10 |
| C6 · CEO(B-RF) − TO(B-RF) | 10/10 | +1.68 [+0.91, +2.63] | +5.92 [+2.47, +9.38] | 2/10 | 9/10 |
| C6 · CEO(RW-RF) − TO(RW-RF) | 10/10 | +1.38 [+0.41, +2.84] | +1.06 [−2.17, +4.74] | 5/10 | 8/10 |
| C6 · CEO(NN) − TO(NN) | 10/10 | +0.90 [−0.11, +1.77] | +15.77 [+11.99, +19.56] | 0/10 | 5/10 |
| C6 · CEO(ADB) − TO(ADB) | 10/10 | +0.25 [−0.63, +1.01] | +14.20 [+10.78, +17.68] | 0/10 | 4/10 |
| C7 · Guard[0] − CEO(ADB) | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0/10 | 0/10 |
| C7 · Guard[0] − RW-RF | 10/10 | +3.56 [+2.45, +4.75] | +11.95 [+7.27, +16.55] | 1/10 | 0/10 |
| C7 · Guard[25] − CEO(ADB) | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0/10 | 0/10 |
| C7 · Guard[25] − RW-RF | 10/10 | +3.56 [+2.45, +4.75] | +11.95 [+7.27, +16.55] | 1/10 | 0/10 |
| C7 · Guard[50] − CEO(ADB) | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0/10 | 0/10 |
| C7 · Guard[50] − RW-RF | 10/10 | +3.56 [+2.45, +4.75] | +11.95 [+7.27, +16.55] | 1/10 | 0/10 |
| C7 · Guard[100] − CEO(ADB) | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0/10 | 0/10 |
| C7 · Guard[100] − RW-RF | 10/10 | +3.56 [+2.45, +4.75] | +11.95 [+7.27, +16.55] | 1/10 | 0/10 |

## Sensitivity comparisons

| Comparison | Pairs | BA | EO gap |
| --- | ---: | ---: | ---: |
| S1 · Guard-LR[0] − Guard[0] | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| S1 · Guard-LR[25] − Guard[25] | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| S1 · Guard-LR[50] − Guard[50] | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| S1 · Guard-LR[100] − Guard[100] | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| S2 · Legacy adaptive CEO − CEO(ADB) | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |

## Validation decisions

Guard[t] uses CEO(ADB) with the RW-RF fallback. Guard-LR[t] changes only the fallback to RW-LR. The threshold t specifies minimum validation rows per group. Zero disables that support test. The legacy adaptive policy clips scores, evaluates three CEO costs and can fall back to RW-RF. A deterioration means lower test BA or a wider test EO gap than the fallback on an accepted split. Fallback failures use selected fallbacks as their denominator. Thresholds reuse splits.

| Policy | Accepted | Fallback | Worse on acceptance | Failed fallback | Support ruled out acceptance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Guard[0] | 10/10 | 0/10 | 9/10 | — | 0/10 |
| Guard[25] | 10/10 | 0/10 | 9/10 | — | 0/10 |
| Guard[50] | 10/10 | 0/10 | 9/10 | — | 0/10 |
| Guard[100] | 10/10 | 0/10 | 9/10 | — | 0/10 |
| Guard-LR[0] | 10/10 | 0/10 | 10/10 | — | 0/10 |
| Guard-LR[25] | 10/10 | 0/10 | 10/10 | — | 0/10 |
| Guard-LR[50] | 10/10 | 0/10 | 10/10 | — | 0/10 |
| Guard-LR[100] | 10/10 | 0/10 | 10/10 | — | 0/10 |
| Legacy adaptive CEO | 10/10 | 0/10 | 9/10 | — | 0/10 |

Legacy candidate fits can return invalid mixing rates under the historical comparison rule. The three rows count candidates separately. The S2 contrast measures the entire adaptive policy.

| Cost | Completed | Invalid rates | Selected | Selected with invalid rates |
| --- | ---: | ---: | ---: | ---: |
| FNR | 10 | 2 | 0 | 0 |
| FPR | 10 | 9 | 0 | 0 |
| Weighted | 10 | 0 | 10 | 0 |

## Individual systems and failed attempts

Means and intervals here are percentages over each system's own completed splits. They use a single-system bootstrap. The paired comparison above can have fewer splits. Blocked predictions are separate from the failed fits that caused them. Each fitted system has ten planned fits. Policies copy a selected output. Constant and near-constant counts use completed outputs.

| System | Runs | Failed fits | Blocked predictions | BA | EO gap | Constant | Near constant |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ADB | 10/10 | 0/10 | 0 | 66.85 [66.07, 67.72] | 25.69 [23.00, 28.40] | 0/10 | 0/10 |
| B-LR | 10/10 | 0/10 | 0 | 65.96 [65.23, 66.86] | 23.16 [20.36, 26.29] | 0/10 | 0/10 |
| B-LightGBM | 10/10 | 0/10 | 0 | 65.92 [64.99, 66.89] | 21.37 [18.64, 24.53] | 0/10 | 0/10 |
| B-RF | 10/10 | 0/10 | 0 | 61.85 [61.09, 62.71] | 12.56 [10.74, 14.56] | 0/10 | 0/10 |
| B-TabNet | 10/10 | 0/10 | 0 | 65.87 [64.95, 66.80] | 19.14 [15.57, 22.28] | 0/10 | 0/10 |
| B-XGBoost | 10/10 | 0/10 | 0 | 65.55 [64.67, 66.43] | 19.06 [15.47, 22.92] | 0/10 | 0/10 |
| CEO(ADB) | 10/10 | 0/10 | 0 | 65.24 [63.94, 66.55] | 20.19 [15.28, 25.39] | 0/10 | 0/10 |
| CEO(B-LR) | 10/10 | 0/10 | 0 | 65.08 [63.97, 66.20] | 25.10 [19.62, 30.82] | 0/10 | 0/10 |
| CEO(B-RF) | 10/10 | 0/10 | 0 | 61.13 [60.42, 61.96] | 11.50 [7.93, 15.31] | 0/10 | 0/10 |
| CEO(NN) | 10/10 | 0/10 | 0 | 65.75 [64.57, 66.95] | 21.40 [16.54, 26.76] | 0/10 | 0/10 |
| CEO(RW-LR) | 10/10 | 0/10 | 0 | 63.52 [62.35, 64.70] | 9.50 [7.30, 11.61] | 0/10 | 0/10 |
| CEO(RW-RF) | 10/10 | 0/10 | 0 | 60.58 [59.66, 61.77] | 6.40 [3.39, 9.77] | 0/10 | 0/10 |
| EG-LR | 10/10 | 0/10 | 0 | 63.49 [62.55, 64.55] | 4.73 [2.68, 7.40] | 0/10 | 0/10 |
| EG-RF | 10/10 | 0/10 | 0 | 61.81 [61.00, 62.71] | 9.21 [6.40, 12.01] | 0/10 | 0/10 |
| Guard-LR[0] | 10/10 | — | 0 | 65.24 [63.94, 66.55] | 20.19 [15.28, 25.39] | 0/10 | 0/10 |
| Guard-LR[100] | 10/10 | — | 0 | 65.24 [63.94, 66.55] | 20.19 [15.28, 25.39] | 0/10 | 0/10 |
| Guard-LR[25] | 10/10 | — | 0 | 65.24 [63.94, 66.55] | 20.19 [15.28, 25.39] | 0/10 | 0/10 |
| Guard-LR[50] | 10/10 | — | 0 | 65.24 [63.94, 66.55] | 20.19 [15.28, 25.39] | 0/10 | 0/10 |
| Guard[0] | 10/10 | — | 0 | 65.24 [63.94, 66.55] | 20.19 [15.28, 25.39] | 0/10 | 0/10 |
| Guard[100] | 10/10 | — | 0 | 65.24 [63.94, 66.55] | 20.19 [15.28, 25.39] | 0/10 | 0/10 |
| Guard[25] | 10/10 | — | 0 | 65.24 [63.94, 66.55] | 20.19 [15.28, 25.39] | 0/10 | 0/10 |
| Guard[50] | 10/10 | — | 0 | 65.24 [63.94, 66.55] | 20.19 [15.28, 25.39] | 0/10 | 0/10 |
| Legacy adaptive CEO | 10/10 | — | 0 | 65.24 [63.94, 66.55] | 20.19 [15.28, 25.39] | 0/10 | 0/10 |
| NN | 10/10 | 0/10 | 0 | 66.79 [65.99, 67.69] | 23.06 [20.64, 25.94] | 0/10 | 0/10 |
| RRS-ADB | 10/10 | 0/10 | 0 | 66.76 [65.91, 67.62] | 24.69 [20.33, 29.27] | 0/10 | 0/10 |
| RW-LR | 10/10 | 0/10 | 0 | 65.00 [64.22, 65.88] | 6.52 [4.73, 8.89] | 0/10 | 0/10 |
| RW-LightGBM | 10/10 | 0/10 | 0 | 65.49 [64.45, 66.52] | 8.44 [5.16, 11.94] | 0/10 | 0/10 |
| RW-RF | 10/10 | 0/10 | 0 | 61.68 [60.81, 62.70] | 8.24 [6.38, 10.16] | 0/10 | 0/10 |
| RW-TabNet | 10/10 | 0/10 | 0 | 65.14 [64.41, 65.86] | 9.19 [4.93, 13.99] | 0/10 | 0/10 |
| RW-XGBoost | 10/10 | 0/10 | 0 | 64.97 [64.04, 65.93] | 8.57 [5.71, 11.58] | 0/10 | 0/10 |
| TO(ADB) | 10/10 | 0/10 | 0 | 64.99 [63.80, 66.26] | 5.99 [3.81, 8.52] | 0/10 | 0/10 |
| TO(B-LR) | 10/10 | 0/10 | 0 | 62.96 [61.50, 64.46] | 6.12 [3.71, 9.03] | 0/10 | 0/10 |
| TO(B-RF) | 10/10 | 0/10 | 0 | 59.44 [58.91, 60.03] | 5.58 [3.85, 7.44] | 0/10 | 0/10 |
| TO(NN) | 10/10 | 0/10 | 0 | 64.85 [63.75, 65.99] | 5.64 [3.80, 7.54] | 0/10 | 0/10 |
| TO(RW-LR) | 10/10 | 0/10 | 0 | 62.85 [61.44, 64.31] | 6.14 [3.69, 9.03] | 0/10 | 0/10 |
| TO(RW-RF) | 10/10 | 0/10 | 0 | 59.20 [58.62, 59.78] | 5.34 [3.69, 7.22] | 0/10 | 0/10 |
| URS-ADB | 10/10 | 0/10 | 0 | 66.35 [65.59, 67.12] | 24.92 [20.83, 28.95] | 0/10 | 0/10 |

## All split differences

Columns s0–s9 correspond to split seeds 2000–2009. Values are percentage points.

<details><summary>Balanced accuracy · 44 comparisons</summary>

| Comparison | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | s9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 · RW-LR − B-LR | −1.85 | −1.31 | −1.20 | −1.14 | −0.23 | −0.39 | −0.86 | −1.22 | −0.86 | −0.58 |
| C1 · RW-RF − B-RF | +0.13 | +0.05 | +0.74 | −0.14 | −1.44 | +0.32 | −1.03 | −0.57 | +0.36 | −0.18 |
| C1 · RW-XGBoost − B-XGBoost | −0.78 | −0.32 | −0.85 | +1.38 | −2.70 | 0.00 | −0.59 | −0.03 | −1.02 | −0.86 |
| C1 · RW-LightGBM − B-LightGBM | +0.08 | −0.62 | −0.28 | −0.27 | −0.43 | −0.29 | −1.35 | −0.07 | +0.15 | −1.27 |
| C1 · RW-TabNet − B-TabNet | −0.18 | −2.49 | −1.46 | +0.24 | −0.74 | −1.55 | +0.27 | +0.10 | +0.40 | −1.81 |
| C2 · ADB − NN | +0.30 | +0.01 | −0.24 | +0.16 | −0.13 | +0.68 | −0.48 | +0.22 | −0.20 | +0.26 |
| C3 · RRS-ADB − URS-ADB | +0.03 | +0.66 | +0.64 | −0.38 | +0.32 | +0.17 | +0.88 | +0.83 | +0.98 | −0.03 |
| C3 · RRS-ADB − ADB | −1.12 | −0.17 | −0.09 | −0.80 | +0.29 | −0.69 | +0.83 | +0.82 | +0.43 | −0.33 |
| C3 · URS-ADB − ADB | −1.14 | −0.83 | −0.73 | −0.41 | −0.03 | −0.87 | −0.05 | −0.01 | −0.55 | −0.31 |
| C4 · EG-LR − B-LR | −2.83 | −4.82 | −2.51 | −2.54 | −0.79 | −0.91 | −2.12 | −3.77 | −1.31 | −3.15 |
| C4 · EG-LR − RW-LR | −0.98 | −3.51 | −1.31 | −1.40 | −0.56 | −0.52 | −1.26 | −2.54 | −0.45 | −2.57 |
| C4 · EG-RF − B-RF | +0.17 | −0.02 | +0.39 | −0.41 | −0.85 | +0.19 | −0.88 | +0.32 | +1.23 | −0.56 |
| C4 · EG-RF − RW-RF | +0.03 | −0.07 | −0.34 | −0.27 | +0.59 | −0.13 | +0.15 | +0.88 | +0.87 | −0.38 |
| C5 · CEO(B-LR) − B-LR | −0.79 | −0.69 | −0.54 | −0.18 | −3.42 | −0.37 | −0.07 | −0.66 | −1.84 | −0.19 |
| C5 · TO(B-LR) − B-LR | −1.75 | +0.11 | −3.30 | −0.89 | −4.38 | −2.51 | −5.11 | −4.25 | −4.31 | −3.59 |
| C5 · CEO(RW-LR) − RW-LR | −0.05 | −0.39 | −0.86 | −1.13 | −4.35 | −2.14 | −1.80 | −0.17 | −3.45 | −0.42 |
| C5 · TO(RW-LR) − RW-LR | +0.02 | +1.42 | −2.16 | −0.72 | −3.95 | −2.05 | −4.33 | −3.01 | −3.52 | −3.15 |
| C5 · CEO(B-RF) − B-RF | −0.07 | −0.11 | −0.36 | −1.73 | −1.14 | −1.40 | −0.47 | −0.36 | −1.33 | −0.28 |
| C5 · TO(B-RF) − B-RF | −2.45 | −0.52 | −5.52 | −3.12 | −2.55 | −3.43 | −1.69 | −0.36 | −1.74 | −2.73 |
| C5 · CEO(RW-RF) − RW-RF | −0.05 | +0.28 | −0.12 | −3.06 | −2.52 | −2.18 | −0.79 | −0.15 | −1.84 | −0.56 |
| C5 · TO(RW-RF) − RW-RF | −1.74 | −0.01 | −7.35 | −3.00 | −2.26 | −3.07 | −1.63 | −0.89 | −2.28 | −2.60 |
| C5 · CEO(NN) − NN | −0.28 | −0.62 | −0.34 | −0.15 | −4.09 | −0.69 | −0.54 | +0.11 | −3.09 | −0.70 |
| C5 · TO(NN) − NN | −1.34 | −1.94 | −1.58 | −0.32 | −1.28 | −2.17 | −3.70 | −2.09 | −4.42 | −0.52 |
| C5 · CEO(ADB) − ADB | −0.13 | −0.41 | −0.46 | −1.74 | −4.40 | −1.37 | −1.31 | −0.45 | −4.06 | −1.72 |
| C5 · TO(ADB) − ADB | −1.58 | −1.13 | −0.77 | −0.45 | −1.64 | −2.82 | −2.34 | −1.87 | −4.93 | −1.05 |
| C6 · CEO(B-LR) − TO(B-LR) | +0.96 | −0.80 | +2.76 | +0.70 | +0.96 | +2.14 | +5.04 | +3.60 | +2.47 | +3.39 |
| C6 · CEO(RW-LR) − TO(RW-LR) | −0.07 | −1.81 | +1.30 | −0.41 | −0.40 | −0.10 | +2.54 | +2.85 | +0.07 | +2.73 |
| C6 · CEO(B-RF) − TO(B-RF) | +2.37 | +0.42 | +5.16 | +1.39 | +1.40 | +2.03 | +1.22 | −0.01 | +0.41 | +2.44 |
| C6 · CEO(RW-RF) − TO(RW-RF) | +1.70 | +0.28 | +7.23 | −0.05 | −0.26 | +0.89 | +0.83 | +0.74 | +0.45 | +2.04 |
| C6 · CEO(NN) − TO(NN) | +1.06 | +1.32 | +1.25 | +0.16 | −2.80 | +1.48 | +3.16 | +2.19 | +1.33 | −0.18 |
| C6 · CEO(ADB) − TO(ADB) | +1.45 | +0.72 | +0.31 | −1.29 | −2.77 | +1.46 | +1.03 | +1.43 | +0.87 | −0.67 |
| C7 · Guard[0] − CEO(ADB) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C7 · Guard[0] − RW-RF | +3.92 | +7.64 | +3.65 | +1.63 | +0.33 | +4.06 | +4.69 | +4.24 | +1.76 | +3.73 |
| C7 · Guard[25] − CEO(ADB) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C7 · Guard[25] − RW-RF | +3.92 | +7.64 | +3.65 | +1.63 | +0.33 | +4.06 | +4.69 | +4.24 | +1.76 | +3.73 |
| C7 · Guard[50] − CEO(ADB) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C7 · Guard[50] − RW-RF | +3.92 | +7.64 | +3.65 | +1.63 | +0.33 | +4.06 | +4.69 | +4.24 | +1.76 | +3.73 |
| C7 · Guard[100] − CEO(ADB) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C7 · Guard[100] − RW-RF | +3.92 | +7.64 | +3.65 | +1.63 | +0.33 | +4.06 | +4.69 | +4.24 | +1.76 | +3.73 |
| S1 · Guard-LR[0] − Guard[0] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S1 · Guard-LR[25] − Guard[25] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S1 · Guard-LR[50] − Guard[50] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S1 · Guard-LR[100] − Guard[100] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S2 · Legacy adaptive CEO − CEO(ADB) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

</details>

<details><summary>Equalized-odds gap · 44 comparisons</summary>

| Comparison | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | s9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 · RW-LR − B-LR | −12.66 | −18.03 | −18.54 | −17.75 | −17.31 | −16.92 | −17.56 | −13.89 | −12.98 | −20.74 |
| C1 · RW-RF − B-RF | −3.81 | −5.13 | −0.08 | −3.89 | −7.02 | −6.03 | −3.28 | −5.00 | −4.64 | −4.31 |
| C1 · RW-XGBoost − B-XGBoost | −10.72 | −10.14 | −14.20 | −10.37 | −14.04 | −6.63 | −7.41 | −11.24 | −7.95 | −12.17 |
| C1 · RW-LightGBM − B-LightGBM | −15.37 | −7.86 | −13.21 | −14.76 | −15.56 | −6.93 | −12.44 | −15.96 | −12.49 | −14.67 |
| C1 · RW-TabNet − B-TabNet | −19.16 | −13.82 | +1.00 | −11.25 | −12.46 | −11.60 | −4.54 | −16.03 | −11.45 | −0.19 |
| C2 · ADB − NN | +6.39 | +2.30 | +0.10 | +3.73 | +1.47 | +5.19 | −2.63 | +3.74 | +1.26 | +4.77 |
| C3 · RRS-ADB − URS-ADB | −5.44 | +8.41 | −3.33 | +7.72 | −10.53 | −10.28 | −0.97 | +9.32 | +1.05 | +1.77 |
| C3 · RRS-ADB − ADB | −5.19 | +0.35 | +1.04 | +5.22 | −6.79 | −9.58 | +2.08 | +0.85 | −2.67 | +4.69 |
| C3 · URS-ADB − ADB | +0.25 | −8.06 | +4.36 | −2.50 | +3.73 | +0.70 | +3.05 | −8.46 | −3.72 | +2.92 |
| C4 · EG-LR − B-LR | −14.01 | −22.98 | −19.07 | −23.76 | −19.78 | −17.39 | −19.89 | −11.94 | −12.33 | −23.17 |
| C4 · EG-LR − RW-LR | −1.35 | −4.95 | −0.53 | −6.02 | −2.47 | −0.47 | −2.33 | +1.95 | +0.65 | −2.43 |
| C4 · EG-RF − B-RF | −4.48 | −0.58 | +3.17 | −1.91 | −6.44 | −3.68 | −3.20 | −4.42 | −6.57 | −5.41 |
| C4 · EG-RF − RW-RF | −0.67 | +4.55 | +3.25 | +1.98 | +0.58 | +2.35 | +0.08 | +0.58 | −1.93 | −1.09 |
| C5 · CEO(B-LR) − B-LR | +10.82 | +11.86 | +6.22 | +2.06 | −11.09 | −4.81 | −1.09 | +5.70 | −2.80 | +2.58 |
| C5 · TO(B-LR) − B-LR | −15.15 | −9.50 | −22.19 | −19.20 | −17.83 | −21.51 | −19.69 | −14.35 | −8.30 | −22.71 |
| C5 · CEO(RW-LR) − RW-LR | +0.28 | +7.73 | −2.63 | −3.66 | +4.72 | +5.45 | +3.84 | +2.42 | +9.95 | +1.62 |
| C5 · TO(RW-LR) − RW-LR | −1.01 | +8.53 | −4.39 | −0.81 | −0.92 | −4.58 | −2.65 | −0.67 | +4.89 | −2.22 |
| C5 · CEO(B-RF) − B-RF | +5.15 | +8.76 | +4.15 | −7.44 | −4.16 | −9.19 | −3.50 | +4.15 | −5.03 | −3.50 |
| C5 · TO(B-RF) − B-RF | −6.44 | −3.30 | −11.11 | −10.05 | −11.76 | −8.45 | −9.96 | −1.44 | −1.18 | −6.11 |
| C5 · CEO(RW-RF) − RW-RF | +4.12 | +6.19 | +2.07 | −9.25 | −10.07 | −1.44 | −4.60 | +0.39 | −0.98 | −4.81 |
| C5 · TO(RW-RF) − RW-RF | −2.23 | +1.82 | −11.75 | −7.03 | −5.82 | −3.73 | −5.26 | +0.46 | +4.82 | −0.31 |
| C5 · CEO(NN) − NN | +5.67 | +6.70 | +3.11 | −0.44 | −9.91 | −5.91 | −2.63 | −1.31 | −7.72 | −4.16 |
| C5 · TO(NN) − NN | −14.16 | −16.96 | −21.73 | −20.67 | −18.13 | −18.87 | −18.47 | −10.56 | −14.32 | −20.39 |
| C5 · CEO(ADB) − ADB | +2.58 | +3.61 | −1.31 | −6.56 | −12.86 | −9.63 | −6.78 | −5.03 | −8.78 | −10.28 |
| C5 · TO(ADB) − ADB | −21.49 | −14.95 | −22.20 | −23.23 | −20.47 | −23.99 | −15.97 | −14.70 | −15.24 | −24.76 |
| C6 · CEO(B-LR) − TO(B-LR) | +25.98 | +21.35 | +28.41 | +21.26 | +6.73 | +16.69 | +18.60 | +20.05 | +5.50 | +25.29 |
| C6 · CEO(RW-LR) − TO(RW-LR) | +1.29 | −0.80 | +1.76 | −2.85 | +5.64 | +10.03 | +6.49 | +3.10 | +5.06 | +3.84 |
| C6 · CEO(B-RF) − TO(B-RF) | +11.60 | +12.06 | +15.26 | +2.61 | +7.60 | −0.74 | +6.46 | +5.58 | −3.86 | +2.61 |
| C6 · CEO(RW-RF) − TO(RW-RF) | +6.35 | +4.36 | +13.82 | −2.22 | −4.25 | +2.30 | +0.67 | −0.08 | −5.81 | −4.50 |
| C6 · CEO(NN) − TO(NN) | +19.83 | +23.66 | +24.84 | +20.23 | +8.22 | +12.97 | +15.84 | +9.25 | +6.61 | +16.23 |
| C6 · CEO(ADB) − TO(ADB) | +24.07 | +18.56 | +20.89 | +16.67 | +7.61 | +14.36 | +9.19 | +9.66 | +6.47 | +14.48 |
| C7 · Guard[0] − CEO(ADB) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C7 · Guard[0] − RW-RF | +23.12 | +23.26 | +17.95 | +12.98 | −1.72 | +7.44 | +4.00 | +12.46 | +7.53 | +12.45 |
| C7 · Guard[25] − CEO(ADB) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C7 · Guard[25] − RW-RF | +23.12 | +23.26 | +17.95 | +12.98 | −1.72 | +7.44 | +4.00 | +12.46 | +7.53 | +12.45 |
| C7 · Guard[50] − CEO(ADB) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C7 · Guard[50] − RW-RF | +23.12 | +23.26 | +17.95 | +12.98 | −1.72 | +7.44 | +4.00 | +12.46 | +7.53 | +12.45 |
| C7 · Guard[100] − CEO(ADB) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C7 · Guard[100] − RW-RF | +23.12 | +23.26 | +17.95 | +12.98 | −1.72 | +7.44 | +4.00 | +12.46 | +7.53 | +12.45 |
| S1 · Guard-LR[0] − Guard[0] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S1 · Guard-LR[25] − Guard[25] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S1 · Guard-LR[50] − Guard[50] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S1 · Guard-LR[100] − Guard[100] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S2 · Legacy adaptive CEO − CEO(ADB) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

</details>

## Reading the endpoint file

The [tab-separated file](compas-b-endpoints.tsv) contains one row per system or comparison and endpoint. Rates and differences use the original scale. Counts stay in observations. The estimate uses all completed splits for that system or pair. Descriptives use metric-valid values. Empty cells denote missing values. Unavailable splits identify failed or blocked runs. Undefined reasons follow the left and right arm order.

A draw containing an undefined metric is invalid. Only valid-only bounds can be shown when some draws are invalid. Log-DI requires positive selection rates in every completed block. The evidence lists zero-rate cases, source attempts and the score semantics for each split. EG scores are probabilities of decisions, so outcome Brier scores are undefined.

## Reproduction

Run from the project root in the reference environment on laptop A. The first command rechecks the campaign attempts before reusing a matching estimate. Add `--recompute` for fresh split draws. The second command rebuilds the split figures.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_b
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_b
```
