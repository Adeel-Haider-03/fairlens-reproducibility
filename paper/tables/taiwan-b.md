# Taiwan Credit · Experiment B

[Four-dataset overview](experiment-b.md) · [Split figure](../figures/taiwan-b-splits.png) · [All 80 endpoints by split](taiwan-b-endpoints.tsv) · [Estimates and campaign receipts](taiwan-b-21348a69e55b9fbb.json)

The same training seed (1000) and prediction seed (3000) apply to ten partitions of each dataset. Each difference compares systems on the same split. Means give each available pair equal weight. Brackets give pointwise 95% percentile intervals from 10,000 paired split draws (PCG64, seed 4000). They describe variation under this partition procedure on the available dataset. Test sets overlap. The shared s0/m0 run also appears in Experiment A.

Estimates are percentage points, left minus right. Higher balanced accuracy (BA) and a smaller equalized-odds gap (EO gap) favor the left system. **Joint** counts splits on which the gap narrowed and BA fell by at most 2 points or rose. **Recall loss** counts splits on which either group's recall fell by more than 2 points. The events can overlap. Frequencies are descriptive.

B and RW denote baseline and reweighted training. LR is logistic regression and RF is random forest. ADB is adversarial debiasing and NN its neural-network control. RRS and URS use reweighted and uniform training draws at sampler seed 5000. EG is the Exponentiated Gradient reduction. CEO is calibrated equalized odds and TO is threshold optimization. Parentheses identify the fitted parent.

A dagger (†) marks an estimate conditional on the available pairs or completed runs. A dash denotes an unavailable value. Failure of a raw model remains visible even when a policy uses its fallback.

## Main comparisons

| Comparison | Pairs | BA | EO gap | Joint | Recall loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| C1 · RW-LR − B-LR | 10/10 | −0.17 [−0.30, −0.02] | −2.30 [−3.96, −0.58] | 7/10 | 0/10 |
| C1 · RW-RF − B-RF | 10/10 | +0.16 [+0.00065, +0.32] | +0.35 [−0.45, +1.23] | 4/10 | 0/10 |
| C1 · RW-XGBoost − B-XGBoost | 10/10 | −0.10 [−0.38, +0.15] | −1.79 [−2.97, −0.69] | 8/10 | 0/10 |
| C1 · RW-LightGBM − B-LightGBM | 10/10 | −0.00279 [−0.18, +0.17] | −1.45 [−2.09, −0.87] | 10/10 | 0/10 |
| C1 · RW-TabNet − B-TabNet | 10/10 | +0.47 [−0.03, +0.95] | −0.17 [−0.99, +0.53] | 5/10 | 0/10 |
| C2 · ADB − NN | 10/10 | −0.18 [−0.53, +0.13] | +4.16 [+0.52, +8.15] | 3/10 | 3/10 |
| C3 · RRS-ADB − URS-ADB | 10/10 | −0.26 [−1.05, +0.61] | −1.60 [−5.30, +1.98] | 5/10 | 2/10 |
| C3 · RRS-ADB − ADB | 10/10 | −0.82 [−1.59, −0.04] | −4.78 [−7.04, −2.13] | 7/10 | 1/10 |
| C3 · URS-ADB − ADB | 10/10 | −0.55 [−0.96, −0.16] | −3.18 [−7.52, +1.03] | 7/10 | 1/10 |
| C4 · EG-LR − B-LR | 10/10 | −0.17 [−0.26, −0.08] | −2.56 [−3.36, −1.75] | 10/10 | 0/10 |
| C4 · EG-LR − RW-LR | 10/10 | −4.6e−05 [−0.08, +0.08] | −0.26 [−1.45, +1.00] | 5/10 | 0/10 |
| C4 · EG-RF − B-RF | 10/10 | +0.31 [+0.16, +0.46] | +0.28 [−0.19, +0.77] | 5/10 | 0/10 |
| C4 · EG-RF − RW-RF | 10/10 | +0.15 [−0.02, +0.35] | −0.07 [−0.71, +0.52] | 4/10 | 0/10 |
| C5 · CEO(B-LR) − B-LR | 10/10 | −3.79 [−4.06, −3.52] | +14.84 [+13.82, +15.86] | 0/10 | 0/10 |
| C5 · TO(B-LR) − B-LR | 10/10 | +3.81 [+2.98, +4.52] | −2.17 [−3.90, −0.37] | 8/10 | 10/10 |
| C5 · CEO(RW-LR) − RW-LR | 10/10 | −2.75 [−3.06, −2.44] | +6.45 [+4.37, +8.65] | 0/10 | 0/10 |
| C5 · TO(RW-LR) − RW-LR | 10/10 | +4.13 [+3.30, +4.84] | −0.08 [−0.99, +0.90] | 6/10 | 9/10 |
| C5 · CEO(B-RF) − B-RF | 10/10 | −3.78 [−4.14, −3.45] | +15.48 [+13.91, +17.02] | 0/10 | 0/10 |
| C5 · TO(B-RF) − B-RF | 10/10 | −1.27 [−2.78, +0.18] | −0.99 [−2.39, +0.20] | 3/10 | 3/10 |
| C5 · CEO(RW-RF) − RW-RF | 10/10 | −3.67 [−3.90, −3.44] | +15.00 [+13.85, +16.06] | 0/10 | 0/10 |
| C5 · TO(RW-RF) − RW-RF | 10/10 | −1.15 [−2.62, −0.06] | −0.75 [−1.42, −0.10] | 5/10 | 2/10 |
| C5 · CEO(NN) − NN | 10/10 | −3.71 [−4.09, −3.36] | +15.07 [+13.69, +16.55] | 0/10 | 0/10 |
| C5 · TO(NN) − NN | 10/10 | −0.49 [−1.28, +0.31] | −1.21 [−2.50, +0.06] | 6/10 | 3/10 |
| C5 · CEO(ADB) − ADB | 10/10 | −2.73 [−3.99, −1.55] | +9.97 [+4.30, +15.86] | 1/10 | 0/10 |
| C5 · TO(ADB) − ADB | 10/10 | −0.30 [−1.10, +0.46] | −5.32 [−8.53, −2.47] | 7/10 | 5/10 |
| C6 · CEO(B-LR) − TO(B-LR) | 10/10 | −7.60 [−8.39, −6.80] | +17.01 [+14.88, +19.15] | 0/10 | 0/10 |
| C6 · CEO(RW-LR) − TO(RW-LR) | 10/10 | −6.89 [−7.68, −6.07] | +6.53 [+4.21, +8.95] | 0/10 | 0/10 |
| C6 · CEO(B-RF) − TO(B-RF) | 10/10 | −2.51 [−3.88, −1.02] | +16.47 [+14.78, +18.04] | 0/10 | 3/10 |
| C6 · CEO(RW-RF) − TO(RW-RF) | 10/10 | −2.52 [−3.62, −1.01] | +15.76 [+14.46, +16.77] | 0/10 | 1/10 |
| C6 · CEO(NN) − TO(NN) | 10/10 | −3.21 [−3.99, −2.45] | +16.28 [+14.57, +18.03] | 0/10 | 0/10 |
| C6 · CEO(ADB) − TO(ADB) | 10/10 | −2.43 [−3.88, −0.98] | +15.29 [+9.22, +21.78] | 0/10 | 3/10 |
| C7 · Guard[0] − CEO(ADB) | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0/10 | 0/10 |
| C7 · Guard[0] − RW-RF | 10/10 | −3.02 [−4.10, −2.05] | +14.69 [+8.76, +21.38] | 0/10 | 2/10 |
| C7 · Guard[25] − CEO(ADB) | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0/10 | 0/10 |
| C7 · Guard[25] − RW-RF | 10/10 | −3.02 [−4.10, −2.05] | +14.69 [+8.76, +21.38] | 0/10 | 2/10 |
| C7 · Guard[50] − CEO(ADB) | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0/10 | 0/10 |
| C7 · Guard[50] − RW-RF | 10/10 | −3.02 [−4.10, −2.05] | +14.69 [+8.76, +21.38] | 0/10 | 2/10 |
| C7 · Guard[100] − CEO(ADB) | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0/10 | 0/10 |
| C7 · Guard[100] − RW-RF | 10/10 | −3.02 [−4.10, −2.05] | +14.69 [+8.76, +21.38] | 0/10 | 2/10 |

## Sensitivity comparisons

| Comparison | Pairs | BA | EO gap |
| --- | ---: | ---: | ---: |
| S1 · Guard-LR[0] − Guard[0] | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| S1 · Guard-LR[25] − Guard[25] | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| S1 · Guard-LR[50] − Guard[50] | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| S1 · Guard-LR[100] − Guard[100] | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| S2 · Legacy adaptive CEO − CEO(ADB) | 10/10 | +0.02 [−1.96, +1.79] | −13.45 [−19.54, −7.50] |

## Validation decisions

Guard[t] uses CEO(ADB) with the RW-RF fallback. Guard-LR[t] changes only the fallback to RW-LR. The threshold t specifies minimum validation rows per group. Zero disables that support test. The legacy adaptive policy clips scores, evaluates three CEO costs and can fall back to RW-RF. A deterioration means lower test BA or a wider test EO gap than the fallback on an accepted split. Fallback failures use selected fallbacks as their denominator. Thresholds reuse splits.

| Policy | Accepted | Fallback | Worse on acceptance | Failed fallback | Support ruled out acceptance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Guard[0] | 10/10 | 0/10 | 10/10 | — | 0/10 |
| Guard[25] | 10/10 | 0/10 | 10/10 | — | 0/10 |
| Guard[50] | 10/10 | 0/10 | 10/10 | — | 0/10 |
| Guard[100] | 10/10 | 0/10 | 10/10 | — | 0/10 |
| Guard-LR[0] | 10/10 | 0/10 | 9/10 | — | 0/10 |
| Guard-LR[25] | 10/10 | 0/10 | 9/10 | — | 0/10 |
| Guard-LR[50] | 10/10 | 0/10 | 9/10 | — | 0/10 |
| Guard-LR[100] | 10/10 | 0/10 | 9/10 | — | 0/10 |
| Legacy adaptive CEO | 10/10 | 0/10 | 10/10 | — | 0/10 |

Legacy candidate fits can return invalid mixing rates under the historical comparison rule. The three rows count candidates separately. The S2 contrast measures the entire adaptive policy.

| Cost | Completed | Invalid rates | Selected | Selected with invalid rates |
| --- | ---: | ---: | ---: | ---: |
| FNR | 10 | 1 | 0 | 0 |
| FPR | 10 | 0 | 9 | 0 |
| Weighted | 10 | 0 | 1 | 0 |

## Individual systems and failed attempts

Means and intervals here are percentages over each system's own completed splits. They use a single-system bootstrap. The paired comparison above can have fewer splits. Blocked predictions are separate from the failed fits that caused them. Each fitted system has ten planned fits. Policies copy a selected output. Constant and near-constant counts use completed outputs.

| System | Runs | Failed fits | Blocked predictions | BA | EO gap | Constant | Near constant |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ADB | 10/10 | 0/10 | 0 | 65.44 [64.94, 65.93] | 8.41 [5.75, 11.43] | 0/10 | 0/10 |
| B-LR | 10/10 | 0/10 | 0 | 60.92 [60.62, 61.17] | 4.86 [3.69, 6.13] | 0/10 | 0/10 |
| B-LightGBM | 10/10 | 0/10 | 0 | 65.85 [65.51, 66.21] | 3.97 [2.38, 5.75] | 0/10 | 0/10 |
| B-RF | 10/10 | 0/10 | 0 | 65.57 [65.21, 65.93] | 3.33 [2.15, 4.68] | 0/10 | 0/10 |
| B-TabNet | 10/10 | 0/10 | 0 | 64.85 [64.44, 65.26] | 2.91 [1.58, 4.52] | 0/10 | 0/10 |
| B-XGBoost | 10/10 | 0/10 | 0 | 65.30 [64.93, 65.66] | 4.12 [2.63, 6.22] | 0/10 | 0/10 |
| CEO(ADB) | 10/10 | 0/10 | 0 | 62.70 [61.63, 63.79] | 18.37 [12.12, 24.89] | 0/10 | 0/10 |
| CEO(B-LR) | 10/10 | 0/10 | 0 | 57.13 [56.80, 57.46] | 19.70 [18.05, 21.47] | 0/10 | 0/10 |
| CEO(B-RF) | 10/10 | 0/10 | 0 | 61.79 [61.33, 62.21] | 18.82 [16.73, 20.89] | 0/10 | 0/10 |
| CEO(NN) | 10/10 | 0/10 | 0 | 61.91 [61.53, 62.25] | 19.31 [17.00, 21.79] | 0/10 | 0/10 |
| CEO(RW-LR) | 10/10 | 0/10 | 0 | 57.99 [57.71, 58.29] | 9.01 [7.26, 11.05] | 0/10 | 0/10 |
| CEO(RW-RF) | 10/10 | 0/10 | 0 | 62.05 [61.72, 62.40] | 18.69 [16.60, 20.94] | 0/10 | 0/10 |
| EG-LR | 10/10 | 0/10 | 0 | 60.75 [60.51, 60.98] | 2.30 [1.49, 3.50] | 0/10 | 0/10 |
| EG-RF | 10/10 | 0/10 | 0 | 65.87 [65.52, 66.23] | 3.62 [2.36, 5.09] | 0/10 | 0/10 |
| Guard-LR[0] | 10/10 | — | 0 | 62.70 [61.63, 63.79] | 18.37 [12.12, 24.89] | 0/10 | 0/10 |
| Guard-LR[100] | 10/10 | — | 0 | 62.70 [61.63, 63.79] | 18.37 [12.12, 24.89] | 0/10 | 0/10 |
| Guard-LR[25] | 10/10 | — | 0 | 62.70 [61.63, 63.79] | 18.37 [12.12, 24.89] | 0/10 | 0/10 |
| Guard-LR[50] | 10/10 | — | 0 | 62.70 [61.63, 63.79] | 18.37 [12.12, 24.89] | 0/10 | 0/10 |
| Guard[0] | 10/10 | — | 0 | 62.70 [61.63, 63.79] | 18.37 [12.12, 24.89] | 0/10 | 0/10 |
| Guard[100] | 10/10 | — | 0 | 62.70 [61.63, 63.79] | 18.37 [12.12, 24.89] | 0/10 | 0/10 |
| Guard[25] | 10/10 | — | 0 | 62.70 [61.63, 63.79] | 18.37 [12.12, 24.89] | 0/10 | 0/10 |
| Guard[50] | 10/10 | — | 0 | 62.70 [61.63, 63.79] | 18.37 [12.12, 24.89] | 0/10 | 0/10 |
| Legacy adaptive CEO | 10/10 | — | 0 | 62.72 [61.44, 63.84] | 4.92 [2.72, 7.19] | 0/10 | 0/10 |
| NN | 10/10 | 0/10 | 0 | 65.61 [65.14, 66.03] | 4.25 [2.64, 6.10] | 0/10 | 0/10 |
| RRS-ADB | 10/10 | 0/10 | 0 | 64.62 [63.88, 65.42] | 3.63 [2.17, 5.43] | 0/10 | 0/10 |
| RW-LR | 10/10 | 0/10 | 0 | 60.75 [60.53, 60.97] | 2.56 [1.81, 3.29] | 0/10 | 0/10 |
| RW-LightGBM | 10/10 | 0/10 | 0 | 65.85 [65.44, 66.25] | 2.52 [1.25, 4.21] | 0/10 | 0/10 |
| RW-RF | 10/10 | 0/10 | 0 | 65.72 [65.31, 66.13] | 3.68 [2.22, 5.52] | 0/10 | 0/10 |
| RW-TabNet | 10/10 | 0/10 | 0 | 65.33 [64.71, 65.95] | 2.74 [1.89, 3.65] | 0/10 | 0/10 |
| RW-XGBoost | 10/10 | 0/10 | 0 | 65.20 [64.84, 65.56] | 2.34 [1.41, 3.66] | 0/10 | 0/10 |
| TO(ADB) | 10/10 | 0/10 | 0 | 65.13 [64.45, 65.79] | 3.08 [2.33, 3.85] | 0/10 | 0/10 |
| TO(B-LR) | 10/10 | 0/10 | 0 | 64.73 [63.89, 65.53] | 2.69 [1.80, 3.78] | 0/10 | 0/10 |
| TO(B-RF) | 10/10 | 0/10 | 0 | 64.30 [62.86, 65.65] | 2.35 [1.49, 3.42] | 0/10 | 0/10 |
| TO(NN) | 10/10 | 0/10 | 0 | 65.12 [64.52, 65.80] | 3.04 [2.23, 3.89] | 0/10 | 0/10 |
| TO(RW-LR) | 10/10 | 0/10 | 0 | 64.88 [64.07, 65.64] | 2.48 [1.55, 3.63] | 0/10 | 0/10 |
| TO(RW-RF) | 10/10 | 0/10 | 0 | 64.57 [62.83, 65.85] | 2.93 [1.50, 4.74] | 0/10 | 0/10 |
| URS-ADB | 10/10 | 0/10 | 0 | 64.88 [64.19, 65.52] | 5.22 [2.64, 8.31] | 0/10 | 0/10 |

## All split differences

Columns s0–s9 correspond to split seeds 2000–2009. Values are percentage points.

<details><summary>Balanced accuracy · 44 comparisons</summary>

| Comparison | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | s9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 · RW-LR − B-LR | −0.37 | −0.32 | −0.06 | +0.30 | −0.18 | −0.27 | −0.09 | −0.45 | +0.12 | −0.37 |
| C1 · RW-RF − B-RF | +0.26 | +0.30 | +0.50 | −0.14 | −0.15 | −0.10 | +0.55 | +0.39 | −0.05 | −0.01 |
| C1 · RW-XGBoost − B-XGBoost | −0.70 | −0.15 | −0.01 | −0.97 | −0.23 | +0.06 | +0.26 | −0.05 | +0.26 | +0.51 |
| C1 · RW-LightGBM − B-LightGBM | +0.39 | +0.29 | −0.40 | −0.18 | −0.43 | −0.18 | +0.31 | +0.18 | −0.04 | +0.04 |
| C1 · RW-TabNet − B-TabNet | −0.85 | +0.47 | +0.66 | −0.78 | +0.73 | +0.04 | +0.92 | +0.59 | +0.94 | +1.98 |
| C2 · ADB − NN | −0.35 | +0.49 | −1.16 | −0.29 | +0.26 | −0.10 | +0.27 | +0.15 | +0.09 | −1.11 |
| C3 · RRS-ADB − URS-ADB | −1.58 | −2.07 | −0.82 | +2.43 | −1.41 | −0.81 | +0.62 | +0.91 | −1.00 | +1.10 |
| C3 · RRS-ADB − ADB | −2.32 | −3.17 | −1.48 | +0.54 | −1.17 | −1.14 | +0.06 | −0.13 | −0.78 | +1.41 |
| C3 · URS-ADB − ADB | −0.74 | −1.10 | −0.65 | −1.89 | +0.25 | −0.33 | −0.55 | −1.04 | +0.22 | +0.32 |
| C4 · EG-LR − B-LR | −0.14 | −0.23 | −0.04 | +0.10 | −0.23 | −0.12 | −0.18 | −0.39 | −0.04 | −0.40 |
| C4 · EG-LR − RW-LR | +0.23 | +0.09 | +0.02 | −0.20 | −0.05 | +0.15 | −0.10 | +0.06 | −0.17 | −0.03 |
| C4 · EG-RF − B-RF | +0.29 | +0.48 | +0.24 | +0.01 | −0.09 | +0.35 | +0.39 | +0.39 | +0.82 | +0.17 |
| C4 · EG-RF − RW-RF | +0.03 | +0.17 | −0.26 | +0.15 | +0.06 | +0.45 | −0.15 | −0.00466 | +0.87 | +0.18 |
| C5 · CEO(B-LR) − B-LR | −2.99 | −4.56 | −3.88 | −3.54 | −4.20 | −3.86 | −4.19 | −3.72 | −3.37 | −3.56 |
| C5 · TO(B-LR) − B-LR | +4.94 | +5.43 | +3.87 | +4.44 | +4.95 | +2.41 | +1.24 | +2.92 | +3.64 | +4.29 |
| C5 · CEO(RW-LR) − RW-LR | −2.09 | −3.35 | −3.05 | −1.94 | −3.37 | −2.72 | −3.40 | −2.40 | −2.40 | −2.82 |
| C5 · TO(RW-LR) − RW-LR | +5.26 | +5.82 | +4.23 | +3.76 | +5.00 | +2.87 | +1.43 | +4.90 | +3.42 | +4.65 |
| C5 · CEO(B-RF) − B-RF | −3.17 | −3.96 | −4.66 | −3.14 | −3.64 | −3.35 | −4.45 | −3.37 | −3.49 | −4.56 |
| C5 · TO(B-RF) − B-RF | +1.32 | −2.16 | +0.42 | +0.24 | −3.73 | +2.45 | −3.85 | −5.30 | −0.79 | −1.29 |
| C5 · CEO(RW-RF) − RW-RF | −3.23 | −4.22 | −4.00 | −3.35 | −3.66 | −3.47 | −4.01 | −3.54 | −3.11 | −4.10 |
| C5 · TO(RW-RF) − RW-RF | +0.84 | −0.26 | +0.15 | +0.28 | −0.97 | −6.86 | −0.82 | +0.15 | −2.12 | −1.94 |
| C5 · CEO(NN) − NN | −3.33 | −3.90 | −4.89 | −2.82 | −3.65 | −3.72 | −4.24 | −3.28 | −3.06 | −4.17 |
| C5 · TO(NN) − NN | −1.15 | −0.74 | +0.24 | +0.14 | +1.45 | −0.70 | −1.35 | −1.44 | +1.55 | −2.95 |
| C5 · CEO(ADB) − ADB | −0.27 | −6.75 | −1.11 | −1.57 | −3.95 | −3.57 | −4.33 | −1.61 | −3.91 | −0.28 |
| C5 · TO(ADB) − ADB | −1.76 | −0.11 | +1.59 | +0.86 | +0.19 | −0.47 | −2.40 | −1.67 | +1.13 | −0.40 |
| C6 · CEO(B-LR) − TO(B-LR) | −7.93 | −10.00 | −7.76 | −7.98 | −9.15 | −6.27 | −5.43 | −6.64 | −7.01 | −7.85 |
| C6 · CEO(RW-LR) − TO(RW-LR) | −7.35 | −9.17 | −7.28 | −5.70 | −8.38 | −5.58 | −4.82 | −7.30 | −5.82 | −7.47 |
| C6 · CEO(B-RF) − TO(B-RF) | −4.49 | −1.79 | −5.08 | −3.37 | +0.09 | −5.79 | −0.60 | +1.93 | −2.70 | −3.27 |
| C6 · CEO(RW-RF) − TO(RW-RF) | −4.07 | −3.96 | −4.15 | −3.63 | −2.70 | +3.39 | −3.20 | −3.69 | −0.99 | −2.16 |
| C6 · CEO(NN) − TO(NN) | −2.18 | −3.16 | −5.13 | −2.96 | −5.10 | −3.02 | −2.89 | −1.84 | −4.60 | −1.22 |
| C6 · CEO(ADB) − TO(ADB) | +1.49 | −6.63 | −2.70 | −2.43 | −4.15 | −3.10 | −1.93 | +0.06 | −5.04 | +0.12 |
| C7 · Guard[0] − CEO(ADB) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C7 · Guard[0] − RW-RF | −1.26 | −6.39 | −1.78 | −2.37 | −3.27 | −3.02 | −4.87 | −1.60 | −4.49 | −1.18 |
| C7 · Guard[25] − CEO(ADB) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C7 · Guard[25] − RW-RF | −1.26 | −6.39 | −1.78 | −2.37 | −3.27 | −3.02 | −4.87 | −1.60 | −4.49 | −1.18 |
| C7 · Guard[50] − CEO(ADB) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C7 · Guard[50] − RW-RF | −1.26 | −6.39 | −1.78 | −2.37 | −3.27 | −3.02 | −4.87 | −1.60 | −4.49 | −1.18 |
| C7 · Guard[100] − CEO(ADB) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C7 · Guard[100] − RW-RF | −1.26 | −6.39 | −1.78 | −2.37 | −3.27 | −3.02 | −4.87 | −1.60 | −4.49 | −1.18 |
| S1 · Guard-LR[0] − Guard[0] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S1 · Guard-LR[25] − Guard[25] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S1 · Guard-LR[50] − Guard[50] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S1 · Guard-LR[100] − Guard[100] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S2 · Legacy adaptive CEO − CEO(ADB) | −3.01 | +2.91 | −5.30 | 0.00 | +2.71 | +2.87 | +2.74 | +0.05 | +1.84 | −4.63 |

</details>

<details><summary>Equalized-odds gap · 44 comparisons</summary>

| Comparison | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | s9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 · RW-LR − B-LR | −2.38 | +0.56 | +1.75 | +1.06 | −3.91 | −3.53 | −6.18 | −4.12 | −5.78 | −0.44 |
| C1 · RW-RF − B-RF | +1.08 | −1.33 | +1.42 | −0.33 | −0.70 | +0.57 | +3.23 | −1.46 | +0.13 | +0.84 |
| C1 · RW-XGBoost − B-XGBoost | +1.03 | −1.78 | −1.63 | −1.23 | −4.43 | −4.31 | −4.35 | −0.29 | −0.93 | +0.04 |
| C1 · RW-LightGBM − B-LightGBM | −0.33 | −1.20 | −0.63 | −0.94 | −2.74 | −2.02 | −0.93 | −3.46 | −1.80 | −0.40 |
| C1 · RW-TabNet − B-TabNet | −1.09 | +0.90 | +0.61 | +0.59 | −1.13 | −0.01 | −3.08 | −0.16 | +1.48 | +0.21 |
| C2 · ADB − NN | +8.83 | +8.96 | +16.80 | +3.63 | −2.60 | −1.83 | +0.03 | −2.81 | +1.62 | +8.95 |
| C3 · RRS-ADB − URS-ADB | −4.18 | −3.79 | +8.95 | −13.77 | −0.44 | +0.61 | −6.40 | +4.09 | −2.40 | +1.37 |
| C3 · RRS-ADB − ADB | −8.97 | −8.56 | −8.52 | −3.87 | −4.99 | −3.02 | −6.29 | +4.04 | −0.04 | −7.55 |
| C3 · URS-ADB − ADB | −4.79 | −4.77 | −17.47 | +9.90 | −4.55 | −3.63 | +0.11 | −0.05 | +2.36 | −8.92 |
| C4 · EG-LR − B-LR | −2.23 | −0.71 | −1.31 | −0.66 | −3.67 | −3.02 | −2.23 | −4.63 | −4.07 | −3.03 |
| C4 · EG-LR − RW-LR | +0.15 | −1.27 | −3.07 | −1.72 | +0.24 | +0.52 | +3.95 | −0.51 | +1.71 | −2.59 |
| C4 · EG-RF − B-RF | +0.86 | −0.78 | −0.24 | +0.12 | −0.13 | −0.46 | +1.61 | −0.33 | +1.32 | +0.85 |
| C4 · EG-RF − RW-RF | −0.23 | +0.55 | −1.66 | +0.44 | +0.56 | −1.03 | −1.63 | +1.14 | +1.19 | +0.01 |
| C5 · CEO(B-LR) − B-LR | +11.70 | +17.95 | +15.29 | +13.70 | +16.22 | +15.29 | +16.22 | +14.23 | +13.56 | +14.23 |
| C5 · TO(B-LR) − B-LR | −2.66 | −1.29 | +1.64 | −0.19 | −5.09 | −2.54 | −6.91 | −2.79 | −4.47 | +2.61 |
| C5 · CEO(RW-LR) − RW-LR | +4.32 | +4.90 | +3.77 | +1.08 | +9.76 | +7.96 | +13.16 | +6.25 | +9.75 | +3.56 |
| C5 · TO(RW-LR) − RW-LR | −0.63 | −2.36 | −0.28 | −1.39 | −1.47 | +1.25 | −0.96 | +0.94 | +1.05 | +3.05 |
| C5 · CEO(B-RF) − B-RF | +13.56 | +16.49 | +18.75 | +10.34 | +15.29 | +14.23 | +18.09 | +14.23 | +14.89 | +18.94 |
| C5 · TO(B-RF) − B-RF | −0.43 | −0.42 | +1.89 | −0.41 | −5.69 | −2.19 | −0.74 | −3.19 | +0.06 | +1.23 |
| C5 · CEO(RW-RF) − RW-RF | +13.70 | +17.29 | +16.62 | +10.94 | +15.43 | +14.76 | +16.09 | +14.89 | +13.43 | +16.89 |
| C5 · TO(RW-RF) − RW-RF | −1.87 | −0.37 | +0.60 | +0.27 | −2.49 | −1.39 | −0.59 | −1.45 | −1.22 | +0.98 |
| C5 · CEO(NN) − NN | +13.39 | +16.09 | +19.41 | +11.34 | +14.76 | +15.29 | +17.15 | +13.30 | +12.90 | +17.02 |
| C5 · TO(NN) − NN | +1.61 | +1.03 | +1.01 | −1.27 | −4.16 | −2.47 | −4.06 | −3.12 | −1.38 | +0.69 |
| C5 · CEO(ADB) − ADB | +1.74 | +27.93 | +5.91 | −4.51 | +15.96 | +14.23 | +17.55 | +3.10 | +16.36 | +1.39 |
| C5 · TO(ADB) − ADB | −8.99 | −8.80 | −16.11 | −4.36 | −1.69 | +0.06 | −5.05 | +1.35 | −2.40 | −7.25 |
| C6 · CEO(B-LR) − TO(B-LR) | +14.36 | +19.24 | +13.65 | +13.89 | +21.31 | +17.83 | +23.14 | +17.02 | +18.03 | +11.62 |
| C6 · CEO(RW-LR) − TO(RW-LR) | +4.95 | +7.27 | +4.05 | +2.47 | +11.23 | +6.71 | +14.13 | +5.32 | +8.70 | +0.51 |
| C6 · CEO(B-RF) − TO(B-RF) | +14.00 | +16.91 | +16.86 | +10.75 | +20.99 | +16.42 | +18.82 | +17.42 | +14.83 | +17.71 |
| C6 · CEO(RW-RF) − TO(RW-RF) | +15.57 | +17.65 | +16.03 | +10.68 | +17.91 | +16.15 | +16.68 | +16.35 | +14.65 | +15.91 |
| C6 · CEO(NN) − TO(NN) | +11.78 | +15.06 | +18.40 | +12.61 | +18.92 | +17.76 | +21.22 | +16.42 | +14.28 | +16.33 |
| C6 · CEO(ADB) − TO(ADB) | +10.73 | +36.72 | +22.03 | −0.16 | +17.65 | +14.17 | +22.61 | +1.75 | +18.76 | +8.64 |
| C7 · Guard[0] − CEO(ADB) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C7 · Guard[0] − RW-RF | +9.33 | +38.38 | +21.82 | −0.40 | +15.91 | +13.07 | +17.13 | +2.31 | +19.07 | +10.26 |
| C7 · Guard[25] − CEO(ADB) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C7 · Guard[25] − RW-RF | +9.33 | +38.38 | +21.82 | −0.40 | +15.91 | +13.07 | +17.13 | +2.31 | +19.07 | +10.26 |
| C7 · Guard[50] − CEO(ADB) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C7 · Guard[50] − RW-RF | +9.33 | +38.38 | +21.82 | −0.40 | +15.91 | +13.07 | +17.13 | +2.31 | +19.07 | +10.26 |
| C7 · Guard[100] − CEO(ADB) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C7 · Guard[100] − RW-RF | +9.33 | +38.38 | +21.82 | −0.40 | +15.91 | +13.07 | +17.13 | +2.31 | +19.07 | +10.26 |
| S1 · Guard-LR[0] − Guard[0] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S1 · Guard-LR[25] − Guard[25] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S1 · Guard-LR[50] − Guard[50] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S1 · Guard-LR[100] − Guard[100] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S2 · Legacy adaptive CEO − CEO(ADB) | −8.13 | −28.93 | −15.55 | 0.00 | −20.52 | −17.88 | −26.42 | −0.27 | −13.58 | −3.24 |

</details>

## Reading the endpoint file

The [tab-separated file](taiwan-b-endpoints.tsv) contains one row per system or comparison and endpoint. Rates and differences use the original scale. Counts stay in observations. The estimate uses all completed splits for that system or pair. Descriptives use metric-valid values. Empty cells denote missing values. Unavailable splits identify failed or blocked runs. Undefined reasons follow the left and right arm order.

A draw containing an undefined metric is invalid. Only valid-only bounds can be shown when some draws are invalid. Log-DI requires positive selection rates in every completed block. The evidence lists zero-rate cases, source attempts and the score semantics for each split. EG scores are probabilities of decisions, so outcome Brier scores are undefined.

## Reproduction

Run from the project root in the reference environment on laptop A. The first command rechecks the campaign attempts before reusing a matching estimate. Add `--recompute` for fresh split draws. The second command rebuilds the split figures.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_b
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_b
```
