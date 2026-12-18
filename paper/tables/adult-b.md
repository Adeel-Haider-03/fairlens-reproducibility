# Adult Census · Experiment B

[Four-dataset overview](experiment-b.md) · [Split figure](../figures/adult-b-splits.png) · [All 80 endpoints by split](adult-b-endpoints.tsv) · [Estimates and campaign receipts](adult-b-376496fb603676b9.json)

The same training seed (1000) and prediction seed (3000) apply to ten partitions of each dataset. Each difference compares systems on the same split. Means give each available pair equal weight. Brackets give pointwise 95% percentile intervals from 10,000 paired split draws (PCG64, seed 4000). They describe variation under this partition procedure on the available dataset. Test sets overlap. The shared s0/m0 run also appears in Experiment A.

Estimates are percentage points, left minus right. Higher balanced accuracy (BA) and a smaller equalized-odds gap (EO gap) favor the left system. **Joint** counts splits on which the gap narrowed and BA fell by at most 2 points or rose. **Recall loss** counts splits on which either group's recall fell by more than 2 points. The events can overlap. Frequencies are descriptive.

B and RW denote baseline and reweighted training. LR is logistic regression and RF is random forest. ADB is adversarial debiasing and NN its neural-network control. RRS and URS use reweighted and uniform training draws at sampler seed 5000. EG is the Exponentiated Gradient reduction. CEO is calibrated equalized odds and TO is threshold optimization. Parentheses identify the fitted parent.

A dagger (†) marks an estimate conditional on the available pairs or completed runs. A dash denotes an unavailable value. Failure of a raw model remains visible even when a policy uses its fallback.

## Main comparisons

| Comparison | Pairs | BA | EO gap | Joint | Recall loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| C1 · RW-LR − B-LR | 10/10 | −0.34 [−0.47, −0.22] | −1.58 [−6.69, +3.09] | 4/10 | 4/10 |
| C1 · RW-RF − B-RF | 10/10 | +0.05 [−0.08, +0.19] | −0.11 [−0.71, +0.42] | 5/10 | 0/10 |
| C1 · RW-XGBoost − B-XGBoost | 10/10 | +0.04 [−0.15, +0.21] | −1.46 [−5.16, +2.20] | 4/10 | 1/10 |
| C1 · RW-LightGBM − B-LightGBM | 10/10 | −0.36 [−0.45, −0.27] | −0.76 [−3.85, +2.26] | 4/10 | 3/10 |
| C1 · RW-TabNet − B-TabNet | 10/10 | −0.46 [−1.97, +1.03] | −4.21 [−8.14, −0.02] | 5/10 | 5/10 |
| C2 · ADB − NN | 10/10 | −0.53 [−0.80, −0.26] | −2.68 [−4.78, −0.53] | 7/10 | 4/10 |
| C3 · RRS-ADB − URS-ADB | 10/10 | +1.94 [+0.61, +3.25] | −11.43 [−17.55, −4.63] | 8/10 | 8/10 |
| C3 · RRS-ADB − ADB | 10/10 | −1.10 [−1.60, −0.61] | +5.99 [+2.27, +10.41] | 2/10 | 8/10 |
| C3 · URS-ADB − ADB | 10/10 | −3.05 [−4.26, −1.84] | +17.41 [+12.78, +22.28] | 0/10 | 9/10 |
| C4 · EG-LR − B-LR | 10/10 | −0.27 [−0.38, −0.16] | −3.09 [−5.71, −0.41] | 8/10 | 0/10 |
| C4 · EG-LR − RW-LR | 10/10 | +0.07 [−0.10, +0.23] | −1.50 [−4.63, +2.33] | 8/10 | 9/10 |
| C4 · EG-RF − B-RF | 10/10 | −0.27 [−0.41, −0.13] | +0.37 [−0.18, +0.95] | 5/10 | 5/10 |
| C4 · EG-RF − RW-RF | 10/10 | −0.32 [−0.45, −0.20] | +0.48 [−0.29, +1.26] | 3/10 | 6/10 |
| C5 · CEO(B-LR) − B-LR | 10/10 | −1.36 [−1.47, −1.24] | +33.55 [+31.02, +36.02] | 0/10 | 10/10 |
| C5 · TO(B-LR) − B-LR | 10/10 | −0.15 [−0.55, +0.18] | −3.76 [−7.10, −0.65] | 8/10 | 2/10 |
| C5 · CEO(RW-LR) − RW-LR | 10/10 | −1.39 [−1.49, −1.28] | +23.59 [+18.79, +28.10] | 0/10 | 10/10 |
| C5 · TO(RW-LR) − RW-LR | 10/10 | +0.30 [−0.29, +0.84] | −2.65 [−5.16, +0.57] | 9/10 | 7/10 |
| C5 · CEO(B-RF) − B-RF | 10/10 | −1.34 [−1.43, −1.27] | +31.50 [+29.21, +33.34] | 0/10 | 10/10 |
| C5 · TO(B-RF) − B-RF | 10/10 | −2.36 [−2.74, −2.04] | −1.94 [−3.66, −0.49] | 2/10 | 10/10 |
| C5 · CEO(RW-RF) − RW-RF | 10/10 | −1.37 [−1.47, −1.30] | +31.71 [+28.84, +33.87] | 0/10 | 10/10 |
| C5 · TO(RW-RF) − RW-RF | 10/10 | −2.16 [−2.79, −1.66] | −2.32 [−4.36, −0.43] | 6/10 | 10/10 |
| C5 · CEO(NN) − NN | 10/10 | −1.34 [−1.44, −1.25] | +32.76 [+30.88, +34.78] | 0/10 | 10/10 |
| C5 · TO(NN) − NN | 10/10 | −1.47 [−2.13, −0.86] | −2.49 [−5.23, +0.61] | 5/10 | 8/10 |
| C5 · CEO(ADB) − ADB | 10/10 | −1.44 [−1.55, −1.35] | +31.57 [+28.16, +35.14] | 0/10 | 10/10 |
| C5 · TO(ADB) − ADB | 10/10 | −1.17 [−2.18, −0.09] | +0.02 [−2.33, +2.59] | 2/10 | 7/10 |
| C6 · CEO(B-LR) − TO(B-LR) | 10/10 | −1.21 [−1.60, −0.77] | +37.32 [+34.07, +40.23] | 0/10 | 10/10 |
| C6 · CEO(RW-LR) − TO(RW-LR) | 10/10 | −1.69 [−2.27, −1.06] | +26.24 [+22.59, +29.56] | 0/10 | 10/10 |
| C6 · CEO(B-RF) − TO(B-RF) | 10/10 | +1.02 [+0.71, +1.40] | +33.44 [+30.13, +36.38] | 0/10 | 10/10 |
| C6 · CEO(RW-RF) − TO(RW-RF) | 10/10 | +0.79 [+0.28, +1.43] | +34.03 [+31.11, +36.66] | 0/10 | 10/10 |
| C6 · CEO(NN) − TO(NN) | 10/10 | +0.13 [−0.47, +0.78] | +35.25 [+32.54, +38.13] | 0/10 | 10/10 |
| C6 · CEO(ADB) − TO(ADB) | 10/10 | −0.28 [−1.31, +0.69] | +31.55 [+28.75, +34.93] | 0/10 | 10/10 |
| C7 · Guard[0] − CEO(ADB) | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0/10 | 0/10 |
| C7 · Guard[0] − RW-RF | 10/10 | −1.82 [−2.20, −1.51] | +30.89 [+28.01, +34.00] | 0/10 | 10/10 |
| C7 · Guard[25] − CEO(ADB) | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0/10 | 0/10 |
| C7 · Guard[25] − RW-RF | 10/10 | −1.82 [−2.20, −1.51] | +30.89 [+28.01, +34.00] | 0/10 | 10/10 |
| C7 · Guard[50] − CEO(ADB) | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0/10 | 0/10 |
| C7 · Guard[50] − RW-RF | 10/10 | −1.82 [−2.20, −1.51] | +30.89 [+28.01, +34.00] | 0/10 | 10/10 |
| C7 · Guard[100] − CEO(ADB) | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0/10 | 0/10 |
| C7 · Guard[100] − RW-RF | 10/10 | −1.82 [−2.20, −1.51] | +30.89 [+28.01, +34.00] | 0/10 | 10/10 |

## Sensitivity comparisons

| Comparison | Pairs | BA | EO gap |
| --- | ---: | ---: | ---: |
| S1 · Guard-LR[0] − Guard[0] | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| S1 · Guard-LR[25] − Guard[25] | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| S1 · Guard-LR[50] − Guard[50] | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| S1 · Guard-LR[100] − Guard[100] | 10/10 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| S2 · Legacy adaptive CEO − CEO(ADB) | 10/10 | +0.17 [−0.85, +1.13] | −30.77 [−33.73, −27.74] |

## Validation decisions

Guard[t] uses CEO(ADB) with the RW-RF fallback. Guard-LR[t] changes only the fallback to RW-LR. The threshold t specifies minimum validation rows per group. Zero disables that support test. The legacy adaptive policy clips scores, evaluates three CEO costs and can fall back to RW-RF. A deterioration means lower test BA or a wider test EO gap than the fallback on an accepted split. Fallback failures use selected fallbacks as their denominator. Thresholds reuse splits.

| Policy | Accepted | Fallback | Worse on acceptance | Failed fallback | Support ruled out acceptance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Guard[0] | 10/10 | 0/10 | 10/10 | — | 0/10 |
| Guard[25] | 10/10 | 0/10 | 10/10 | — | 0/10 |
| Guard[50] | 10/10 | 0/10 | 10/10 | — | 0/10 |
| Guard[100] | 10/10 | 0/10 | 10/10 | — | 0/10 |
| Guard-LR[0] | 10/10 | 0/10 | 10/10 | — | 0/10 |
| Guard-LR[25] | 10/10 | 0/10 | 10/10 | — | 0/10 |
| Guard-LR[50] | 10/10 | 0/10 | 10/10 | — | 0/10 |
| Guard-LR[100] | 10/10 | 0/10 | 10/10 | — | 0/10 |
| Legacy adaptive CEO | 10/10 | 0/10 | 9/10 | — | 0/10 |

Legacy candidate fits can return invalid mixing rates under the historical comparison rule. The three rows count candidates separately. The S2 contrast measures the entire adaptive policy.

| Cost | Completed | Invalid rates | Selected | Selected with invalid rates |
| --- | ---: | ---: | ---: | ---: |
| FNR | 10 | 0 | 10 | 0 |
| FPR | 10 | 0 | 0 | 0 |
| Weighted | 10 | 0 | 0 | 0 |

## Individual systems and failed attempts

Means and intervals here are percentages over each system's own completed splits. They use a single-system bootstrap. The paired comparison above can have fewer splits. Blocked predictions are separate from the failed fits that caused them. Each fitted system has ten planned fits. Policies copy a selected output. Constant and near-constant counts use completed outputs.

| System | Runs | Failed fits | Blocked predictions | BA | EO gap | Constant | Near constant |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ADB | 10/10 | 0/10 | 0 | 77.48 [77.04, 77.88] | 4.50 [3.23, 5.55] | 0/10 | 0/10 |
| B-LR | 10/10 | 0/10 | 0 | 76.56 [76.26, 76.86] | 8.14 [5.66, 10.91] | 0/10 | 0/10 |
| B-LightGBM | 10/10 | 0/10 | 0 | 79.93 [79.65, 80.20] | 6.16 [4.75, 7.80] | 0/10 | 0/10 |
| B-RF | 10/10 | 0/10 | 0 | 77.80 [77.63, 77.98] | 5.30 [4.27, 6.48] | 0/10 | 0/10 |
| B-TabNet | 10/10 | 0/10 | 0 | 75.88 [74.78, 76.75] | 9.30 [6.86, 11.65] | 0/10 | 0/10 |
| B-XGBoost | 10/10 | 0/10 | 0 | 79.73 [79.45, 80.02] | 6.49 [4.70, 8.41] | 0/10 | 0/10 |
| CEO(ADB) | 10/10 | 0/10 | 0 | 76.04 [75.61, 76.40] | 36.08 [33.02, 39.15] | 0/10 | 0/10 |
| CEO(B-LR) | 10/10 | 0/10 | 0 | 75.20 [74.95, 75.46] | 41.69 [38.89, 44.18] | 0/10 | 0/10 |
| CEO(B-RF) | 10/10 | 0/10 | 0 | 76.46 [76.27, 76.65] | 36.80 [34.21, 39.06] | 0/10 | 0/10 |
| CEO(NN) | 10/10 | 0/10 | 0 | 76.67 [76.33, 76.98] | 39.94 [37.87, 42.08] | 0/10 | 0/10 |
| CEO(RW-LR) | 10/10 | 0/10 | 0 | 74.83 [74.54, 75.11] | 30.14 [27.21, 32.75] | 0/10 | 0/10 |
| CEO(RW-RF) | 10/10 | 0/10 | 0 | 76.48 [76.28, 76.69] | 36.89 [33.95, 39.30] | 0/10 | 0/10 |
| EG-LR | 10/10 | 0/10 | 0 | 76.29 [75.96, 76.64] | 5.05 [3.04, 7.22] | 0/10 | 0/10 |
| EG-RF | 10/10 | 0/10 | 0 | 77.53 [77.31, 77.77] | 5.67 [4.70, 6.72] | 0/10 | 0/10 |
| Guard-LR[0] | 10/10 | — | 0 | 76.04 [75.61, 76.40] | 36.08 [33.02, 39.15] | 0/10 | 0/10 |
| Guard-LR[100] | 10/10 | — | 0 | 76.04 [75.61, 76.40] | 36.08 [33.02, 39.15] | 0/10 | 0/10 |
| Guard-LR[25] | 10/10 | — | 0 | 76.04 [75.61, 76.40] | 36.08 [33.02, 39.15] | 0/10 | 0/10 |
| Guard-LR[50] | 10/10 | — | 0 | 76.04 [75.61, 76.40] | 36.08 [33.02, 39.15] | 0/10 | 0/10 |
| Guard[0] | 10/10 | — | 0 | 76.04 [75.61, 76.40] | 36.08 [33.02, 39.15] | 0/10 | 0/10 |
| Guard[100] | 10/10 | — | 0 | 76.04 [75.61, 76.40] | 36.08 [33.02, 39.15] | 0/10 | 0/10 |
| Guard[25] | 10/10 | — | 0 | 76.04 [75.61, 76.40] | 36.08 [33.02, 39.15] | 0/10 | 0/10 |
| Guard[50] | 10/10 | — | 0 | 76.04 [75.61, 76.40] | 36.08 [33.02, 39.15] | 0/10 | 0/10 |
| Legacy adaptive CEO | 10/10 | — | 0 | 76.21 [75.29, 77.03] | 5.30 [3.28, 7.99] | 0/10 | 0/10 |
| NN | 10/10 | 0/10 | 0 | 78.01 [77.68, 78.33] | 7.18 [5.45, 8.88] | 0/10 | 0/10 |
| RRS-ADB | 10/10 | 0/10 | 0 | 76.38 [75.60, 77.10] | 10.49 [6.70, 15.11] | 0/10 | 0/10 |
| RW-LR | 10/10 | 0/10 | 0 | 76.22 [75.91, 76.54] | 6.55 [4.15, 8.84] | 0/10 | 0/10 |
| RW-LightGBM | 10/10 | 0/10 | 0 | 79.58 [79.26, 79.86] | 5.39 [3.70, 7.16] | 0/10 | 0/10 |
| RW-RF | 10/10 | 0/10 | 0 | 77.86 [77.71, 78.04] | 5.18 [4.09, 6.51] | 0/10 | 0/10 |
| RW-TabNet | 10/10 | 0/10 | 0 | 75.42 [74.09, 76.64] | 5.09 [3.13, 7.11] | 0/10 | 0/10 |
| RW-XGBoost | 10/10 | 0/10 | 0 | 79.77 [79.55, 79.99] | 5.03 [3.12, 7.07] | 0/10 | 0/10 |
| TO(ADB) | 10/10 | 0/10 | 0 | 76.32 [75.54, 77.14] | 4.53 [2.43, 6.91] | 0/10 | 0/10 |
| TO(B-LR) | 10/10 | 0/10 | 0 | 76.41 [75.89, 76.89] | 4.37 [2.48, 6.51] | 0/10 | 0/10 |
| TO(B-RF) | 10/10 | 0/10 | 0 | 75.44 [75.05, 75.82] | 3.36 [1.96, 4.99] | 0/10 | 0/10 |
| TO(NN) | 10/10 | 0/10 | 0 | 76.54 [75.96, 77.11] | 4.69 [2.72, 7.20] | 0/10 | 0/10 |
| TO(RW-LR) | 10/10 | 0/10 | 0 | 76.52 [75.91, 77.07] | 3.90 [2.07, 5.98] | 0/10 | 0/10 |
| TO(RW-RF) | 10/10 | 0/10 | 0 | 75.70 [75.02, 76.26] | 2.86 [1.51, 4.57] | 0/10 | 0/10 |
| URS-ADB | 10/10 | 0/10 | 0 | 74.44 [73.34, 75.52] | 21.92 [17.85, 25.90] | 0/10 | 0/10 |

## All split differences

Columns s0–s9 correspond to split seeds 2000–2009. Values are percentage points.

<details><summary>Balanced accuracy · 44 comparisons</summary>

| Comparison | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | s9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 · RW-LR − B-LR | −0.23 | −0.44 | −0.33 | −0.50 | −0.12 | −0.25 | −0.51 | −0.04 | −0.75 | −0.26 |
| C1 · RW-RF − B-RF | −0.26 | +0.27 | −0.14 | −0.04 | +0.28 | +0.02 | +0.35 | +0.21 | −0.24 | +0.10 |
| C1 · RW-XGBoost − B-XGBoost | +0.45 | +0.17 | +0.07 | −0.24 | +0.14 | +0.17 | +0.26 | +0.22 | −0.54 | −0.34 |
| C1 · RW-LightGBM − B-LightGBM | −0.45 | −0.42 | −0.27 | −0.33 | −0.52 | −0.17 | −0.64 | −0.32 | −0.18 | −0.30 |
| C1 · RW-TabNet − B-TabNet | +3.70 | +1.90 | +0.92 | −2.66 | −2.26 | −0.26 | −4.58 | −0.56 | −2.62 | +1.80 |
| C2 · ADB − NN | −0.92 | −0.76 | −0.38 | −0.08 | −0.42 | −1.16 | −1.20 | +0.15 | −0.29 | −0.18 |
| C3 · RRS-ADB − URS-ADB | +4.64 | +0.48 | +1.68 | +5.04 | +4.04 | −1.24 | +0.42 | −0.40 | +0.76 | +4.00 |
| C3 · RRS-ADB − ADB | −1.09 | −0.06 | −0.05 | −0.04 | −1.09 | −2.54 | −1.47 | −1.12 | −2.17 | −1.41 |
| C3 · URS-ADB − ADB | −5.73 | −0.54 | −1.73 | −5.08 | −5.14 | −1.30 | −1.90 | −0.72 | −2.93 | −5.41 |
| C4 · EG-LR − B-LR | −0.60 | −0.27 | −0.28 | −0.23 | −0.12 | −0.34 | −0.18 | −0.41 | −0.38 | +0.10 |
| C4 · EG-LR − RW-LR | −0.37 | +0.16 | +0.05 | +0.27 | −0.00433 | −0.08 | +0.33 | −0.37 | +0.38 | +0.35 |
| C4 · EG-RF − B-RF | −0.31 | +0.18 | −0.74 | −0.14 | −0.15 | −0.44 | −0.17 | −0.36 | −0.36 | −0.19 |
| C4 · EG-RF − RW-RF | −0.05 | −0.10 | −0.60 | −0.11 | −0.43 | −0.46 | −0.52 | −0.56 | −0.11 | −0.29 |
| C5 · CEO(B-LR) − B-LR | −1.15 | −1.51 | −1.20 | −1.46 | −1.35 | −1.01 | −1.41 | −1.27 | −1.58 | −1.65 |
| C5 · TO(B-LR) − B-LR | +0.32 | +0.30 | −1.31 | +0.55 | −0.00411 | −0.15 | +0.16 | −1.19 | −0.10 | −0.07 |
| C5 · CEO(RW-LR) − RW-LR | −1.28 | −1.40 | −1.23 | −1.51 | −1.50 | −1.00 | −1.49 | −1.36 | −1.58 | −1.58 |
| C5 · TO(RW-LR) − RW-LR | +1.39 | +0.65 | −0.93 | +0.90 | +1.20 | −0.02 | +1.23 | −1.44 | −0.27 | +0.29 |
| C5 · CEO(B-RF) − B-RF | −1.33 | −1.23 | −1.25 | −1.36 | −1.37 | −1.14 | −1.44 | −1.31 | −1.64 | −1.40 |
| C5 · TO(B-RF) − B-RF | −3.80 | −2.24 | −2.63 | −1.50 | −2.32 | −1.81 | −2.37 | −2.19 | −2.53 | −2.25 |
| C5 · CEO(RW-RF) − RW-RF | −1.26 | −1.24 | −1.25 | −1.35 | −1.42 | −1.22 | −1.49 | −1.40 | −1.72 | −1.40 |
| C5 · TO(RW-RF) − RW-RF | −4.44 | −1.90 | −1.59 | −1.61 | −0.89 | −2.25 | −1.99 | −2.86 | −2.42 | −1.69 |
| C5 · CEO(NN) − NN | −1.30 | −1.29 | −1.29 | −1.28 | −1.24 | −1.07 | −1.49 | −1.27 | −1.65 | −1.53 |
| C5 · TO(NN) − NN | −2.91 | −0.75 | −3.27 | −0.33 | −0.13 | −1.44 | −1.06 | −1.07 | −2.64 | −1.11 |
| C5 · CEO(ADB) − ADB | −1.39 | −1.44 | −1.36 | −1.31 | −1.40 | −1.22 | −1.52 | −1.31 | −1.75 | −1.72 |
| C5 · TO(ADB) − ADB | −3.36 | −2.10 | −2.42 | +0.38 | +1.13 | −0.01 | +1.13 | −0.39 | −2.74 | −3.27 |
| C6 · CEO(B-LR) − TO(B-LR) | −1.47 | −1.81 | +0.10 | −2.01 | −1.35 | −0.86 | −1.57 | −0.08 | −1.48 | −1.58 |
| C6 · CEO(RW-LR) − TO(RW-LR) | −2.67 | −2.05 | −0.30 | −2.40 | −2.70 | −0.98 | −2.72 | +0.08 | −1.31 | −1.86 |
| C6 · CEO(B-RF) − TO(B-RF) | +2.47 | +1.02 | +1.38 | +0.14 | +0.95 | +0.67 | +0.94 | +0.89 | +0.89 | +0.85 |
| C6 · CEO(RW-RF) − TO(RW-RF) | +3.18 | +0.66 | +0.34 | +0.26 | −0.53 | +1.03 | +0.50 | +1.45 | +0.70 | +0.29 |
| C6 · CEO(NN) − TO(NN) | +1.61 | −0.54 | +1.98 | −0.95 | −1.12 | +0.37 | −0.43 | −0.20 | +0.99 | −0.42 |
| C6 · CEO(ADB) − TO(ADB) | +1.97 | +0.66 | +1.06 | −1.68 | −2.54 | −1.21 | −2.65 | −0.92 | +0.99 | +1.55 |
| C7 · Guard[0] − CEO(ADB) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C7 · Guard[0] − RW-RF | −1.49 | −2.00 | −1.03 | −1.70 | −1.78 | −2.08 | −3.23 | −1.96 | −1.44 | −1.47 |
| C7 · Guard[25] − CEO(ADB) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C7 · Guard[25] − RW-RF | −1.49 | −2.00 | −1.03 | −1.70 | −1.78 | −2.08 | −3.23 | −1.96 | −1.44 | −1.47 |
| C7 · Guard[50] − CEO(ADB) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C7 · Guard[50] − RW-RF | −1.49 | −2.00 | −1.03 | −1.70 | −1.78 | −2.08 | −3.23 | −1.96 | −1.44 | −1.47 |
| C7 · Guard[100] − CEO(ADB) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C7 · Guard[100] − RW-RF | −1.49 | −2.00 | −1.03 | −1.70 | −1.78 | −2.08 | −3.23 | −1.96 | −1.44 | −1.47 |
| S1 · Guard-LR[0] − Guard[0] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S1 · Guard-LR[25] − Guard[25] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S1 · Guard-LR[50] − Guard[50] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S1 · Guard-LR[100] − Guard[100] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S2 · Legacy adaptive CEO − CEO(ADB) | −2.54 | +1.21 | +1.37 | +0.98 | +1.17 | +1.11 | +1.50 | +0.93 | −2.22 | −1.81 |

</details>

<details><summary>Equalized-odds gap · 44 comparisons</summary>

| Comparison | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | s9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 · RW-LR − B-LR | −13.64 | +0.30 | +8.38 | +0.42 | +3.47 | −10.20 | +3.66 | −15.08 | +6.97 | −0.08 |
| C1 · RW-RF − B-RF | +0.96 | +0.71 | +0.67 | +0.48 | −0.45 | −1.99 | −0.53 | −1.29 | −0.22 | +0.53 |
| C1 · RW-XGBoost − B-XGBoost | −9.92 | +0.64 | +5.39 | +1.10 | −5.21 | −8.67 | +1.44 | −9.14 | +8.19 | +1.57 |
| C1 · RW-LightGBM − B-LightGBM | −10.22 | +0.03 | +5.82 | +0.64 | −3.58 | −4.00 | +0.70 | −5.14 | +7.62 | +0.53 |
| C1 · RW-TabNet − B-TabNet | −10.94 | −7.98 | +4.42 | +0.26 | −10.05 | −11.37 | +2.06 | −11.07 | +6.63 | −4.05 |
| C2 · ADB − NN | −4.73 | −1.82 | +0.52 | −0.93 | −7.91 | −5.89 | +2.68 | −4.12 | +1.66 | −6.25 |
| C3 · RRS-ADB − URS-ADB | −23.72 | +1.20 | −12.83 | −15.90 | −25.40 | +10.20 | −11.23 | −6.37 | −8.43 | −21.77 |
| C3 · RRS-ADB − ADB | −2.74 | +7.04 | −1.09 | +3.83 | +7.82 | +21.93 | +6.73 | +2.12 | +10.90 | +3.35 |
| C3 · URS-ADB − ADB | +20.98 | +5.84 | +11.74 | +19.73 | +33.21 | +11.73 | +17.96 | +8.49 | +19.33 | +25.12 |
| C4 · EG-LR − B-LR | −4.80 | −4.40 | +4.85 | −6.64 | −2.75 | −11.05 | −0.30 | −5.35 | +2.64 | −3.06 |
| C4 · EG-LR − RW-LR | +8.84 | −4.69 | −3.53 | −7.06 | −6.22 | −0.85 | −3.96 | +9.72 | −4.33 | −2.98 |
| C4 · EG-RF − B-RF | −0.99 | +0.37 | −0.03 | +1.09 | −0.30 | −0.72 | +1.80 | +0.96 | −0.17 | +1.72 |
| C4 · EG-RF − RW-RF | −1.95 | −0.34 | −0.71 | +0.60 | +0.15 | +1.27 | +2.32 | +2.24 | +0.04 | +1.19 |
| C5 · CEO(B-LR) − B-LR | +29.63 | +36.57 | +28.23 | +35.19 | +34.26 | +26.85 | +35.65 | +31.94 | +36.92 | +40.28 |
| C5 · TO(B-LR) − B-LR | −14.40 | −2.53 | +2.22 | −2.09 | −4.69 | −10.15 | −0.67 | −5.06 | +4.52 | −4.78 |
| C5 · CEO(RW-LR) − RW-LR | +32.54 | +24.21 | +7.55 | +20.41 | +21.13 | +25.68 | +21.81 | +35.56 | +17.59 | +29.40 |
| C5 · TO(RW-LR) − RW-LR | −0.64 | −4.22 | −6.26 | −0.94 | −7.47 | −0.29 | −6.35 | +9.41 | −4.54 | −5.22 |
| C5 · CEO(B-RF) − B-RF | +32.87 | +31.48 | +23.05 | +30.07 | +31.36 | +29.17 | +34.72 | +33.80 | +32.93 | +35.57 |
| C5 · TO(B-RF) − B-RF | −8.34 | −3.93 | +1.20 | −0.83 | −1.77 | −0.47 | −3.00 | +1.05 | −1.59 | −1.71 |
| C5 · CEO(RW-RF) − RW-RF | +31.48 | +31.94 | +20.70 | +29.96 | +32.43 | +31.38 | +35.91 | +35.65 | +32.45 | +35.19 |
| C5 · TO(RW-RF) − RW-RF | −9.45 | −5.27 | −2.92 | −3.56 | −2.00 | −0.36 | −1.96 | +2.32 | +1.78 | −1.78 |
| C5 · CEO(NN) − NN | +32.87 | +31.94 | +30.06 | +31.02 | +31.02 | +27.78 | +35.42 | +31.94 | +36.18 | +39.35 |
| C5 · TO(NN) − NN | −7.97 | −3.41 | −2.22 | −1.82 | −4.03 | −9.71 | +0.03 | +1.21 | +8.13 | −5.13 |
| C5 · CEO(ADB) − ADB | +35.19 | +26.16 | +26.27 | +31.94 | +35.33 | +23.03 | +27.31 | +34.72 | +32.00 | +43.77 |
| C5 · TO(ADB) − ADB | −4.11 | −3.62 | −3.07 | +0.82 | +6.34 | −3.51 | −3.64 | +5.42 | +5.10 | +0.49 |
| C6 · CEO(B-LR) − TO(B-LR) | +44.03 | +39.10 | +26.02 | +37.28 | +38.95 | +37.01 | +36.32 | +37.00 | +32.40 | +45.06 |
| C6 · CEO(RW-LR) − TO(RW-LR) | +33.17 | +28.42 | +13.81 | +21.35 | +28.60 | +25.97 | +28.16 | +26.15 | +22.13 | +34.62 |
| C6 · CEO(B-RF) − TO(B-RF) | +41.21 | +35.41 | +21.85 | +30.90 | +33.13 | +29.63 | +37.72 | +32.75 | +34.51 | +37.29 |
| C6 · CEO(RW-RF) − TO(RW-RF) | +40.93 | +37.21 | +23.62 | +33.52 | +34.43 | +31.74 | +37.87 | +33.33 | +30.67 | +36.97 |
| C6 · CEO(NN) − TO(NN) | +40.84 | +35.35 | +32.28 | +32.84 | +35.05 | +37.48 | +35.39 | +30.73 | +28.06 | +44.48 |
| C6 · CEO(ADB) − TO(ADB) | +39.29 | +29.78 | +29.34 | +31.13 | +28.99 | +26.54 | +30.94 | +29.30 | +26.89 | +43.28 |
| C7 · Guard[0] − CEO(ADB) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C7 · Guard[0] − RW-RF | +31.23 | +25.21 | +25.14 | +32.01 | +33.04 | +24.37 | +29.05 | +34.26 | +33.05 | +41.53 |
| C7 · Guard[25] − CEO(ADB) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C7 · Guard[25] − RW-RF | +31.23 | +25.21 | +25.14 | +32.01 | +33.04 | +24.37 | +29.05 | +34.26 | +33.05 | +41.53 |
| C7 · Guard[50] − CEO(ADB) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C7 · Guard[50] − RW-RF | +31.23 | +25.21 | +25.14 | +32.01 | +33.04 | +24.37 | +29.05 | +34.26 | +33.05 | +41.53 |
| C7 · Guard[100] − CEO(ADB) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| C7 · Guard[100] − RW-RF | +31.23 | +25.21 | +25.14 | +32.01 | +33.04 | +24.37 | +29.05 | +34.26 | +33.05 | +41.53 |
| S1 · Guard-LR[0] − Guard[0] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S1 · Guard-LR[25] − Guard[25] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S1 · Guard-LR[50] − Guard[50] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S1 · Guard-LR[100] − Guard[100] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| S2 · Legacy adaptive CEO − CEO(ADB) | −37.76 | −31.25 | −26.73 | −32.75 | −30.09 | −26.27 | −27.77 | −35.71 | −22.00 | −37.38 |

</details>

## Reading the endpoint file

The [tab-separated file](adult-b-endpoints.tsv) contains one row per system or comparison and endpoint. Rates and differences use the original scale. Counts stay in observations. The estimate uses all completed splits for that system or pair. Descriptives use metric-valid values. Empty cells denote missing values. Unavailable splits identify failed or blocked runs. Undefined reasons follow the left and right arm order.

A draw containing an undefined metric is invalid. Only valid-only bounds can be shown when some draws are invalid. Log-DI requires positive selection rates in every completed block. The evidence lists zero-rate cases, source attempts and the score semantics for each split. EG scores are probabilities of decisions, so outcome Brier scores are undefined.

## Reproduction

Run from the project root in the reference environment on laptop A. The first command rechecks the campaign attempts before reusing a matching estimate. Add `--recompute` for fresh split draws. The second command rebuilds the split figures.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_b
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_b
```
