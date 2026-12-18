# Taiwan Credit · Experiment A paired differences

[F1 overview](experiment-a-f1.md) · [Full figure](../figures/taiwan-a-f1.png) · [All matched seed values](experiment-a-f1.tsv) · [Evidence and exclusions](taiwan-a-f1-3612d20fb4be1640.json)

Experiment A varies training seeds 1000–1029 on split s0. Prediction seed 3000 and the original guard decisions stay fixed. Resampling methods share sampler seed 5000. Each difference subtracts the second system from the first on the same training seed. The units are percentage points. Positive balanced accuracy (BA) differences and negative equalized-odds gap differences favor the first system. The gap is the larger absolute group difference in true-positive or false-positive rates.

Both views use the same paired mean. **Fixed test** resamples training-seed pairs on the original test rows. **Combined** also resamples the test set within group and outcome, applying the same draw to every system and seed in a replicate. Adult Census uses whole duplicate blocks. The original fits and validation choices remain fixed in each draw. Neither view varies the training sample or partition. Both use 10,000 draws and pointwise 95% percentile intervals (PCG64, seed 4000).

The test set contains 6,000 rows in 6,000 sampling units. Group 0 has 752 adverse and 2,870 favorable outcomes. Group 1 has 575 adverse and 1,803 favorable outcomes.

**Fixed** marks a single conditional difference from two verified training-seed-invariant logistic paths at prediction seed 3000. **Forced** marks a zero difference when validation support requires the guard to copy the comparator. In both cases the combined column still shows test resampling. A point interval on any other row records zero spread in the sampled values. Identical observations alone do not prove invariance.

B and RW indicate baseline and reweighted training, LR logistic regression and RF random forest. NN is the neural control and ADB adversarial debiasing. RRS and URS use weighted and uniform resampling. EG is Exponentiated Gradient, CEO calibrated equalized odds and TO threshold optimization. Parentheses identify the fitted parent. Guard thresholds specify the minimum validation count per group.

All 39 comparisons have 30 matched seeds.

![Taiwan Credit paired training-seed distributions and pointwise intervals](../figures/taiwan-a-f1.png)

## Means and intervals by comparison

Each row links to the original comparison, including its marginal results and secondary endpoints. The two interval columns for each metric refer to its mean. A dash indicates an unavailable result.

### C1 · Reweighing versus baseline training

| Comparison | Pairs | BA | Fixed test | Combined | EO gap | Fixed test | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [RW-LR − B-LR](taiwan-a-c1-lr.md) | 30/30 | −0.37 | Fixed | [−0.83, +0.10] | −2.38 | Fixed | [−7.19, +4.96] |
| [RW-RF − B-RF](taiwan-a-c1-rf.md) | 30/30 | +0.03 | [−0.10, +0.15] | [−0.18, +0.24] | −0.33 | [−0.69, +0.01] | [−1.01, +0.52] |
| [RW-XGBoost − B-XGBoost](taiwan-a-c1-xgboost.md) | 30/30 | −0.70 | [−0.70, −0.70] | [−1.57, +0.17] | +1.03 | [+1.03, +1.03] | [−3.26, +4.25] |
| [RW-LightGBM − B-LightGBM](taiwan-a-c1-lightgbm.md) | 30/30 | +0.39 | [+0.39, +0.39] | [−0.11, +0.89] | −0.33 | [−0.33, −0.33] | [−2.83, +2.69] |
| [RW-TabNet − B-TabNet](taiwan-a-c1-tabnet.md) | 30/30 | +0.01 | [−0.36, +0.37] | [−0.39, +0.40] | −0.03 | [−0.35, +0.37] | [−1.12, +1.22] |

### C2 · Adversarial debiasing versus the neural control

| Comparison | Pairs | BA | Fixed test | Combined | EO gap | Fixed test | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [ADB − NN](taiwan-a-c2.md) | 30/30 | −0.08 | [−0.18, +0.02] | [−0.26, +0.08] | +2.72 | [+1.45, +4.15] | [−0.07, +4.20] |

### C3 · Resampling for adversarial debiasing

| Comparison | Pairs | BA | Fixed test | Combined | EO gap | Fixed test | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [RRS-ADB − URS-ADB](taiwan-a-c3-rrs-urs.md) | 30/30 | +0.04 | [−0.31, +0.37] | [−0.52, +0.60] | −0.60 | [−2.09, +0.68] | [−3.62, +2.41] |
| [RRS-ADB − ADB](taiwan-a-c3-rrs-adb.md) | 30/30 | −0.51 | [−0.82, −0.19] | [−1.00, −0.04] | −1.02 | [−2.58, +0.42] | [−3.52, +1.67] |
| [URS-ADB − ADB](taiwan-a-c3-urs-adb.md) | 30/30 | −0.55 | [−0.91, −0.20] | [−1.08, −0.03] | −0.42 | [−2.01, +1.04] | [−2.34, +1.44] |

### C4 · Exponentiated Gradient versus its model family

| Comparison | Pairs | BA | Fixed test | Combined | EO gap | Fixed test | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [EG-LR − B-LR](taiwan-a-c4-eg-lr-b.md) | 30/30 | −0.14 | Fixed | [−0.43, +0.14] | −2.23 | Fixed | [−3.32, +1.03] |
| [EG-LR − RW-LR](taiwan-a-c4-eg-lr-rw.md) | 30/30 | +0.23 | Fixed | [−0.15, +0.61] | +0.15 | Fixed | [−4.47, +4.79] |
| [EG-RF − B-RF](taiwan-a-c4-eg-rf-b.md) | 30/30 | +0.38 | [+0.29, +0.47] | [+0.22, +0.56] | −0.11 | [−0.43, +0.19] | [−0.63, +0.50] |
| [EG-RF − RW-RF](taiwan-a-c4-eg-rf-rw.md) | 30/30 | +0.35 | [+0.25, +0.46] | [+0.15, +0.56] | +0.22 | [−0.08, +0.52] | [−0.50, +0.92] |

### C5 · Postprocessors versus their own parents

| Comparison | Pairs | BA | Fixed test | Combined | EO gap | Fixed test | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [CEO(B-LR) − B-LR](taiwan-a-c5-ceo-b-lr.md) | 30/30 | −2.99 | Fixed | [−3.67, −2.35] | +11.70 | Fixed | [+9.18, +13.83] |
| [TO(B-LR) − B-LR](taiwan-a-c5-to-b-lr.md) | 30/30 | +4.94 | Fixed | [+3.95, +5.96] | −2.66 | Fixed | [−7.00, +5.02] |
| [CEO(RW-LR) − RW-LR](taiwan-a-c5-ceo-rw-lr.md) | 30/30 | −2.09 | Fixed | [−2.65, −1.55] | +4.32 | Fixed | [−4.44, +8.91] |
| [TO(RW-LR) − RW-LR](taiwan-a-c5-to-rw-lr.md) | 30/30 | +5.26 | Fixed | [+4.23, +6.30] | −0.63 | Fixed | [−3.41, +3.26] |
| [CEO(B-RF) − B-RF](taiwan-a-c5-ceo-b-rf.md) | 30/30 | −3.23 | [−3.29, −3.17] | [−3.91, −2.56] | +13.68 | [+13.46, +13.90] | [+8.60, +15.53] |
| [TO(B-RF) − B-RF](taiwan-a-c5-to-b-rf.md) | 30/30 | −0.51 | [−0.87, −0.12] | [−0.95, −0.07] | −1.05 | [−1.50, −0.53] | [−3.53, +3.04] |
| [CEO(RW-RF) − RW-RF](taiwan-a-c5-ceo-rw-rf.md) | 30/30 | −3.16 | [−3.24, −3.09] | [−3.85, −2.50] | +13.36 | [+13.06, +13.66] | [+7.59, +15.21] |
| [TO(RW-RF) − RW-RF](taiwan-a-c5-to-rw-rf.md) | 30/30 | +0.05 | [−0.31, +0.41] | [−0.37, +0.48] | −0.74 | [−1.18, −0.29] | [−3.04, +2.81] |
| [CEO(NN) − NN](taiwan-a-c5-ceo-nn.md) | 30/30 | −3.24 | [−3.34, −3.14] | [−3.94, −2.58] | +13.12 | [+12.67, +13.57] | [+5.63, +15.05] |
| [TO(NN) − NN](taiwan-a-c5-to-nn.md) | 30/30 | −0.55 | [−1.08, −0.06] | [−1.14, −0.01] | +0.48 | [+0.17, +0.80] | [−2.83, +2.73] |
| [CEO(ADB) − ADB](taiwan-a-c5-ceo-adb.md) | 30/30 | −2.85 | [−3.27, −2.40] | [−3.55, −2.20] | +10.61 | [+8.44, +12.58] | [+4.92, +13.33] |
| [TO(ADB) − ADB](taiwan-a-c5-to-adb.md) | 30/30 | −0.48 | [−0.99, +0.05] | [−1.03, +0.09] | −2.23 | [−3.64, −0.99] | [−4.30, +0.71] |

### C6 · CEO versus TO on the same parent

| Comparison | Pairs | BA | Fixed test | Combined | EO gap | Fixed test | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [CEO(B-LR) − TO(B-LR)](taiwan-a-c6-b-lr.md) | 30/30 | −7.93 | Fixed | [−9.06, −6.84] | +14.36 | Fixed | [+5.73, +18.40] |
| [CEO(RW-LR) − TO(RW-LR)](taiwan-a-c6-rw-lr.md) | 30/30 | −7.35 | Fixed | [−8.51, −6.26] | +4.95 | Fixed | [−3.40, +8.54] |
| [CEO(B-RF) − TO(B-RF)](taiwan-a-c6-b-rf.md) | 30/30 | −2.72 | [−3.08, −2.37] | [−3.52, −1.95] | +14.72 | [+14.18, +15.22] | [+5.80, +17.75] |
| [CEO(RW-RF) − TO(RW-RF)](taiwan-a-c6-rw-rf.md) | 30/30 | −3.22 | [−3.59, −2.84] | [−4.01, −2.44] | +14.10 | [+13.50, +14.68] | [+5.05, +17.11] |
| [CEO(NN) − TO(NN)](taiwan-a-c6-nn.md) | 30/30 | −2.70 | [−3.15, −2.20] | [−3.53, −1.86] | +12.64 | [+11.99, +13.30] | [+3.35, +16.63] |
| [CEO(ADB) − TO(ADB)](taiwan-a-c6-adb.md) | 30/30 | −2.38 | [−3.04, −1.66] | [−3.26, −1.51] | +12.84 | [+10.70, +15.02] | [+5.05, +16.65] |

### C7 · Validation guard versus the raw candidate and fallback

| Comparison | Pairs | BA | Fixed test | Combined | EO gap | Fixed test | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Guard[0] − CEO(ADB)](taiwan-a-c7-guard-0-ceo.md) | 30/30 | 0.00 | [0.00, 0.00] | [0.00, 0.00] | 0.00 | [0.00, 0.00] | [0.00, 0.00] |
| [Guard[0] − RW-RF](taiwan-a-c7-guard-0-rw-rf.md) | 30/30 | −3.13 | [−3.57, −2.65] | [−4.08, −2.16] | +12.51 | [+10.38, +14.64] | [+7.64, +15.25] |
| [Guard[25] − CEO(ADB)](taiwan-a-c7-guard-25-ceo.md) | 30/30 | 0.00 | [0.00, 0.00] | [0.00, 0.00] | 0.00 | [0.00, 0.00] | [0.00, 0.00] |
| [Guard[25] − RW-RF](taiwan-a-c7-guard-25-rw-rf.md) | 30/30 | −3.13 | [−3.57, −2.65] | [−4.08, −2.16] | +12.51 | [+10.38, +14.64] | [+7.64, +15.25] |
| [Guard[50] − CEO(ADB)](taiwan-a-c7-guard-50-ceo.md) | 30/30 | 0.00 | [0.00, 0.00] | [0.00, 0.00] | 0.00 | [0.00, 0.00] | [0.00, 0.00] |
| [Guard[50] − RW-RF](taiwan-a-c7-guard-50-rw-rf.md) | 30/30 | −3.13 | [−3.57, −2.65] | [−4.08, −2.16] | +12.51 | [+10.38, +14.64] | [+7.64, +15.25] |
| [Guard[100] − CEO(ADB)](taiwan-a-c7-guard-100-ceo.md) | 30/30 | 0.00 | [0.00, 0.00] | [0.00, 0.00] | 0.00 | [0.00, 0.00] | [0.00, 0.00] |
| [Guard[100] − RW-RF](taiwan-a-c7-guard-100-rw-rf.md) | 30/30 | −3.13 | [−3.57, −2.65] | [−4.08, −2.16] | +12.51 | [+10.38, +14.64] | [+7.64, +15.25] |

## Reproduction

Use the reference environment with the saved campaign, linked A main comparisons and reliability reports, and Experiment B results. The first command replays the co-primary intervals and checks them against the linked evidence. The second redraws the four figures from the verified F1 reports.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_a_f1
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_f1
```
