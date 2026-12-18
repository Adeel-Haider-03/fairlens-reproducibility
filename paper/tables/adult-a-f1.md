# Adult Census · Experiment A paired differences

[F1 overview](experiment-a-f1.md) · [Full figure](../figures/adult-a-f1.png) · [All matched seed values](experiment-a-f1.tsv) · [Evidence and exclusions](adult-a-f1-226f5a28cba0fd53.json)

Experiment A varies training seeds 1000–1029 on split s0. Prediction seed 3000 and the original guard decisions stay fixed. Resampling methods share sampler seed 5000. Each difference subtracts the second system from the first on the same training seed. The units are percentage points. Positive balanced accuracy (BA) differences and negative equalized-odds gap differences favor the first system. The gap is the larger absolute group difference in true-positive or false-positive rates.

Both views use the same paired mean. **Fixed test** resamples training-seed pairs on the original test rows. **Combined** also resamples the test set within group and outcome, applying the same draw to every system and seed in a replicate. Adult Census uses whole duplicate blocks. The original fits and validation choices remain fixed in each draw. Neither view varies the training sample or partition. Both use 10,000 draws and pointwise 95% percentile intervals (PCG64, seed 4000).

The test set contains 9,769 rows in 9,758 sampling units. Group 0 has 1,200 adverse and 216 favorable outcomes. Group 1 has 6,231 adverse and 2,122 favorable outcomes.

**Fixed** marks a single conditional difference from two verified training-seed-invariant logistic paths at prediction seed 3000. **Forced** marks a zero difference when validation support requires the guard to copy the comparator. In both cases the combined column still shows test resampling. A point interval on any other row records zero spread in the sampled values. Identical observations alone do not prove invariance.

B and RW indicate baseline and reweighted training, LR logistic regression and RF random forest. NN is the neural control and ADB adversarial debiasing. RRS and URS use weighted and uniform resampling. EG is Exponentiated Gradient, CEO calibrated equalized odds and TO threshold optimization. Parentheses identify the fitted parent. Guard thresholds specify the minimum validation count per group.

All 39 comparisons have 30 matched seeds.

![Adult Census paired training-seed distributions and pointwise intervals](../figures/adult-a-f1.png)

## Means and intervals by comparison

Each row links to the original comparison, including its marginal results and secondary endpoints. The two interval columns for each metric refer to its mean. A dash indicates an unavailable result.

### C1 · Reweighing versus baseline training

| Comparison | Pairs | BA | Fixed test | Combined | EO gap | Fixed test | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [RW-LR − B-LR](adult-a-c1-lr.md) | 30/30 | −0.23 | Fixed | [−0.58, +0.14] | −13.64 | Fixed | [−17.54, −2.58] |
| [RW-RF − B-RF](adult-a-c1-rf.md) | 30/30 | −0.03 | [−0.10, +0.04] | [−0.16, +0.11] | −0.28 | [−0.74, +0.15] | [−1.12, +0.57] |
| [RW-XGBoost − B-XGBoost](adult-a-c1-xgboost.md) | 30/30 | +0.45 | [+0.45, +0.45] | [−0.03, +0.93] | −9.92 | [−9.92, −9.92] | [−13.94, −0.09] |
| [RW-LightGBM − B-LightGBM](adult-a-c1-lightgbm.md) | 30/30 | −0.45 | [−0.45, −0.45] | [−0.85, −0.04] | −10.22 | [−10.22, −10.22] | [−13.65, −0.27] |
| [RW-TabNet − B-TabNet](adult-a-c1-tabnet.md) | 30/30 | −0.71 | [−1.57, +0.20] | [−1.59, +0.23] | −7.31 | [−8.56, −5.99] | [−12.87, +2.23] |

### C2 · Adversarial debiasing versus the neural control

| Comparison | Pairs | BA | Fixed test | Combined | EO gap | Fixed test | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [ADB − NN](adult-a-c2.md) | 30/30 | −1.33 | [−1.58, −1.10] | [−1.76, −0.91] | −1.21 | [−2.37, −0.02] | [−12.48, +9.91] |

### C3 · Resampling for adversarial debiasing

| Comparison | Pairs | BA | Fixed test | Combined | EO gap | Fixed test | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [RRS-ADB − URS-ADB](adult-a-c3-rrs-urs.md) | 30/30 | +2.45 | [+1.96, +2.90] | [+1.73, +3.14] | −11.61 | [−14.56, −7.86] | [−15.92, −4.26] |
| [RRS-ADB − ADB](adult-a-c3-rrs-adb.md) | 30/30 | +0.33 | [−0.08, +0.72] | [−0.23, +0.89] | −4.88 | [−6.97, −2.25] | [−8.31, +1.59] |
| [URS-ADB − ADB](adult-a-c3-urs-adb.md) | 30/30 | −2.12 | [−2.64, −1.64] | [−2.80, −1.49] | +6.73 | [+4.83, +8.54] | [+3.34, +10.08] |

### C4 · Exponentiated Gradient versus its model family

| Comparison | Pairs | BA | Fixed test | Combined | EO gap | Fixed test | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [EG-LR − B-LR](adult-a-c4-eg-lr-b.md) | 30/30 | −0.60 | Fixed | [−0.88, −0.32] | −4.80 | Fixed | [−7.39, −2.61] |
| [EG-LR − RW-LR](adult-a-c4-eg-lr-rw.md) | 30/30 | −0.37 | Fixed | [−0.73, −0.01] | +8.84 | Fixed | [−2.15, +12.79] |
| [EG-RF − B-RF](adult-a-c4-eg-rf-b.md) | 30/30 | −0.24 | [−0.31, −0.16] | [−0.37, −0.11] | −0.03 | [−0.43, +0.36] | [−0.67, +0.69] |
| [EG-RF − RW-RF](adult-a-c4-eg-rf-rw.md) | 30/30 | −0.21 | [−0.29, −0.13] | [−0.36, −0.07] | +0.25 | [−0.25, +0.75] | [−0.62, +1.17] |

### C5 · Postprocessors versus their own parents

| Comparison | Pairs | BA | Fixed test | Combined | EO gap | Fixed test | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [CEO(B-LR) − B-LR](adult-a-c5-ceo-b-lr.md) | 30/30 | −1.15 | Fixed | [−1.44, −0.87] | +29.63 | Fixed | [+23.61, +35.65] |
| [TO(B-LR) − B-LR](adult-a-c5-to-b-lr.md) | 30/30 | +0.32 | Fixed | [+0.01, +0.62] | −14.40 | Fixed | [−18.61, −3.14] |
| [CEO(RW-LR) − RW-LR](adult-a-c5-ceo-rw-lr.md) | 30/30 | −1.28 | Fixed | [−1.58, −0.98] | +32.54 | Fixed | [+23.00, +36.83] |
| [TO(RW-LR) − RW-LR](adult-a-c5-to-rw-lr.md) | 30/30 | +1.39 | Fixed | [+0.89, +1.91] | −0.64 | Fixed | [−4.68, +4.31] |
| [CEO(B-RF) − B-RF](adult-a-c5-ceo-b-rf.md) | 30/30 | −1.32 | [−1.33, −1.31] | [−1.61, −1.05] | +32.93 | [+32.70, +33.18] | [+27.01, +38.21] |
| [TO(B-RF) − B-RF](adult-a-c5-to-b-rf.md) | 30/30 | −1.71 | [−2.09, −1.35] | [−2.21, −1.25] | −6.69 | [−7.30, −6.11] | [−11.33, +2.44] |
| [CEO(RW-RF) − RW-RF](adult-a-c5-ceo-rw-rf.md) | 30/30 | −1.33 | [−1.34, −1.32] | [−1.62, −1.05] | +33.04 | [+32.79, +33.30] | [+27.11, +38.18] |
| [TO(RW-RF) − RW-RF](adult-a-c5-to-rw-rf.md) | 30/30 | −1.99 | [−2.39, −1.61] | [−2.52, −1.50] | −6.75 | [−7.35, −6.14] | [−10.89, +1.99] |
| [CEO(NN) − NN](adult-a-c5-ceo-nn.md) | 30/30 | −1.25 | [−1.27, −1.22] | [−1.53, −0.97] | +31.19 | [+30.59, +31.76] | [+25.45, +36.95] |
| [TO(NN) − NN](adult-a-c5-to-nn.md) | 30/30 | −1.34 | [−1.73, −0.95] | [−1.86, −0.84] | −9.03 | [−9.77, −8.27] | [−15.75, +2.35] |
| [CEO(ADB) − ADB](adult-a-c5-ceo-adb.md) | 30/30 | −1.46 | [−1.48, −1.44] | [−1.75, −1.17] | +16.83 | [+14.42, +19.31] | [+6.37, +27.04] |
| [TO(ADB) − ADB](adult-a-c5-to-adb.md) | 30/30 | −0.28 | [−0.80, +0.21] | [−0.83, +0.25] | −8.74 | [−9.98, −7.47] | [−11.20, −1.43] |

### C6 · CEO versus TO on the same parent

| Comparison | Pairs | BA | Fixed test | Combined | EO gap | Fixed test | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [CEO(B-LR) − TO(B-LR)](adult-a-c6-b-lr.md) | 30/30 | −1.47 | Fixed | [−1.83, −1.11] | +44.03 | Fixed | [+34.54, +47.69] |
| [CEO(RW-LR) − TO(RW-LR)](adult-a-c6-rw-lr.md) | 30/30 | −2.67 | Fixed | [−3.23, −2.12] | +33.17 | Fixed | [+22.96, +37.73] |
| [CEO(B-RF) − TO(B-RF)](adult-a-c6-b-rf.md) | 30/30 | +0.39 | [+0.03, +0.76] | [−0.16, +0.96] | +39.62 | [+39.11, +40.15] | [+29.98, +44.43] |
| [CEO(RW-RF) − TO(RW-RF)](adult-a-c6-rw-rf.md) | 30/30 | +0.66 | [+0.28, +1.06] | [+0.10, +1.27] | +39.79 | [+39.19, +40.37] | [+30.32, +44.35] |
| [CEO(NN) − TO(NN)](adult-a-c6-nn.md) | 30/30 | +0.09 | [−0.28, +0.47] | [−0.45, +0.66] | +40.22 | [+39.28, +41.13] | [+30.37, +46.02] |
| [CEO(ADB) − TO(ADB)](adult-a-c6-adb.md) | 30/30 | −1.18 | [−1.67, −0.66] | [−1.79, −0.55] | +25.56 | [+24.15, +27.09] | [+15.47, +31.40] |

### C7 · Validation guard versus the raw candidate and fallback

| Comparison | Pairs | BA | Fixed test | Combined | EO gap | Fixed test | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Guard[0] − CEO(ADB)](adult-a-c7-guard-0-ceo.md) | 30/30 | 0.00 | [0.00, 0.00] | [0.00, 0.00] | 0.00 | [0.00, 0.00] | [0.00, 0.00] |
| [Guard[0] − RW-RF](adult-a-c7-guard-0-rw-rf.md) | 30/30 | −2.83 | [−3.16, −2.49] | [−3.63, −2.02] | +19.28 | [+18.05, +20.64] | [+11.91, +25.55] |
| [Guard[25] − CEO(ADB)](adult-a-c7-guard-25-ceo.md) | 30/30 | 0.00 | [0.00, 0.00] | [0.00, 0.00] | 0.00 | [0.00, 0.00] | [0.00, 0.00] |
| [Guard[25] − RW-RF](adult-a-c7-guard-25-rw-rf.md) | 30/30 | −2.83 | [−3.16, −2.49] | [−3.63, −2.02] | +19.28 | [+18.05, +20.64] | [+11.91, +25.55] |
| [Guard[50] − CEO(ADB)](adult-a-c7-guard-50-ceo.md) | 30/30 | 0.00 | [0.00, 0.00] | [0.00, 0.00] | 0.00 | [0.00, 0.00] | [0.00, 0.00] |
| [Guard[50] − RW-RF](adult-a-c7-guard-50-rw-rf.md) | 30/30 | −2.83 | [−3.16, −2.49] | [−3.63, −2.02] | +19.28 | [+18.05, +20.64] | [+11.91, +25.55] |
| [Guard[100] − CEO(ADB)](adult-a-c7-guard-100-ceo.md) | 30/30 | 0.00 | [0.00, 0.00] | [0.00, 0.00] | 0.00 | [0.00, 0.00] | [0.00, 0.00] |
| [Guard[100] − RW-RF](adult-a-c7-guard-100-rw-rf.md) | 30/30 | −2.83 | [−3.16, −2.49] | [−3.63, −2.02] | +19.28 | [+18.05, +20.64] | [+11.91, +25.55] |

## Reproduction

Use the reference environment with the saved campaign, linked A main comparisons and reliability reports, and Experiment B results. The first command replays the co-primary intervals and checks them against the linked evidence. The second redraws the four figures from the verified F1 reports.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_a_f1
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_f1
```
