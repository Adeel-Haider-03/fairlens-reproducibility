# German Credit · Experiment A paired differences

[F1 overview](experiment-a-f1.md) · [Full figure](../figures/german-a-f1.png) · [All matched seed values](experiment-a-f1.tsv) · [Evidence and exclusions](german-a-f1-7c197cb6c080acf3.json)

Experiment A varies training seeds 1000–1029 on split s0. Prediction seed 3000 and the original guard decisions stay fixed. Resampling methods share sampler seed 5000. Each difference subtracts the second system from the first on the same training seed. The units are percentage points. Positive balanced accuracy (BA) differences and negative equalized-odds gap differences favor the first system. The gap is the larger absolute group difference in true-positive or false-positive rates.

Both views use the same paired mean. **Fixed test** resamples training-seed pairs on the original test rows. **Combined** also resamples the test set within group and outcome, applying the same draw to every system and seed in a replicate. Adult Census uses whole duplicate blocks. The original fits and validation choices remain fixed in each draw. Neither view varies the training sample or partition. Both use 10,000 draws and pointwise 95% percentile intervals (PCG64, seed 4000).

The test set contains 200 rows in 200 sampling units. Group 0 has 16 adverse and 22 favorable outcomes. Group 1 has 44 adverse and 118 favorable outcomes.

**Fixed** marks a single conditional difference from two verified training-seed-invariant logistic paths at prediction seed 3000. **Forced** marks a zero difference when validation support requires the guard to copy the comparator. In both cases the combined column still shows test resampling. A point interval on any other row records zero spread in the sampled values. Identical observations alone do not prove invariance.

B and RW indicate baseline and reweighted training, LR logistic regression and RF random forest. NN is the neural control and ADB adversarial debiasing. RRS and URS use weighted and uniform resampling. EG is Exponentiated Gradient, CEO calibrated equalized odds and TO threshold optimization. Parentheses identify the fitted parent. Guard thresholds specify the minimum validation count per group.

A dagger (†) marks a valid-only comparison. Each mean and interval uses the available pairs. A failed CEO fit can remove a pair from several comparisons. This includes a comparison against the raw candidate when the guard returned its fallback.

| Comparison | Available | Excluded training seeds |
| --- | ---: | ---: |
| [CEO(B-RF) − B-RF](german-a-c5-ceo-b-rf.md) | 13 | 1000, 1006, 1007, 1008, 1009, 1010, 1012, 1013, 1016, 1017, 1018, 1020, 1022, 1025, 1027, 1028, 1029 |
| [CEO(RW-RF) − RW-RF](german-a-c5-ceo-rw-rf.md) | 16 | 1001, 1006, 1007, 1008, 1009, 1011, 1013, 1015, 1016, 1018, 1022, 1026, 1027, 1029 |
| [CEO(ADB) − ADB](german-a-c5-ceo-adb.md) | 29 | 1021 |
| [CEO(B-RF) − TO(B-RF)](german-a-c6-b-rf.md) | 13 | 1000, 1006, 1007, 1008, 1009, 1010, 1012, 1013, 1016, 1017, 1018, 1020, 1022, 1025, 1027, 1028, 1029 |
| [CEO(RW-RF) − TO(RW-RF)](german-a-c6-rw-rf.md) | 16 | 1001, 1006, 1007, 1008, 1009, 1011, 1013, 1015, 1016, 1018, 1022, 1026, 1027, 1029 |
| [CEO(ADB) − TO(ADB)](german-a-c6-adb.md) | 29 | 1021 |
| [Guard[0] − CEO(ADB)](german-a-c7-guard-0-ceo.md) | 29 | 1021 |
| [Guard[25] − CEO(ADB)](german-a-c7-guard-25-ceo.md) | 29 | 1021 |
| [Guard[50] − CEO(ADB)](german-a-c7-guard-50-ceo.md) | 29 | 1021 |
| [Guard[100] − CEO(ADB)](german-a-c7-guard-100-ceo.md) | 29 | 1021 |

![German Credit paired training-seed distributions and pointwise intervals](../figures/german-a-f1.png)

## Means and intervals by comparison

Each row links to the original comparison, including its marginal results and secondary endpoints. The two interval columns for each metric refer to its mean. A dash indicates an unavailable result.

### C1 · Reweighing versus baseline training

| Comparison | Pairs | BA | Fixed test | Combined | EO gap | Fixed test | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [RW-LR − B-LR](german-a-c1-lr.md) | 30/30 | −0.83 | Fixed | [−3.81, +2.02] | +4.55 | Fixed | [−21.02, +21.02] |
| [RW-RF − B-RF](german-a-c1-rf.md) | 30/30 | +0.22 | [−0.51, +0.98] | [−1.08, +1.54] | −1.55 | [−3.67, +0.55] | [−5.75, +2.42] |
| [RW-XGBoost − B-XGBoost](german-a-c1-xgboost.md) | 30/30 | +2.50 | [+2.50, +2.50] | [−1.90, +7.26] | +7.03 | [+7.03, +7.03] | [−16.18, +23.86] |
| [RW-LightGBM − B-LightGBM](german-a-c1-lightgbm.md) | 30/30 | −0.48 | [−0.48, −0.48] | [−5.60, +4.40] | −6.25 | [−6.25, −6.25] | [−22.84, +9.09] |
| [RW-TabNet − B-TabNet](german-a-c1-tabnet.md) | 30/30 | +0.71 | [−1.36, +2.79] | [−2.27, +3.80] | −2.55 | [−5.98, +0.76] | [−8.04, +4.97] |

### C2 · Adversarial debiasing versus the neural control

| Comparison | Pairs | BA | Fixed test | Combined | EO gap | Fixed test | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [ADB − NN](german-a-c2.md) | 30/30 | −0.90 | [−2.50, +0.51] | [−3.87, +1.88] | +15.54 | [+8.48, +23.33] | [+2.07, +25.08] |

### C3 · Resampling for adversarial debiasing

| Comparison | Pairs | BA | Fixed test | Combined | EO gap | Fixed test | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [RRS-ADB − URS-ADB](german-a-c3-rrs-urs.md) | 30/30 | −2.15 | [−3.13, −0.96] | [−5.04, +0.60] | −9.93 | [−12.74, −6.98] | [−17.78, −0.18] |
| [RRS-ADB − ADB](german-a-c3-rrs-adb.md) | 30/30 | −2.29 | [−3.29, −1.10] | [−5.14, +0.53] | −8.22 | [−12.17, −4.13] | [−17.59, +0.71] |
| [URS-ADB − ADB](german-a-c3-urs-adb.md) | 30/30 | −0.14 | [−0.94, +0.67] | [−3.02, +2.91] | +1.71 | [−0.94, +4.56] | [−7.99, +9.36] |

### C4 · Exponentiated Gradient versus its model family

| Comparison | Pairs | BA | Fixed test | Combined | EO gap | Fixed test | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [EG-LR − B-LR](german-a-c4-eg-lr-b.md) | 30/30 | −2.26 | Fixed | [−6.90, +2.26] | +4.55 | Fixed | [−22.04, +22.73] |
| [EG-LR − RW-LR](german-a-c4-eg-lr-rw.md) | 30/30 | −1.43 | Fixed | [−5.83, +3.10] | 0.00 | Fixed | [−15.34, +16.28] |
| [EG-RF − B-RF](german-a-c4-eg-rf-b.md) | 30/30 | +0.29 | [−0.02, +0.60] | [−0.35, +1.03] | −0.64 | [−1.80, +0.64] | [−2.69, +2.25] |
| [EG-RF − RW-RF](german-a-c4-eg-rf-rw.md) | 30/30 | +0.07 | [−0.68, +0.80] | [−1.22, +1.45] | +0.91 | [−1.16, +3.05] | [−3.17, +6.00] |

### C5 · Postprocessors versus their own parents

| Comparison | Pairs | BA | Fixed test | Combined | EO gap | Fixed test | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [CEO(B-LR) − B-LR](german-a-c5-ceo-b-lr.md) | 30/30 | −4.29 | Fixed | [−9.29, +0.36] | +20.45 | Fixed | [−11.89, +29.55] |
| [TO(B-LR) − B-LR](german-a-c5-to-b-lr.md) | 30/30 | −2.86 | Fixed | [−6.07, −0.12] | +8.52 | Fixed | [−21.51, +25.00] |
| [CEO(RW-LR) − RW-LR](german-a-c5-ceo-rw-lr.md) | 30/30 | −2.98 | Fixed | [−7.50, +1.19] | −3.41 | Fixed | [−22.69, +19.97] |
| [TO(RW-LR) − RW-LR](german-a-c5-to-rw-lr.md) | 30/30 | −2.86 | Fixed | [−6.31, 0.00] | +1.70 | Fixed | [−9.94, +18.81] |
| [CEO(B-RF) − B-RF](german-a-c5-ceo-b-rf.md) | 13/30 † | −6.77 | [−7.69, −5.78] | [−11.75, −1.94] | +28.50 | [+25.52, +31.12] | [+14.42, +38.81] |
| [TO(B-RF) − B-RF](german-a-c5-to-b-rf.md) | 30/30 | −1.86 | [−2.88, −0.83] | [−4.85, +1.16] | −10.60 | [−13.47, −7.54] | [−27.69, +18.50] |
| [CEO(RW-RF) − RW-RF](german-a-c5-ceo-rw-rf.md) | 16/30 † | −7.05 | [−7.67, −6.42] | [−11.96, −2.26] | +29.40 | [+27.56, +31.39] | [+14.91, +39.88] |
| [TO(RW-RF) − RW-RF](german-a-c5-to-rw-rf.md) | 30/30 | −2.11 | [−3.01, −1.18] | [−4.83, +0.64] | −10.18 | [−12.34, −7.93] | [−27.48, +17.45] |
| [CEO(NN) − NN](german-a-c5-ceo-nn.md) | 30/30 | −3.25 | [−3.43, −3.10] | [−7.04, +0.10] | +9.78 | [+8.48, +11.01] | [−4.70, +18.44] |
| [TO(NN) − NN](german-a-c5-to-nn.md) | 30/30 | −3.48 | [−4.10, −2.80] | [−6.64, −0.50] | +6.90 | [+5.19, +8.74] | [−23.51, +25.70] |
| [CEO(ADB) − ADB](german-a-c5-ceo-adb.md) | 29/30 † | −2.71 | [−3.25, −2.15] | [−5.45, −0.38] | +6.23 | [+3.22, +8.97] | [−2.90, +12.60] |
| [TO(ADB) − ADB](german-a-c5-to-adb.md) | 30/30 | −2.20 | [−3.65, −0.67] | [−5.18, +0.84] | −8.25 | [−16.68, −0.67] | [−27.18, +8.79] |

### C6 · CEO versus TO on the same parent

| Comparison | Pairs | BA | Fixed test | Combined | EO gap | Fixed test | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [CEO(B-LR) − TO(B-LR)](german-a-c6-b-lr.md) | 30/30 | −1.43 | Fixed | [−7.14, +4.17] | +11.93 | Fixed | [−25.25, +40.91] |
| [CEO(RW-LR) − TO(RW-LR)](german-a-c6-rw-lr.md) | 30/30 | −0.12 | Fixed | [−5.71, +5.36] | −5.11 | Fixed | [−24.66, +20.45] |
| [CEO(B-RF) − TO(B-RF)](german-a-c6-b-rf.md) | 13/30 † | −4.99 | [−6.12, −3.99] | [−10.76, +0.83] | +36.73 | [+31.30, +42.04] | [−0.26, +55.50] |
| [CEO(RW-RF) − TO(RW-RF)](german-a-c6-rw-rf.md) | 16/30 † | −5.02 | [−6.46, −3.53] | [−10.66, +0.63] | +38.17 | [+34.26, +41.90] | [+1.08, +56.05] |
| [CEO(NN) − TO(NN)](german-a-c6-nn.md) | 30/30 | +0.22 | [−0.52, +0.91] | [−4.49, +4.78] | +2.89 | [+0.65, +5.04] | [−25.23, +34.04] |
| [CEO(ADB) − TO(ADB)](german-a-c6-adb.md) | 29/30 † | −0.24 | [−1.76, +1.34] | [−4.47, +3.82] | +11.97 | [+5.44, +18.80] | [−9.75, +32.65] |

### C7 · Validation guard versus the raw candidate and fallback

| Comparison | Pairs | BA | Fixed test | Combined | EO gap | Fixed test | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Guard[0] − CEO(ADB)](german-a-c7-guard-0-ceo.md) | 29/30 † | −0.15 | [−0.62, +0.29] | [−1.37, +0.90] | −5.07 | [−10.31, −1.10] | [−13.11, +0.71] |
| [Guard[0] − RW-RF](german-a-c7-guard-0-rw-rf.md) | 30/30 | −4.81 | [−6.26, −3.47] | [−9.01, −0.83] | +6.20 | [+1.58, +11.13] | [−6.97, +18.92] |
| [Guard[25] − CEO(ADB)](german-a-c7-guard-25-ceo.md) | 29/30 † | −0.15 | [−0.62, +0.29] | [−1.37, +0.90] | −5.07 | [−10.31, −1.10] | [−13.11, +0.71] |
| [Guard[25] − RW-RF](german-a-c7-guard-25-rw-rf.md) | 30/30 | −4.81 | [−6.26, −3.47] | [−9.01, −0.83] | +6.20 | [+1.58, +11.13] | [−6.97, +18.92] |
| [Guard[50] − CEO(ADB)](german-a-c7-guard-50-ceo.md) | 29/30 † | +4.82 | [+3.35, +6.36] | [+0.14, +9.56] | −11.49 | [−17.74, −5.59] | [−27.38, +5.66] |
| [Guard[50] − RW-RF](german-a-c7-guard-50-rw-rf.md) | 30/30 | 0.00 | Forced | [0.00, 0.00] | 0.00 | Forced | [0.00, 0.00] |
| [Guard[100] − CEO(ADB)](german-a-c7-guard-100-ceo.md) | 29/30 † | +4.82 | [+3.35, +6.36] | [+0.14, +9.56] | −11.49 | [−17.74, −5.59] | [−27.38, +5.66] |
| [Guard[100] − RW-RF](german-a-c7-guard-100-rw-rf.md) | 30/30 | 0.00 | Forced | [0.00, 0.00] | 0.00 | Forced | [0.00, 0.00] |

## Reproduction

Use the reference environment with the saved campaign, linked A main comparisons and reliability reports, and Experiment B results. The first command replays the co-primary intervals and checks them against the linked evidence. The second redraws the four figures from the verified F1 reports.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_a_f1
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_f1
```
