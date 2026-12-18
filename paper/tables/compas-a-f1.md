# COMPAS · Experiment A paired differences

[F1 overview](experiment-a-f1.md) · [Full figure](../figures/compas-a-f1.png) · [All matched seed values](experiment-a-f1.tsv) · [Evidence and exclusions](compas-a-f1-993f7ad92ac4c29b.json)

Experiment A varies training seeds 1000–1029 on split s0. Prediction seed 3000 and the original guard decisions stay fixed. Resampling methods share sampler seed 5000. Each difference subtracts the second system from the first on the same training seed. The units are percentage points. Positive balanced accuracy (BA) differences and negative equalized-odds gap differences favor the first system. The gap is the larger absolute group difference in true-positive or false-positive rates.

Both views use the same paired mean. **Fixed test** resamples training-seed pairs on the original test rows. **Combined** also resamples the test set within group and outcome, applying the same draw to every system and seed in a replicate. Adult Census uses whole duplicate blocks. The original fits and validation choices remain fixed in each draw. Neither view varies the training sample or partition. Both use 10,000 draws and pointwise 95% percentile intervals (PCG64, seed 4000).

The test set contains 1,443 rows in 1,443 sampling units. Group 0 has 457 adverse and 495 favorable outcomes. Group 1 has 194 adverse and 297 favorable outcomes.

**Fixed** marks a single conditional difference from two verified training-seed-invariant logistic paths at prediction seed 3000. **Forced** marks a zero difference when validation support requires the guard to copy the comparator. In both cases the combined column still shows test resampling. A point interval on any other row records zero spread in the sampled values. Identical observations alone do not prove invariance.

B and RW indicate baseline and reweighted training, LR logistic regression and RF random forest. NN is the neural control and ADB adversarial debiasing. RRS and URS use weighted and uniform resampling. EG is Exponentiated Gradient, CEO calibrated equalized odds and TO threshold optimization. Parentheses identify the fitted parent. Guard thresholds specify the minimum validation count per group.

All 39 comparisons have 30 matched seeds.

![COMPAS paired training-seed distributions and pointwise intervals](../figures/compas-a-f1.png)

## Means and intervals by comparison

Each row links to the original comparison, including its marginal results and secondary endpoints. The two interval columns for each metric refer to its mean. A dash indicates an unavailable result.

### C1 · Reweighing versus baseline training

| Comparison | Pairs | BA | Fixed test | Combined | EO gap | Fixed test | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [RW-LR − B-LR](compas-a-c1-lr.md) | 30/30 | −1.85 | Fixed | [−3.22, −0.45] | −12.66 | Fixed | [−19.15, −2.59] |
| [RW-RF − B-RF](compas-a-c1-rf.md) | 30/30 | +0.19 | [+0.04, +0.34] | [−0.37, +0.74] | −4.04 | [−4.78, −3.31] | [−5.53, +3.41] |
| [RW-XGBoost − B-XGBoost](compas-a-c1-xgboost.md) | 30/30 | −0.78 | [−0.78, −0.78] | [−2.11, +0.54] | −10.72 | [−10.72, −10.72] | [−14.61, −1.88] |
| [RW-LightGBM − B-LightGBM](compas-a-c1-lightgbm.md) | 30/30 | +0.08 | [+0.08, +0.08] | [−1.20, +1.36] | −15.37 | [−15.37, −15.37] | [−20.87, −0.93] |
| [RW-TabNet − B-TabNet](compas-a-c1-tabnet.md) | 30/30 | −0.03 | [−0.41, +0.39] | [−0.70, +0.66] | −10.07 | [−12.24, −8.04] | [−12.94, −6.25] |

### C2 · Adversarial debiasing versus the neural control

| Comparison | Pairs | BA | Fixed test | Combined | EO gap | Fixed test | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [ADB − NN](compas-a-c2.md) | 30/30 | −1.09 | [−2.04, −0.31] | [−2.16, −0.25] | +1.03 | [−3.30, +6.45] | [−3.39, +6.90] |

### C3 · Resampling for adversarial debiasing

| Comparison | Pairs | BA | Fixed test | Combined | EO gap | Fixed test | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [RRS-ADB − URS-ADB](compas-a-c3-rrs-urs.md) | 30/30 | −0.26 | [−0.65, +0.15] | [−1.37, +0.80] | −6.38 | [−9.04, −3.77] | [−10.93, −2.03] |
| [RRS-ADB − ADB](compas-a-c3-rrs-adb.md) | 30/30 | −0.74 | [−1.21, −0.20] | [−1.78, +0.22] | −9.14 | [−11.99, −6.52] | [−13.39, −4.85] |
| [URS-ADB − ADB](compas-a-c3-urs-adb.md) | 30/30 | −0.48 | [−0.76, −0.15] | [−1.22, +0.24] | −2.76 | [−4.94, −0.73] | [−5.82, +0.40] |

### C4 · Exponentiated Gradient versus its model family

| Comparison | Pairs | BA | Fixed test | Combined | EO gap | Fixed test | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [EG-LR − B-LR](compas-a-c4-eg-lr-b.md) | 30/30 | −2.83 | Fixed | [−4.94, −0.65] | −14.01 | Fixed | [−22.14, −3.29] |
| [EG-LR − RW-LR](compas-a-c4-eg-lr-rw.md) | 30/30 | −0.98 | Fixed | [−2.80, +0.86] | −1.35 | Fixed | [−6.40, +3.74] |
| [EG-RF − B-RF](compas-a-c4-eg-rf-b.md) | 30/30 | +0.14 | [−0.01, +0.30] | [−0.37, +0.69] | −2.40 | [−2.92, −1.85] | [−4.15, +2.04] |
| [EG-RF − RW-RF](compas-a-c4-eg-rf-rw.md) | 30/30 | −0.04 | [−0.20, +0.12] | [−0.40, +0.33] | +1.64 | [+1.08, +2.20] | [−1.70, +2.75] |

### C5 · Postprocessors versus their own parents

| Comparison | Pairs | BA | Fixed test | Combined | EO gap | Fixed test | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [CEO(B-LR) − B-LR](compas-a-c5-ceo-b-lr.md) | 30/30 | −0.79 | Fixed | [−1.60, −0.02] | +10.82 | Fixed | [+6.70, +15.46] |
| [TO(B-LR) − B-LR](compas-a-c5-to-b-lr.md) | 30/30 | −1.75 | Fixed | [−3.05, −0.46] | −15.15 | Fixed | [−19.23, −4.97] |
| [CEO(RW-LR) − RW-LR](compas-a-c5-ceo-rw-lr.md) | 30/30 | −0.05 | Fixed | [−0.62, +0.50] | +0.28 | Fixed | [−4.38, +5.67] |
| [TO(RW-LR) − RW-LR](compas-a-c5-to-rw-lr.md) | 30/30 | +0.02 | Fixed | [−0.95, +1.00] | −1.01 | Fixed | [−2.76, +1.89] |
| [CEO(B-RF) − B-RF](compas-a-c5-ceo-b-rf.md) | 30/30 | −0.09 | [−0.14, −0.05] | [−0.70, +0.49] | +5.50 | [+5.24, +5.79] | [+2.58, +8.51] |
| [TO(B-RF) − B-RF](compas-a-c5-to-b-rf.md) | 30/30 | −1.21 | [−1.62, −0.82] | [−2.47, +0.04] | −5.52 | [−6.24, −4.76] | [−9.83, +4.41] |
| [CEO(RW-RF) − RW-RF](compas-a-c5-ceo-rw-rf.md) | 30/30 | −0.01 | [−0.06, +0.04] | [−0.47, +0.44] | +3.40 | [+2.90, +3.89] | [−2.39, +5.22] |
| [TO(RW-RF) − RW-RF](compas-a-c5-to-rw-rf.md) | 30/30 | −1.87 | [−2.40, −1.38] | [−3.35, −0.43] | −1.29 | [−2.06, −0.46] | [−6.51, +3.87] |
| [CEO(NN) − NN](compas-a-c5-ceo-nn.md) | 30/30 | −0.48 | [−0.54, −0.42] | [−1.10, +0.11] | +7.01 | [+6.65, +7.42] | [+3.85, +10.55] |
| [TO(NN) − NN](compas-a-c5-to-nn.md) | 30/30 | −1.60 | [−1.86, −1.35] | [−2.87, −0.34] | −16.70 | [−17.43, −15.95] | [−22.15, −7.01] |
| [CEO(ADB) − ADB](compas-a-c5-ceo-adb.md) | 30/30 | −1.18 | [−1.83, −0.77] | [−2.07, −0.41] | +9.09 | [+5.51, +11.87] | [+4.53, +13.48] |
| [TO(ADB) − ADB](compas-a-c5-to-adb.md) | 30/30 | −0.64 | [−1.43, +0.32] | [−1.97, +0.71] | −18.09 | [−23.56, −13.52] | [−24.17, −8.93] |

### C6 · CEO versus TO on the same parent

| Comparison | Pairs | BA | Fixed test | Combined | EO gap | Fixed test | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [CEO(B-LR) − TO(B-LR)](compas-a-c6-b-lr.md) | 30/30 | +0.96 | Fixed | [−0.51, +2.43] | +25.98 | Fixed | [+15.87, +30.93] |
| [CEO(RW-LR) − TO(RW-LR)](compas-a-c6-rw-lr.md) | 30/30 | −0.07 | Fixed | [−1.18, +1.03] | +1.29 | Fixed | [−3.91, +6.52] |
| [CEO(B-RF) − TO(B-RF)](compas-a-c6-b-rf.md) | 30/30 | +1.12 | [+0.72, +1.53] | [−0.25, +2.49] | +11.01 | [+10.19, +11.81] | [+0.21, +15.83] |
| [CEO(RW-RF) − TO(RW-RF)](compas-a-c6-rw-rf.md) | 30/30 | +1.86 | [+1.37, +2.39] | [+0.39, +3.39] | +4.68 | [+3.77, +5.57] | [−4.58, +10.08] |
| [CEO(NN) − TO(NN)](compas-a-c6-nn.md) | 30/30 | +1.13 | [+0.85, +1.41] | [−0.22, +2.51] | +23.71 | [+22.74, +24.69] | [+14.10, +29.46] |
| [CEO(ADB) − TO(ADB)](compas-a-c6-adb.md) | 30/30 | −0.54 | [−2.02, +0.59] | [−2.36, +1.13] | +27.18 | [+23.52, +32.34] | [+18.04, +33.22] |

### C7 · Validation guard versus the raw candidate and fallback

| Comparison | Pairs | BA | Fixed test | Combined | EO gap | Fixed test | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Guard[0] − CEO(ADB)](compas-a-c7-guard-0-ceo.md) | 30/30 | +0.46 | [0.00, +1.39] | [0.00, +1.54] | −2.93 | [−8.80, 0.00] | [−9.07, 0.00] |
| [Guard[0] − RW-RF](compas-a-c7-guard-0-rw-rf.md) | 30/30 | +2.09 | [+1.27, +2.79] | [−0.15, +4.42] | +25.20 | [+22.52, +27.80] | [+16.29, +31.21] |
| [Guard[25] − CEO(ADB)](compas-a-c7-guard-25-ceo.md) | 30/30 | +0.46 | [0.00, +1.39] | [0.00, +1.54] | −2.93 | [−8.80, 0.00] | [−9.07, 0.00] |
| [Guard[25] − RW-RF](compas-a-c7-guard-25-rw-rf.md) | 30/30 | +2.09 | [+1.27, +2.79] | [−0.15, +4.42] | +25.20 | [+22.52, +27.80] | [+16.29, +31.21] |
| [Guard[50] − CEO(ADB)](compas-a-c7-guard-50-ceo.md) | 30/30 | +0.46 | [0.00, +1.39] | [0.00, +1.54] | −2.93 | [−8.80, 0.00] | [−9.07, 0.00] |
| [Guard[50] − RW-RF](compas-a-c7-guard-50-rw-rf.md) | 30/30 | +2.09 | [+1.27, +2.79] | [−0.15, +4.42] | +25.20 | [+22.52, +27.80] | [+16.29, +31.21] |
| [Guard[100] − CEO(ADB)](compas-a-c7-guard-100-ceo.md) | 30/30 | +0.46 | [0.00, +1.39] | [0.00, +1.54] | −2.93 | [−8.80, 0.00] | [−9.07, 0.00] |
| [Guard[100] − RW-RF](compas-a-c7-guard-100-rw-rf.md) | 30/30 | +2.09 | [+1.27, +2.79] | [−0.15, +4.42] | +25.20 | [+22.52, +27.80] | [+16.29, +31.21] |

## Reproduction

Use the reference environment with the saved campaign, linked A main comparisons and reliability reports, and Experiment B results. The first command replays the co-primary intervals and checks them against the linked evidence. The second redraws the four figures from the verified F1 reports.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_a_f1
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_f1
```
