# German Credit · Table T5 and Figure F4

[Overview](experiment-t5.md) · [Figure F4](../figures/german-f4.png) · [Evidence](german-t5-a19626e35cec0162.json) · [All A results](german-a-f1.md) · [A events](german-a-reliability.md) · [All B results](german-b.md)

All differences are first minus second in percentage points. Higher balanced accuracy (BA) and a lower equalized-odds gap (EO gap) favor the first system. The gap is the larger absolute group difference in true-positive or false-positive rates.

A varies 30 training seeds on split s0. The fixed-test interval resamples seed pairs. The combined interval also resamples the same test observations for all runs in a draw, within group and outcome, keeping Adult duplicate blocks together. B varies ten splits at training seed 1000. Its interval resamples paired splits conditional on the dataset and partition procedure. The test sets overlap. Both designs use prediction seed 3000 and share s0 at training seed 1000. Each interval is pointwise 95% from 10,000 percentile bootstrap draws (PCG64, seed 4000).

B and RW inside a model name mean baseline and reweighted training. LR is logistic regression, RF random forest, NN the neural control and ADB adversarial debiasing. EG is Exponentiated Gradient. CEO is calibrated equalized odds and TO is threshold optimization. Parentheses identify the fitted parent.

A dagger (†) marks a valid-only estimate conditional on successful pairs. Fixed indicates one conditional value for two verified training-seed-invariant logistic paths on the fixed test. A combined intervals still include variation from resampling the test rows.

![German Credit paired means and intervals by training seed and split](../figures/german-f4.png)

## German Credit exclusions and common parents

CEO fits failed for some blocks. Each such failure removes one CEO versus parent pair and one CEO versus TO pair. TO versus parent still uses its own complete set. A lists training seeds. B lists split indices s0–s9. The shared failure of CEO(B-RF) at s0 and training seed 1000 counts once.

| Parent | Design | Pairs | Excluded blocks |
| --- | --- | ---: | ---: |
| B-LR | B | 7/10 † | s2, s5, s8 |
| RW-LR | B | 7/10 † | s2, s5, s8 |
| B-RF | A | 13/30 † | 1000, 1006, 1007, 1008, 1009, 1010, 1012, 1013, 1016, 1017, 1018, 1020, 1022, 1025, 1027, 1028, 1029 |
| B-RF | B | 3/10 † | s0, s2, s4, s5, s6, s7, s8 |
| RW-RF | A | 16/30 † | 1001, 1006, 1007, 1008, 1009, 1011, 1013, 1015, 1016, 1018, 1022, 1026, 1027, 1029 |
| RW-RF | B | 5/10 † | s2, s5, s6, s7, s8 |
| NN | B | 8/10 † | s5, s8 |
| ADB | A | 29/30 † | 1021 |
| ADB | B | 3/10 † | s2, s3, s4, s5, s6, s7, s8 |

Each entry below uses the same successful blocks in all three columns. Subtracting the two changes from the parent gives the direct C6 estimate before rounding. On the baseline forest, B retains s1, s3 and s9. Combining all ten TO splits with only three CEO splits would change the question.

| Parent | Design | Metric | Pairs | CEO − parent | TO − parent | CEO − TO |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| B-LR | B | BA | 7 | −6.63 | −3.21 | −3.42 |
| B-LR | B | EO gap | 7 | +19.29 | +1.39 | +17.90 |
| RW-LR | B | BA | 7 | −7.11 | −3.06 | −4.05 |
| RW-LR | B | EO gap | 7 | −0.74 | +2.43 | −3.17 |
| B-RF | A | BA | 13 | −6.77 | −1.78 | −4.99 |
| B-RF | A | EO gap | 13 | +28.50 | −8.24 | +36.73 |
| B-RF | B | BA | 3 | −9.17 | +1.71 | −10.87 |
| B-RF | B | EO gap | 3 | +16.65 | +7.56 | +9.09 |
| RW-RF | A | BA | 16 | −7.05 | −2.03 | −5.02 |
| RW-RF | A | EO gap | 16 | +29.40 | −8.77 | +38.17 |
| RW-RF | B | BA | 5 | −9.45 | −1.71 | −7.74 |
| RW-RF | B | EO gap | 5 | +24.06 | +1.90 | +22.16 |
| NN | B | BA | 8 | −8.24 | −1.46 | −6.79 |
| NN | B | EO gap | 8 | +14.21 | −0.48 | +14.69 |
| ADB | A | BA | 29 | −2.71 | −2.47 | −0.24 |
| ADB | A | EO gap | 29 | +6.23 | −5.74 | +11.97 |
| ADB | B | BA | 3 | −1.94 | +7.50 | −9.44 |
| ADB | B | EO gap | 3 | +5.30 | −34.64 | +39.95 |

## C4 · Exponentiated Gradient within family

Each comparison links to its original A report. The A and B rows have separate matched denominators.

| Comparison | Design | Pairs | BA | A fixed test | A combined or B splits | EO gap | A fixed test | A combined or B splits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [EG-LR − B-LR](german-a-c4-eg-lr-b.md) | A | 30/30 | −2.26 | Fixed | [−6.90, +2.26] | +4.55 | Fixed | [−22.04, +22.73] |
| [EG-LR − B-LR](german-a-c4-eg-lr-b.md) | B | 10/10 | −0.73 | — | [−2.35, +1.18] | −4.34 | — | [−9.27, +0.53] |
| [EG-LR − RW-LR](german-a-c4-eg-lr-rw.md) | A | 30/30 | −1.43 | Fixed | [−5.83, +3.10] | 0.00 | Fixed | [−15.34, +16.28] |
| [EG-LR − RW-LR](german-a-c4-eg-lr-rw.md) | B | 10/10 | −0.11 | — | [−1.18, +0.94] | −0.80 | — | [−6.07, +5.21] |
| [EG-RF − B-RF](german-a-c4-eg-rf-b.md) | A | 30/30 | +0.29 | [−0.02, +0.60] | [−0.35, +1.03] | −0.64 | [−1.80, +0.64] | [−2.69, +2.25] |
| [EG-RF − B-RF](german-a-c4-eg-rf-b.md) | B | 10/10 | +0.69 | — | [+0.21, +1.17] | +1.15 | — | [−1.68, +4.57] |
| [EG-RF − RW-RF](german-a-c4-eg-rf-rw.md) | A | 30/30 | +0.07 | [−0.68, +0.80] | [−1.22, +1.45] | +0.91 | [−1.16, +3.05] | [−3.17, +6.00] |
| [EG-RF − RW-RF](german-a-c4-eg-rf-rw.md) | B | 10/10 | −0.90 | — | [−2.24, +0.49] | +4.17 | — | [+0.28, +8.89] |

### Group recall and events

Joint improvement requires a strictly smaller gap and a BA loss of at most two points or a gain. Recall loss means either group’s recall fell by more than two points. Both events can occur together. The two-point margin is a study choice. A reports Wilson 95% intervals for variable paths. B frequencies describe overlapping splits.

Recall columns give mean differences on the matched blocks. Event columns give counts and, where applicable, intervals for the event rate.

| Comparison | Design | Group 0 recall | Group 1 recall | Joint | Recall loss |
| --- | --- | ---: | ---: | ---: | ---: |
| EG-LR − B-LR | A | 0.00 | −3.39 | No · fixed | Yes · fixed |
| EG-LR − B-LR | B | +6.82 | −1.02 | 5/10 | 2/10 |
| EG-LR − RW-LR | A | −4.55 | −2.54 | No · fixed | Yes · fixed |
| EG-LR − RW-LR | B | −3.64 | −0.17 | 6/10 | 6/10 |
| EG-RF − B-RF | A | −2.73 | −0.85 | 16/30 [36.1%, 69.8%] | 15/30 [33.2%, 66.8%] |
| EG-RF − B-RF | B | −3.18 | −0.34 | 4/10 | 5/10 |
| EG-RF − RW-RF | A | −4.24 | −0.23 | 12/30 [24.6%, 57.7%] | 21/30 [52.1%, 83.3%] |
| EG-RF − RW-RF | B | −2.27 | +0.85 | 2/10 | 3/10 |

## C5 · Postprocessors versus their own parents

Each comparison links to its original A report. The A and B rows have separate matched denominators.

| Comparison | Design | Pairs | BA | A fixed test | A combined or B splits | EO gap | A fixed test | A combined or B splits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [CEO(B-LR) − B-LR](german-a-c5-ceo-b-lr.md) | A | 30/30 | −4.29 | Fixed | [−9.29, +0.36] | +20.45 | Fixed | [−11.89, +29.55] |
| [CEO(B-LR) − B-LR](german-a-c5-ceo-b-lr.md) | B | 7/10 † | −6.63 | — | [−8.84, −4.71] | +19.29 | — | [+11.22, +28.31] |
| [TO(B-LR) − B-LR](german-a-c5-to-b-lr.md) | A | 30/30 | −2.86 | Fixed | [−6.07, −0.12] | +8.52 | Fixed | [−21.51, +25.00] |
| [TO(B-LR) − B-LR](german-a-c5-to-b-lr.md) | B | 10/10 | −5.57 | — | [−9.39, −2.08] | −0.82 | — | [−6.55, +5.92] |
| [CEO(RW-LR) − RW-LR](german-a-c5-ceo-rw-lr.md) | A | 30/30 | −2.98 | Fixed | [−7.50, +1.19] | −3.41 | Fixed | [−22.69, +19.97] |
| [CEO(RW-LR) − RW-LR](german-a-c5-ceo-rw-lr.md) | B | 7/10 † | −7.11 | — | [−9.42, −5.10] | −0.74 | — | [−9.07, +9.79] |
| [TO(RW-LR) − RW-LR](german-a-c5-to-rw-lr.md) | A | 30/30 | −2.86 | Fixed | [−6.31, 0.00] | +1.70 | Fixed | [−9.94, +18.81] |
| [TO(RW-LR) − RW-LR](german-a-c5-to-rw-lr.md) | B | 10/10 | −5.71 | — | [−9.24, −2.44] | +2.47 | — | [−1.65, +6.54] |
| [CEO(B-RF) − B-RF](german-a-c5-ceo-b-rf.md) | A | 13/30 † | −6.77 | [−7.69, −5.78] | [−11.75, −1.94] | +28.50 | [+25.52, +31.12] | [+14.42, +38.81] |
| [CEO(B-RF) − B-RF](german-a-c5-ceo-b-rf.md) | B | 3/10 † | −9.17 | — | [−10.36, −7.86] | +16.65 | — | [+6.82, +23.29] |
| [TO(B-RF) − B-RF](german-a-c5-to-b-rf.md) | A | 30/30 | −1.86 | [−2.88, −0.83] | [−4.85, +1.16] | −10.60 | [−13.47, −7.54] | [−27.69, +18.50] |
| [TO(B-RF) − B-RF](german-a-c5-to-b-rf.md) | B | 10/10 | +0.29 | — | [−1.11, +1.77] | +1.73 | — | [−6.22, +8.58] |
| [CEO(RW-RF) − RW-RF](german-a-c5-ceo-rw-rf.md) | A | 16/30 † | −7.05 | [−7.67, −6.42] | [−11.96, −2.26] | +29.40 | [+27.56, +31.39] | [+14.91, +39.88] |
| [CEO(RW-RF) − RW-RF](german-a-c5-ceo-rw-rf.md) | B | 5/10 † | −9.45 | — | [−12.31, −7.60] | +24.06 | — | [+14.51, +31.80] |
| [TO(RW-RF) − RW-RF](german-a-c5-to-rw-rf.md) | A | 30/30 | −2.11 | [−3.01, −1.18] | [−4.83, +0.64] | −10.18 | [−12.34, −7.93] | [−27.48, +17.45] |
| [TO(RW-RF) − RW-RF](german-a-c5-to-rw-rf.md) | B | 10/10 | −1.73 | — | [−2.81, −0.51] | +3.05 | — | [−3.26, +9.71] |
| [CEO(NN) − NN](german-a-c5-ceo-nn.md) | A | 30/30 | −3.25 | [−3.43, −3.10] | [−7.04, +0.10] | +9.78 | [+8.48, +11.01] | [−4.70, +18.44] |
| [CEO(NN) − NN](german-a-c5-ceo-nn.md) | B | 8/10 † | −8.24 | — | [−11.53, −5.55] | +14.21 | — | [+6.65, +22.48] |
| [TO(NN) − NN](german-a-c5-to-nn.md) | A | 30/30 | −3.48 | [−4.10, −2.80] | [−6.64, −0.50] | +6.90 | [+5.19, +8.74] | [−23.51, +25.70] |
| [TO(NN) − NN](german-a-c5-to-nn.md) | B | 10/10 | −3.55 | — | [−7.63, −0.33] | −0.25 | — | [−4.64, +3.62] |
| [CEO(ADB) − ADB](german-a-c5-ceo-adb.md) | A | 29/30 † | −2.71 | [−3.25, −2.15] | [−5.45, −0.38] | +6.23 | [+3.22, +8.97] | [−2.90, +12.60] |
| [CEO(ADB) − ADB](german-a-c5-ceo-adb.md) | B | 3/10 † | −1.94 | — | [−2.50, −0.83] | +5.30 | — | [+2.27, +6.82] |
| [TO(ADB) − ADB](german-a-c5-to-adb.md) | A | 30/30 | −2.20 | [−3.65, −0.67] | [−5.18, +0.84] | −8.25 | [−16.68, −0.67] | [−27.18, +8.79] |
| [TO(ADB) − ADB](german-a-c5-to-adb.md) | B | 10/10 | +6.46 | — | [+3.69, +9.20] | −38.17 | — | [−45.32, −31.06] |

### Group recall and events

Joint improvement requires a strictly smaller gap and a BA loss of at most two points or a gain. Recall loss means either group’s recall fell by more than two points. Both events can occur together. The two-point margin is a study choice. A reports Wilson 95% intervals for variable paths. B frequencies describe overlapping splits.

Recall columns give mean differences on the matched blocks. Event columns give counts and, where applicable, intervals for the event rate.

| Comparison | Design | Group 0 recall | Group 1 recall | Joint | Recall loss |
| --- | --- | ---: | ---: | ---: | ---: |
| CEO(B-LR) − B-LR | A | 0.00 | +7.63 | No · fixed | No · fixed |
| CEO(B-LR) − B-LR | B | 0.00 | +6.30 | 0/7 | 0/7 |
| TO(B-LR) − B-LR | A | −4.55 | 0.00 | No · fixed | Yes · fixed |
| TO(B-LR) − B-LR | B | +10.45 | −0.34 | 1/10 | 3/10 |
| CEO(RW-LR) − RW-LR | A | 0.00 | +6.78 | No · fixed | No · fixed |
| CEO(RW-LR) − RW-LR | B | 0.00 | +6.30 | 0/7 | 0/7 |
| TO(RW-LR) − RW-LR | A | −9.09 | +0.85 | No · fixed | Yes · fixed |
| TO(RW-LR) − RW-LR | B | +1.82 | −0.25 | 1/10 | 4/10 |
| CEO(B-RF) − B-RF | A | 0.00 | +8.74 | 0/13 [0.0%, 22.8%] | 0/13 [0.0%, 22.8%] |
| CEO(B-RF) − B-RF | B | 0.00 | +3.95 | 0/3 | 0/3 |
| TO(B-RF) − B-RF | A | −13.48 | −7.18 | 16/30 [36.1%, 69.8%] | 28/30 [78.7%, 98.2%] |
| TO(B-RF) − B-RF | B | −0.91 | −1.53 | 1/10 | 4/10 |
| CEO(RW-RF) − RW-RF | A | 0.00 | +8.85 | 0/16 [0.0%, 19.4%] | 0/16 [0.0%, 19.4%] |
| CEO(RW-RF) − RW-RF | B | 0.00 | +7.63 | 0/5 | 0/5 |
| TO(RW-RF) − RW-RF | A | −12.73 | −5.34 | 14/30 [30.2%, 63.9%] | 26/30 [70.3%, 94.7%] |
| TO(RW-RF) − RW-RF | B | −1.82 | −1.19 | 2/10 | 5/10 |
| CEO(NN) − NN | A | 0.00 | +3.02 | 0/30 [0.0%, 11.4%] | 0/30 [0.0%, 11.4%] |
| CEO(NN) − NN | B | 0.00 | +5.40 | 0/8 | 0/8 |
| TO(NN) − NN | A | +1.36 | −0.40 | 0/30 [0.0%, 11.4%] | 6/30 [9.5%, 37.3%] |
| TO(NN) − NN | B | +12.73 | −1.10 | 2/10 | 4/10 |
| CEO(ADB) − ADB | A | 0.00 | +2.16 | 0/29 [0.0%, 11.7%] | 0/29 [0.0%, 11.7%] |
| CEO(ADB) − ADB | B | 0.00 | 0.00 | 0/3 | 0/3 |
| TO(ADB) − ADB | A | −6.97 | +2.99 | 7/30 [11.8%, 40.9%] | 24/30 [62.7%, 90.5%] |
| TO(ADB) − ADB | B | +15.00 | −7.63 | 10/10 | 9/10 |

## C6 · Calibrated equalized odds versus threshold optimization

Each comparison links to its original A report. The A and B rows have separate matched denominators.

| Comparison | Design | Pairs | BA | A fixed test | A combined or B splits | EO gap | A fixed test | A combined or B splits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [CEO(B-LR) − TO(B-LR)](german-a-c6-b-lr.md) | A | 30/30 | −1.43 | Fixed | [−7.14, +4.17] | +11.93 | Fixed | [−25.25, +40.91] |
| [CEO(B-LR) − TO(B-LR)](german-a-c6-b-lr.md) | B | 7/10 † | −3.42 | — | [−6.65, +0.90] | +17.90 | — | [+11.53, +27.60] |
| [CEO(RW-LR) − TO(RW-LR)](german-a-c6-rw-lr.md) | A | 30/30 | −0.12 | Fixed | [−5.71, +5.36] | −5.11 | Fixed | [−24.66, +20.45] |
| [CEO(RW-LR) − TO(RW-LR)](german-a-c6-rw-lr.md) | B | 7/10 † | −4.05 | — | [−8.03, +0.26] | −3.17 | — | [−11.11, +8.19] |
| [CEO(B-RF) − TO(B-RF)](german-a-c6-b-rf.md) | A | 13/30 † | −4.99 | [−6.12, −3.99] | [−10.76, +0.83] | +36.73 | [+31.30, +42.04] | [−0.26, +55.50] |
| [CEO(B-RF) − TO(B-RF)](german-a-c6-b-rf.md) | B | 3/10 † | −10.87 | — | [−14.52, −7.98] | +9.09 | — | [+2.84, +14.20] |
| [CEO(RW-RF) − TO(RW-RF)](german-a-c6-rw-rf.md) | A | 16/30 † | −5.02 | [−6.46, −3.53] | [−10.66, +0.63] | +38.17 | [+34.26, +41.90] | [+1.08, +56.05] |
| [CEO(RW-RF) − TO(RW-RF)](german-a-c6-rw-rf.md) | B | 5/10 † | −7.74 | — | [−10.33, −5.62] | +22.16 | — | [+9.66, +35.36] |
| [CEO(NN) − TO(NN)](german-a-c6-nn.md) | A | 30/30 | +0.22 | [−0.52, +0.91] | [−4.49, +4.78] | +2.89 | [+0.65, +5.04] | [−25.23, +34.04] |
| [CEO(NN) − TO(NN)](german-a-c6-nn.md) | B | 8/10 † | −6.79 | — | [−9.84, −3.76] | +14.69 | — | [+3.46, +26.44] |
| [CEO(ADB) − TO(ADB)](german-a-c6-adb.md) | A | 29/30 † | −0.24 | [−1.76, +1.34] | [−4.47, +3.82] | +11.97 | [+5.44, +18.80] | [−9.75, +32.65] |
| [CEO(ADB) − TO(ADB)](german-a-c6-adb.md) | B | 3/10 † | −9.44 | — | [−15.48, −1.55] | +39.95 | — | [+31.25, +51.14] |

### Group recall and events

Joint improvement requires a strictly smaller gap and a BA loss of at most two points or a gain. Recall loss means either group’s recall fell by more than two points. Both events can occur together. The two-point margin is a study choice. A reports Wilson 95% intervals for variable paths. B frequencies describe overlapping splits.

Recall columns give mean differences on the matched blocks. Event columns give counts and, where applicable, intervals for the event rate.

| Comparison | Design | Group 0 recall | Group 1 recall | Joint | Recall loss |
| --- | --- | ---: | ---: | ---: | ---: |
| CEO(B-LR) − TO(B-LR) | A | +4.55 | +7.63 | No · fixed | No · fixed |
| CEO(B-LR) − TO(B-LR) | B | −7.79 | +7.75 | 0/7 | 4/7 |
| CEO(RW-LR) − TO(RW-LR) | A | +9.09 | +5.93 | Yes · fixed | No · fixed |
| CEO(RW-LR) − TO(RW-LR) | B | 0.00 | +7.63 | 3/7 | 4/7 |
| CEO(B-RF) − TO(B-RF) | A | +18.88 | +17.34 | 0/13 [0.0%, 22.8%] | 0/13 [0.0%, 22.8%] |
| CEO(B-RF) − TO(B-RF) | B | +1.52 | +6.21 | 0/3 | 2/3 |
| CEO(RW-RF) − TO(RW-RF) | A | +17.33 | +16.37 | 0/16 [0.0%, 19.4%] | 0/16 [0.0%, 19.4%] |
| CEO(RW-RF) − TO(RW-RF) | B | 0.00 | +8.14 | 0/5 | 3/5 |
| CEO(NN) − TO(NN) | A | −1.36 | +3.42 | 8/30 [14.2%, 44.4%] | 19/30 [45.5%, 78.1%] |
| CEO(NN) − TO(NN) | B | −11.93 | +7.63 | 1/8 | 7/8 |
| CEO(ADB) − TO(ADB) | A | +7.21 | +1.90 | 2/29 [1.9%, 22.0%] | 13/29 [28.4%, 62.5%] |
| CEO(ADB) − TO(ADB) | B | −7.58 | +9.32 | 0/3 | 2/3 |

## Reproduction

Run in the reference environment with the linked A comparisons, A reliability, F1 and B reports. The first command verifies the stored evidence, replays fixed-test and split draws and checks the A combined intervals against the original reports. The second redraws F4. No fitting is required.

~~~powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_t5
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_f4
~~~
