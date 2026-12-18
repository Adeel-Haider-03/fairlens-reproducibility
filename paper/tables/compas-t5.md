# COMPAS · Table T5 and Figure F4

[Overview](experiment-t5.md) · [Figure F4](../figures/compas-f4.png) · [Evidence](compas-t5-5bc3afb0638d805a.json) · [All A results](compas-a-f1.md) · [A events](compas-a-reliability.md) · [All B results](compas-b.md)

All differences are first minus second in percentage points. Higher balanced accuracy (BA) and a lower equalized-odds gap (EO gap) favor the first system. The gap is the larger absolute group difference in true-positive or false-positive rates.

A varies 30 training seeds on split s0. The fixed-test interval resamples seed pairs. The combined interval also resamples the same test observations for all runs in a draw, within group and outcome, keeping Adult duplicate blocks together. B varies ten splits at training seed 1000. Its interval resamples paired splits conditional on the dataset and partition procedure. The test sets overlap. Both designs use prediction seed 3000 and share s0 at training seed 1000. Each interval is pointwise 95% from 10,000 percentile bootstrap draws (PCG64, seed 4000).

B and RW inside a model name mean baseline and reweighted training. LR is logistic regression, RF random forest, NN the neural control and ADB adversarial debiasing. EG is Exponentiated Gradient. CEO is calibrated equalized odds and TO is threshold optimization. Parentheses identify the fitted parent.

A dagger (†) marks a valid-only estimate conditional on successful pairs. Fixed indicates one conditional value for two verified training-seed-invariant logistic paths on the fixed test. A combined intervals still include variation from resampling the test rows.

![COMPAS paired means and intervals by training seed and split](../figures/compas-f4.png)

These results describe the historical COMPAS cohort. [Screening-date cutoff sensitivity](compas-d21.md)

## C4 · Exponentiated Gradient within family

Each comparison links to its original A report. The A and B rows have separate matched denominators.

| Comparison | Design | Pairs | BA | A fixed test | A combined or B splits | EO gap | A fixed test | A combined or B splits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [EG-LR − B-LR](compas-a-c4-eg-lr-b.md) | A | 30/30 | −2.83 | Fixed | [−4.94, −0.65] | −14.01 | Fixed | [−22.14, −3.29] |
| [EG-LR − B-LR](compas-a-c4-eg-lr-b.md) | B | 10/10 | −2.47 | — | [−3.22, −1.76] | −18.43 | — | [−20.91, −15.78] |
| [EG-LR − RW-LR](compas-a-c4-eg-lr-rw.md) | A | 30/30 | −0.98 | Fixed | [−2.80, +0.86] | −1.35 | Fixed | [−6.40, +3.74] |
| [EG-LR − RW-LR](compas-a-c4-eg-lr-rw.md) | B | 10/10 | −1.51 | — | [−2.14, −0.95] | −1.79 | — | [−3.22, −0.41] |
| [EG-RF − B-RF](compas-a-c4-eg-rf-b.md) | A | 30/30 | +0.14 | [−0.01, +0.30] | [−0.37, +0.69] | −2.40 | [−2.92, −1.85] | [−4.15, +2.04] |
| [EG-RF − B-RF](compas-a-c4-eg-rf-b.md) | B | 10/10 | −0.04 | — | [−0.42, +0.35] | −3.35 | — | [−4.93, −1.45] |
| [EG-RF − RW-RF](compas-a-c4-eg-rf-rw.md) | A | 30/30 | −0.04 | [−0.20, +0.12] | [−0.40, +0.33] | +1.64 | [+1.08, +2.20] | [−1.70, +2.75] |
| [EG-RF − RW-RF](compas-a-c4-eg-rf-rw.md) | B | 10/10 | +0.13 | — | [−0.14, +0.43] | +0.97 | — | [−0.18, +2.18] |

### Group recall and events

Joint improvement requires a strictly smaller gap and a BA loss of at most two points or a gain. Recall loss means either group’s recall fell by more than two points. Both events can occur together. The two-point margin is a study choice. A reports Wilson 95% intervals for variable paths. B frequencies describe overlapping splits.

Recall columns give mean differences on the matched blocks. Event columns give counts and, where applicable, intervals for the event rate.

| Comparison | Design | Group 0 recall | Group 1 recall | Joint | Recall loss |
| --- | --- | ---: | ---: | ---: | ---: |
| EG-LR − B-LR | A | −1.82 | −18.18 | No · fixed | Yes · fixed |
| EG-LR − B-LR | B | +1.37 | −11.13 | 3/10 | 10/10 |
| EG-LR − RW-LR | A | −7.07 | −5.72 | Yes · fixed | Yes · fixed |
| EG-LR − RW-LR | B | −4.63 | −1.78 | 6/10 | 7/10 |
| EG-RF − B-RF | A | +2.71 | −1.45 | 28/30 [78.7%, 98.2%] | 13/30 [27.4%, 60.8%] |
| EG-RF − B-RF | B | +1.80 | −1.21 | 9/10 | 4/10 |
| EG-RF − RW-RF | A | −0.62 | +0.71 | 4/30 [5.3%, 29.7%] | 4/30 [5.3%, 29.7%] |
| EG-RF − RW-RF | B | −0.28 | +0.07 | 3/10 | 1/10 |

## C5 · Postprocessors versus their own parents

Each comparison links to its original A report. The A and B rows have separate matched denominators.

| Comparison | Design | Pairs | BA | A fixed test | A combined or B splits | EO gap | A fixed test | A combined or B splits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [CEO(B-LR) − B-LR](compas-a-c5-ceo-b-lr.md) | A | 30/30 | −0.79 | Fixed | [−1.60, −0.02] | +10.82 | Fixed | [+6.70, +15.46] |
| [CEO(B-LR) − B-LR](compas-a-c5-ceo-b-lr.md) | B | 10/10 | −0.88 | — | [−1.54, −0.38] | +1.94 | — | [−2.24, +6.03] |
| [TO(B-LR) − B-LR](compas-a-c5-to-b-lr.md) | A | 30/30 | −1.75 | Fixed | [−3.05, −0.46] | −15.15 | Fixed | [−19.23, −4.97] |
| [TO(B-LR) − B-LR](compas-a-c5-to-b-lr.md) | B | 10/10 | −3.00 | — | [−3.95, −1.98] | −17.04 | — | [−19.92, −13.88] |
| [CEO(RW-LR) − RW-LR](compas-a-c5-ceo-rw-lr.md) | A | 30/30 | −0.05 | Fixed | [−0.62, +0.50] | +0.28 | Fixed | [−4.38, +5.67] |
| [CEO(RW-LR) − RW-LR](compas-a-c5-ceo-rw-lr.md) | B | 10/10 | −1.48 | — | [−2.36, −0.68] | +2.97 | — | [+0.46, +5.53] |
| [TO(RW-LR) − RW-LR](compas-a-c5-to-rw-lr.md) | A | 30/30 | +0.02 | Fixed | [−0.95, +1.00] | −1.01 | Fixed | [−2.76, +1.89] |
| [TO(RW-LR) − RW-LR](compas-a-c5-to-rw-lr.md) | B | 10/10 | −2.15 | — | [−3.17, −1.02] | −0.38 | — | [−2.56, +2.24] |
| [CEO(B-RF) − B-RF](compas-a-c5-ceo-b-rf.md) | A | 30/30 | −0.09 | [−0.14, −0.05] | [−0.70, +0.49] | +5.50 | [+5.24, +5.79] | [+2.58, +8.51] |
| [CEO(B-RF) − B-RF](compas-a-c5-ceo-b-rf.md) | B | 10/10 | −0.73 | — | [−1.09, −0.39] | −1.06 | — | [−4.50, +2.57] |
| [TO(B-RF) − B-RF](compas-a-c5-to-b-rf.md) | A | 30/30 | −1.21 | [−1.62, −0.82] | [−2.47, +0.04] | −5.52 | [−6.24, −4.76] | [−9.83, +4.41] |
| [TO(B-RF) − B-RF](compas-a-c5-to-b-rf.md) | B | 10/10 | −2.41 | — | [−3.33, −1.57] | −6.98 | — | [−9.22, −4.59] |
| [CEO(RW-RF) − RW-RF](compas-a-c5-ceo-rw-rf.md) | A | 30/30 | −0.01 | [−0.06, +0.04] | [−0.47, +0.44] | +3.40 | [+2.90, +3.89] | [−2.39, +5.22] |
| [CEO(RW-RF) − RW-RF](compas-a-c5-ceo-rw-rf.md) | B | 10/10 | −1.10 | — | [−1.81, −0.43] | −1.84 | — | [−5.00, +1.17] |
| [TO(RW-RF) − RW-RF](compas-a-c5-to-rw-rf.md) | A | 30/30 | −1.87 | [−2.40, −1.38] | [−3.35, −0.43] | −1.29 | [−2.06, −0.46] | [−6.51, +3.87] |
| [TO(RW-RF) − RW-RF](compas-a-c5-to-rw-rf.md) | B | 10/10 | −2.48 | — | [−3.75, −1.49] | −2.90 | — | [−5.77, −0.07] |
| [CEO(NN) − NN](compas-a-c5-ceo-nn.md) | A | 30/30 | −0.48 | [−0.54, −0.42] | [−1.10, +0.11] | +7.01 | [+6.65, +7.42] | [+3.85, +10.55] |
| [CEO(NN) − NN](compas-a-c5-ceo-nn.md) | B | 10/10 | −1.04 | — | [−1.93, −0.34] | −1.66 | — | [−4.85, +1.67] |
| [TO(NN) − NN](compas-a-c5-to-nn.md) | A | 30/30 | −1.60 | [−1.86, −1.35] | [−2.87, −0.34] | −16.70 | [−17.43, −15.95] | [−22.15, −7.01] |
| [TO(NN) − NN](compas-a-c5-to-nn.md) | B | 10/10 | −1.94 | — | [−2.76, −1.22] | −17.42 | — | [−19.37, −15.27] |
| [CEO(ADB) − ADB](compas-a-c5-ceo-adb.md) | A | 30/30 | −1.18 | [−1.83, −0.77] | [−2.07, −0.41] | +9.09 | [+5.51, +11.87] | [+4.53, +13.48] |
| [CEO(ADB) − ADB](compas-a-c5-ceo-adb.md) | B | 10/10 | −1.60 | — | [−2.53, −0.80] | −5.51 | — | [−8.53, −2.18] |
| [TO(ADB) − ADB](compas-a-c5-to-adb.md) | A | 30/30 | −0.64 | [−1.43, +0.32] | [−1.97, +0.71] | −18.09 | [−23.56, −13.52] | [−24.17, −8.93] |
| [TO(ADB) − ADB](compas-a-c5-to-adb.md) | B | 10/10 | −1.86 | — | [−2.70, −1.20] | −19.70 | — | [−22.08, −17.30] |

### Group recall and events

Joint improvement requires a strictly smaller gap and a BA loss of at most two points or a gain. Recall loss means either group’s recall fell by more than two points. Both events can occur together. The two-point margin is a study choice. A reports Wilson 95% intervals for variable paths. B frequencies describe overlapping splits.

Recall columns give mean differences on the matched blocks. Event columns give counts and, where applicable, intervals for the event rate.

| Comparison | Design | Group 0 recall | Group 1 recall | Joint | Recall loss |
| --- | --- | ---: | ---: | ---: | ---: |
| CEO(B-LR) − B-LR | A | 0.00 | +4.38 | No · fixed | No · fixed |
| CEO(B-LR) − B-LR | B | +0.91 | +1.48 | 3/10 | 0/10 |
| TO(B-LR) − B-LR | A | +3.43 | −11.78 | Yes · fixed | Yes · fixed |
| TO(B-LR) − B-LR | B | +3.45 | −6.99 | 3/10 | 7/10 |
| CEO(RW-LR) − RW-LR | A | 0.00 | +3.03 | No · fixed | No · fixed |
| CEO(RW-LR) − RW-LR | B | +2.28 | +0.71 | 2/10 | 0/10 |
| TO(RW-LR) − RW-LR | A | −2.02 | −1.01 | Yes · fixed | Yes · fixed |
| TO(RW-LR) − RW-LR | B | −2.24 | +2.70 | 2/10 | 6/10 |
| CEO(B-RF) − B-RF | A | 0.00 | +3.87 | 0/30 [0.0%, 11.4%] | 0/30 [0.0%, 11.4%] |
| CEO(B-RF) − B-RF | B | +1.66 | +1.28 | 6/10 | 0/10 |
| TO(B-RF) − B-RF | A | +6.99 | +1.00 | 25/30 [66.4%, 92.7%] | 6/30 [9.5%, 37.3%] |
| TO(B-RF) − B-RF | B | +9.98 | +4.17 | 4/10 | 2/10 |
| CEO(RW-RF) − RW-RF | A | 0.00 | +2.65 | 0/30 [0.0%, 11.4%] | 0/30 [0.0%, 11.4%] |
| CEO(RW-RF) − RW-RF | B | +2.65 | +1.04 | 3/10 | 0/10 |
| TO(RW-RF) − RW-RF | A | +4.67 | +4.05 | 18/30 [42.3%, 75.4%] | 5/30 [7.3%, 33.6%] |
| TO(RW-RF) − RW-RF | B | +5.92 | +3.16 | 2/10 | 2/10 |
| CEO(NN) − NN | A | 0.00 | +3.02 | 0/30 [0.0%, 11.4%] | 0/30 [0.0%, 11.4%] |
| CEO(NN) − NN | B | +1.60 | +0.57 | 5/10 | 0/10 |
| TO(NN) − NN | A | +4.07 | −12.03 | 21/30 [52.1%, 83.3%] | 30/30 [88.6%, 100.0%] |
| TO(NN) − NN | B | +5.72 | −7.26 | 6/10 | 8/10 |
| CEO(ADB) − ADB | A | +0.44 | +4.57 | 1/30 [0.6%, 16.7%] | 0/30 [0.0%, 11.4%] |
| CEO(ADB) − ADB | B | +3.23 | +0.20 | 6/10 | 0/10 |
| TO(ADB) − ADB | A | +2.43 | −6.64 | 24/30 [62.7%, 90.5%] | 30/30 [88.6%, 100.0%] |
| TO(ADB) − ADB | B | +4.06 | −9.78 | 7/10 | 8/10 |

## C6 · Calibrated equalized odds versus threshold optimization

Each comparison links to its original A report. The A and B rows have separate matched denominators.

| Comparison | Design | Pairs | BA | A fixed test | A combined or B splits | EO gap | A fixed test | A combined or B splits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [CEO(B-LR) − TO(B-LR)](compas-a-c6-b-lr.md) | A | 30/30 | +0.96 | Fixed | [−0.51, +2.43] | +25.98 | Fixed | [+15.87, +30.93] |
| [CEO(B-LR) − TO(B-LR)](compas-a-c6-b-lr.md) | B | 10/10 | +2.12 | — | [+1.15, +3.14] | +18.99 | — | [+14.24, +23.26] |
| [CEO(RW-LR) − TO(RW-LR)](compas-a-c6-rw-lr.md) | A | 30/30 | −0.07 | Fixed | [−1.18, +1.03] | +1.29 | Fixed | [−3.91, +6.52] |
| [CEO(RW-LR) − TO(RW-LR)](compas-a-c6-rw-lr.md) | B | 10/10 | +0.67 | — | [−0.23, +1.63] | +3.36 | — | [+1.19, +5.56] |
| [CEO(B-RF) − TO(B-RF)](compas-a-c6-b-rf.md) | A | 30/30 | +1.12 | [+0.72, +1.53] | [−0.25, +2.49] | +11.01 | [+10.19, +11.81] | [+0.21, +15.83] |
| [CEO(B-RF) − TO(B-RF)](compas-a-c6-b-rf.md) | B | 10/10 | +1.68 | — | [+0.91, +2.63] | +5.92 | — | [+2.47, +9.38] |
| [CEO(RW-RF) − TO(RW-RF)](compas-a-c6-rw-rf.md) | A | 30/30 | +1.86 | [+1.37, +2.39] | [+0.39, +3.39] | +4.68 | [+3.77, +5.57] | [−4.58, +10.08] |
| [CEO(RW-RF) − TO(RW-RF)](compas-a-c6-rw-rf.md) | B | 10/10 | +1.38 | — | [+0.41, +2.84] | +1.06 | — | [−2.17, +4.74] |
| [CEO(NN) − TO(NN)](compas-a-c6-nn.md) | A | 30/30 | +1.13 | [+0.85, +1.41] | [−0.22, +2.51] | +23.71 | [+22.74, +24.69] | [+14.10, +29.46] |
| [CEO(NN) − TO(NN)](compas-a-c6-nn.md) | B | 10/10 | +0.90 | — | [−0.11, +1.77] | +15.77 | — | [+11.99, +19.56] |
| [CEO(ADB) − TO(ADB)](compas-a-c6-adb.md) | A | 30/30 | −0.54 | [−2.02, +0.59] | [−2.36, +1.13] | +27.18 | [+23.52, +32.34] | [+18.04, +33.22] |
| [CEO(ADB) − TO(ADB)](compas-a-c6-adb.md) | B | 10/10 | +0.25 | — | [−0.63, +1.01] | +14.20 | — | [+10.78, +17.68] |

### Group recall and events

Joint improvement requires a strictly smaller gap and a BA loss of at most two points or a gain. Recall loss means either group’s recall fell by more than two points. Both events can occur together. The two-point margin is a study choice. A reports Wilson 95% intervals for variable paths. B frequencies describe overlapping splits.

Recall columns give mean differences on the matched blocks. Event columns give counts and, where applicable, intervals for the event rate.

| Comparison | Design | Group 0 recall | Group 1 recall | Joint | Recall loss |
| --- | --- | ---: | ---: | ---: | ---: |
| CEO(B-LR) − TO(B-LR) | A | −3.43 | +16.16 | No · fixed | Yes · fixed |
| CEO(B-LR) − TO(B-LR) | B | −2.55 | +8.47 | 0/10 | 6/10 |
| CEO(RW-LR) − TO(RW-LR) | A | +2.02 | +4.04 | No · fixed | No · fixed |
| CEO(RW-LR) − TO(RW-LR) | B | +4.53 | −1.99 | 2/10 | 5/10 |
| CEO(B-RF) − TO(B-RF) | A | −6.99 | +2.87 | 0/30 [0.0%, 11.4%] | 26/30 [70.3%, 94.7%] |
| CEO(B-RF) − TO(B-RF) | B | −8.32 | −2.89 | 2/10 | 9/10 |
| CEO(RW-RF) − TO(RW-RF) | A | −4.67 | −1.40 | 1/30 [0.6%, 16.7%] | 22/30 [55.6%, 85.8%] |
| CEO(RW-RF) − TO(RW-RF) | B | −3.27 | −2.12 | 5/10 | 8/10 |
| CEO(NN) − TO(NN) | A | −4.07 | +15.05 | 0/30 [0.0%, 11.4%] | 27/30 [74.4%, 96.5%] |
| CEO(NN) − TO(NN) | B | −4.12 | +7.84 | 0/10 | 5/10 |
| CEO(ADB) − TO(ADB) | A | −1.99 | +11.21 | 0/30 [0.0%, 11.4%] | 24/30 [62.7%, 90.5%] |
| CEO(ADB) − TO(ADB) | B | −0.83 | +9.99 | 0/10 | 4/10 |

## Reproduction

Run in the reference environment with the linked A comparisons, A reliability, F1 and B reports. The first command verifies the stored evidence, replays fixed-test and split draws and checks the A combined intervals against the original reports. The second redraws F4. No fitting is required.

~~~powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_t5
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_f4
~~~
