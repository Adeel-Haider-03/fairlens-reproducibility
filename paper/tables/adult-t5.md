# Adult Census · Table T5 and Figure F4

[Overview](experiment-t5.md) · [Figure F4](../figures/adult-f4.png) · [Evidence](adult-t5-2b21ac7e2144afe1.json) · [All A results](adult-a-f1.md) · [A events](adult-a-reliability.md) · [All B results](adult-b.md)

All differences are first minus second in percentage points. Higher balanced accuracy (BA) and a lower equalized-odds gap (EO gap) favor the first system. The gap is the larger absolute group difference in true-positive or false-positive rates.

A varies 30 training seeds on split s0. The fixed-test interval resamples seed pairs. The combined interval also resamples the same test observations for all runs in a draw, within group and outcome, keeping Adult duplicate blocks together. B varies ten splits at training seed 1000. Its interval resamples paired splits conditional on the dataset and partition procedure. The test sets overlap. Both designs use prediction seed 3000 and share s0 at training seed 1000. Each interval is pointwise 95% from 10,000 percentile bootstrap draws (PCG64, seed 4000).

B and RW inside a model name mean baseline and reweighted training. LR is logistic regression, RF random forest, NN the neural control and ADB adversarial debiasing. EG is Exponentiated Gradient. CEO is calibrated equalized odds and TO is threshold optimization. Parentheses identify the fitted parent.

A dagger (†) marks a valid-only estimate conditional on successful pairs. Fixed indicates one conditional value for two verified training-seed-invariant logistic paths on the fixed test. A combined intervals still include variation from resampling the test rows.

![Adult Census paired means and intervals by training seed and split](../figures/adult-f4.png)

## C4 · Exponentiated Gradient within family

Each comparison links to its original A report. The A and B rows have separate matched denominators.

| Comparison | Design | Pairs | BA | A fixed test | A combined or B splits | EO gap | A fixed test | A combined or B splits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [EG-LR − B-LR](adult-a-c4-eg-lr-b.md) | A | 30/30 | −0.60 | Fixed | [−0.88, −0.32] | −4.80 | Fixed | [−7.39, −2.61] |
| [EG-LR − B-LR](adult-a-c4-eg-lr-b.md) | B | 10/10 | −0.27 | — | [−0.38, −0.16] | −3.09 | — | [−5.71, −0.41] |
| [EG-LR − RW-LR](adult-a-c4-eg-lr-rw.md) | A | 30/30 | −0.37 | Fixed | [−0.73, −0.01] | +8.84 | Fixed | [−2.15, +12.79] |
| [EG-LR − RW-LR](adult-a-c4-eg-lr-rw.md) | B | 10/10 | +0.07 | — | [−0.10, +0.23] | −1.50 | — | [−4.63, +2.33] |
| [EG-RF − B-RF](adult-a-c4-eg-rf-b.md) | A | 30/30 | −0.24 | [−0.31, −0.16] | [−0.37, −0.11] | −0.03 | [−0.43, +0.36] | [−0.67, +0.69] |
| [EG-RF − B-RF](adult-a-c4-eg-rf-b.md) | B | 10/10 | −0.27 | — | [−0.41, −0.13] | +0.37 | — | [−0.18, +0.95] |
| [EG-RF − RW-RF](adult-a-c4-eg-rf-rw.md) | A | 30/30 | −0.21 | [−0.29, −0.13] | [−0.36, −0.07] | +0.25 | [−0.25, +0.75] | [−0.62, +1.17] |
| [EG-RF − RW-RF](adult-a-c4-eg-rf-rw.md) | B | 10/10 | −0.32 | — | [−0.45, −0.20] | +0.48 | — | [−0.29, +1.26] |

### Group recall and events

Joint improvement requires a strictly smaller gap and a BA loss of at most two points or a gain. Recall loss means either group’s recall fell by more than two points. Both events can occur together. The two-point margin is a study choice. A reports Wilson 95% intervals for variable paths. B frequencies describe overlapping splits.

Recall columns give mean differences on the matched blocks. Event columns give counts and, where applicable, intervals for the event rate.

| Comparison | Design | Group 0 recall | Group 1 recall | Joint | Recall loss |
| --- | --- | ---: | ---: | ---: | ---: |
| EG-LR − B-LR | A | +3.24 | −1.56 | Yes · fixed | No · fixed |
| EG-LR − B-LR | B | +7.27 | −1.29 | 8/10 | 0/10 |
| EG-LR − RW-LR | A | −9.26 | +0.38 | No · fixed | Yes · fixed |
| EG-LR − RW-LR | B | −4.81 | +0.76 | 8/10 | 9/10 |
| EG-RF − B-RF | A | −0.77 | −0.80 | 16/30 [36.1%, 69.8%] | 3/30 [3.5%, 25.6%] |
| EG-RF − B-RF | B | −1.67 | −0.77 | 5/10 | 5/10 |
| EG-RF − RW-RF | A | −1.00 | −0.75 | 13/30 [27.4%, 60.8%] | 5/30 [7.3%, 33.6%] |
| EG-RF − RW-RF | B | −2.41 | −0.91 | 3/10 | 6/10 |

## C5 · Postprocessors versus their own parents

Each comparison links to its original A report. The A and B rows have separate matched denominators.

| Comparison | Design | Pairs | BA | A fixed test | A combined or B splits | EO gap | A fixed test | A combined or B splits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [CEO(B-LR) − B-LR](adult-a-c5-ceo-b-lr.md) | A | 30/30 | −1.15 | Fixed | [−1.44, −0.87] | +29.63 | Fixed | [+23.61, +35.65] |
| [CEO(B-LR) − B-LR](adult-a-c5-ceo-b-lr.md) | B | 10/10 | −1.36 | — | [−1.47, −1.24] | +33.55 | — | [+31.02, +36.02] |
| [TO(B-LR) − B-LR](adult-a-c5-to-b-lr.md) | A | 30/30 | +0.32 | Fixed | [+0.01, +0.62] | −14.40 | Fixed | [−18.61, −3.14] |
| [TO(B-LR) − B-LR](adult-a-c5-to-b-lr.md) | B | 10/10 | −0.15 | — | [−0.55, +0.18] | −3.76 | — | [−7.10, −0.65] |
| [CEO(RW-LR) − RW-LR](adult-a-c5-ceo-rw-lr.md) | A | 30/30 | −1.28 | Fixed | [−1.58, −0.98] | +32.54 | Fixed | [+23.00, +36.83] |
| [CEO(RW-LR) − RW-LR](adult-a-c5-ceo-rw-lr.md) | B | 10/10 | −1.39 | — | [−1.49, −1.28] | +23.59 | — | [+18.79, +28.10] |
| [TO(RW-LR) − RW-LR](adult-a-c5-to-rw-lr.md) | A | 30/30 | +1.39 | Fixed | [+0.89, +1.91] | −0.64 | Fixed | [−4.68, +4.31] |
| [TO(RW-LR) − RW-LR](adult-a-c5-to-rw-lr.md) | B | 10/10 | +0.30 | — | [−0.29, +0.84] | −2.65 | — | [−5.16, +0.57] |
| [CEO(B-RF) − B-RF](adult-a-c5-ceo-b-rf.md) | A | 30/30 | −1.32 | [−1.33, −1.31] | [−1.61, −1.05] | +32.93 | [+32.70, +33.18] | [+27.01, +38.21] |
| [CEO(B-RF) − B-RF](adult-a-c5-ceo-b-rf.md) | B | 10/10 | −1.34 | — | [−1.43, −1.27] | +31.50 | — | [+29.21, +33.34] |
| [TO(B-RF) − B-RF](adult-a-c5-to-b-rf.md) | A | 30/30 | −1.71 | [−2.09, −1.35] | [−2.21, −1.25] | −6.69 | [−7.30, −6.11] | [−11.33, +2.44] |
| [TO(B-RF) − B-RF](adult-a-c5-to-b-rf.md) | B | 10/10 | −2.36 | — | [−2.74, −2.04] | −1.94 | — | [−3.66, −0.49] |
| [CEO(RW-RF) − RW-RF](adult-a-c5-ceo-rw-rf.md) | A | 30/30 | −1.33 | [−1.34, −1.32] | [−1.62, −1.05] | +33.04 | [+32.79, +33.30] | [+27.11, +38.18] |
| [CEO(RW-RF) − RW-RF](adult-a-c5-ceo-rw-rf.md) | B | 10/10 | −1.37 | — | [−1.47, −1.30] | +31.71 | — | [+28.84, +33.87] |
| [TO(RW-RF) − RW-RF](adult-a-c5-to-rw-rf.md) | A | 30/30 | −1.99 | [−2.39, −1.61] | [−2.52, −1.50] | −6.75 | [−7.35, −6.14] | [−10.89, +1.99] |
| [TO(RW-RF) − RW-RF](adult-a-c5-to-rw-rf.md) | B | 10/10 | −2.16 | — | [−2.79, −1.66] | −2.32 | — | [−4.36, −0.43] |
| [CEO(NN) − NN](adult-a-c5-ceo-nn.md) | A | 30/30 | −1.25 | [−1.27, −1.22] | [−1.53, −0.97] | +31.19 | [+30.59, +31.76] | [+25.45, +36.95] |
| [CEO(NN) − NN](adult-a-c5-ceo-nn.md) | B | 10/10 | −1.34 | — | [−1.44, −1.25] | +32.76 | — | [+30.88, +34.78] |
| [TO(NN) − NN](adult-a-c5-to-nn.md) | A | 30/30 | −1.34 | [−1.73, −0.95] | [−1.86, −0.84] | −9.03 | [−9.77, −8.27] | [−15.75, +2.35] |
| [TO(NN) − NN](adult-a-c5-to-nn.md) | B | 10/10 | −1.47 | — | [−2.13, −0.86] | −2.49 | — | [−5.23, +0.61] |
| [CEO(ADB) − ADB](adult-a-c5-ceo-adb.md) | A | 30/30 | −1.46 | [−1.48, −1.44] | [−1.75, −1.17] | +16.83 | [+14.42, +19.31] | [+6.37, +27.04] |
| [CEO(ADB) − ADB](adult-a-c5-ceo-adb.md) | B | 10/10 | −1.44 | — | [−1.55, −1.35] | +31.57 | — | [+28.16, +35.14] |
| [TO(ADB) − ADB](adult-a-c5-to-adb.md) | A | 30/30 | −0.28 | [−0.80, +0.21] | [−0.83, +0.25] | −8.74 | [−9.98, −7.47] | [−11.20, −1.43] |
| [TO(ADB) − ADB](adult-a-c5-to-adb.md) | B | 10/10 | −1.17 | — | [−2.18, −0.09] | +0.02 | — | [−2.33, +2.59] |

### Group recall and events

Joint improvement requires a strictly smaller gap and a BA loss of at most two points or a gain. Recall loss means either group’s recall fell by more than two points. Both events can occur together. The two-point margin is a study choice. A reports Wilson 95% intervals for variable paths. B frequencies describe overlapping splits.

Recall columns give mean differences on the matched blocks. Event columns give counts and, where applicable, intervals for the event rate.

| Comparison | Design | Group 0 recall | Group 1 recall | Joint | Recall loss |
| --- | --- | ---: | ---: | ---: | ---: |
| CEO(B-LR) − B-LR | A | −29.63 | 0.00 | No · fixed | Yes · fixed |
| CEO(B-LR) − B-LR | B | −33.89 | 0.00 | 0/10 | 10/10 |
| TO(B-LR) − B-LR | A | +14.35 | −0.05 | Yes · fixed | No · fixed |
| TO(B-LR) − B-LR | B | +7.22 | −0.47 | 8/10 | 2/10 |
| CEO(RW-LR) − RW-LR | A | −33.33 | 0.00 | No · fixed | Yes · fixed |
| CEO(RW-LR) − RW-LR | B | −36.48 | 0.00 | 0/10 | 10/10 |
| TO(RW-LR) − RW-LR | A | +5.56 | +4.57 | Yes · fixed | No · fixed |
| TO(RW-LR) − RW-LR | B | −4.81 | +2.05 | 9/10 | 7/10 |
| CEO(B-RF) − B-RF | A | −32.93 | 0.00 | 0/30 [0.0%, 11.4%] | 30/30 [88.6%, 100.0%] |
| CEO(B-RF) − B-RF | B | −33.19 | 0.00 | 0/10 | 10/10 |
| TO(B-RF) − B-RF | A | +4.23 | −5.69 | 21/30 [52.1%, 83.3%] | 29/30 [83.3%, 99.4%] |
| TO(B-RF) − B-RF | B | −3.33 | −6.98 | 2/10 | 10/10 |
| CEO(RW-RF) − RW-RF | A | −33.04 | 0.00 | 0/30 [0.0%, 11.4%] | 30/30 [88.6%, 100.0%] |
| CEO(RW-RF) − RW-RF | B | −33.89 | 0.00 | 0/10 | 10/10 |
| TO(RW-RF) − RW-RF | A | +2.58 | −6.53 | 18/30 [42.3%, 75.4%] | 29/30 [83.3%, 99.4%] |
| TO(RW-RF) − RW-RF | B | −2.69 | −6.15 | 6/10 | 10/10 |
| CEO(NN) − NN | A | −31.19 | 0.00 | 0/30 [0.0%, 11.4%] | 30/30 [88.6%, 100.0%] |
| CEO(NN) − NN | B | −33.43 | 0.00 | 0/10 | 10/10 |
| TO(NN) − NN | A | +10.19 | −5.02 | 20/30 [48.8%, 80.8%] | 26/30 [70.3%, 94.7%] |
| TO(NN) − NN | B | +2.50 | −4.41 | 5/10 | 8/10 |
| CEO(ADB) − ADB | A | −38.24 | 0.00 | 0/30 [0.0%, 11.4%] | 30/30 [88.6%, 100.0%] |
| CEO(ADB) − ADB | B | −36.90 | 0.00 | 0/10 | 10/10 |
| TO(ADB) − ADB | A | −8.53 | +0.09 | 27/30 [74.4%, 96.5%] | 27/30 [74.4%, 96.5%] |
| TO(ADB) − ADB | B | −4.40 | −2.64 | 2/10 | 7/10 |

## C6 · Calibrated equalized odds versus threshold optimization

Each comparison links to its original A report. The A and B rows have separate matched denominators.

| Comparison | Design | Pairs | BA | A fixed test | A combined or B splits | EO gap | A fixed test | A combined or B splits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [CEO(B-LR) − TO(B-LR)](adult-a-c6-b-lr.md) | A | 30/30 | −1.47 | Fixed | [−1.83, −1.11] | +44.03 | Fixed | [+34.54, +47.69] |
| [CEO(B-LR) − TO(B-LR)](adult-a-c6-b-lr.md) | B | 10/10 | −1.21 | — | [−1.60, −0.77] | +37.32 | — | [+34.07, +40.23] |
| [CEO(RW-LR) − TO(RW-LR)](adult-a-c6-rw-lr.md) | A | 30/30 | −2.67 | Fixed | [−3.23, −2.12] | +33.17 | Fixed | [+22.96, +37.73] |
| [CEO(RW-LR) − TO(RW-LR)](adult-a-c6-rw-lr.md) | B | 10/10 | −1.69 | — | [−2.27, −1.06] | +26.24 | — | [+22.59, +29.56] |
| [CEO(B-RF) − TO(B-RF)](adult-a-c6-b-rf.md) | A | 30/30 | +0.39 | [+0.03, +0.76] | [−0.16, +0.96] | +39.62 | [+39.11, +40.15] | [+29.98, +44.43] |
| [CEO(B-RF) − TO(B-RF)](adult-a-c6-b-rf.md) | B | 10/10 | +1.02 | — | [+0.71, +1.40] | +33.44 | — | [+30.13, +36.38] |
| [CEO(RW-RF) − TO(RW-RF)](adult-a-c6-rw-rf.md) | A | 30/30 | +0.66 | [+0.28, +1.06] | [+0.10, +1.27] | +39.79 | [+39.19, +40.37] | [+30.32, +44.35] |
| [CEO(RW-RF) − TO(RW-RF)](adult-a-c6-rw-rf.md) | B | 10/10 | +0.79 | — | [+0.28, +1.43] | +34.03 | — | [+31.11, +36.66] |
| [CEO(NN) − TO(NN)](adult-a-c6-nn.md) | A | 30/30 | +0.09 | [−0.28, +0.47] | [−0.45, +0.66] | +40.22 | [+39.28, +41.13] | [+30.37, +46.02] |
| [CEO(NN) − TO(NN)](adult-a-c6-nn.md) | B | 10/10 | +0.13 | — | [−0.47, +0.78] | +35.25 | — | [+32.54, +38.13] |
| [CEO(ADB) − TO(ADB)](adult-a-c6-adb.md) | A | 30/30 | −1.18 | [−1.67, −0.66] | [−1.79, −0.55] | +25.56 | [+24.15, +27.09] | [+15.47, +31.40] |
| [CEO(ADB) − TO(ADB)](adult-a-c6-adb.md) | B | 10/10 | −0.28 | — | [−1.31, +0.69] | +31.55 | — | [+28.75, +34.93] |

### Group recall and events

Joint improvement requires a strictly smaller gap and a BA loss of at most two points or a gain. Recall loss means either group’s recall fell by more than two points. Both events can occur together. The two-point margin is a study choice. A reports Wilson 95% intervals for variable paths. B frequencies describe overlapping splits.

Recall columns give mean differences on the matched blocks. Event columns give counts and, where applicable, intervals for the event rate.

| Comparison | Design | Group 0 recall | Group 1 recall | Joint | Recall loss |
| --- | --- | ---: | ---: | ---: | ---: |
| CEO(B-LR) − TO(B-LR) | A | −43.98 | +0.05 | No · fixed | Yes · fixed |
| CEO(B-LR) − TO(B-LR) | B | −41.11 | +0.47 | 0/10 | 10/10 |
| CEO(RW-LR) − TO(RW-LR) | A | −38.89 | −4.57 | No · fixed | Yes · fixed |
| CEO(RW-LR) − TO(RW-LR) | B | −31.67 | −2.05 | 0/10 | 10/10 |
| CEO(B-RF) − TO(B-RF) | A | −37.16 | +5.69 | 0/30 [0.0%, 11.4%] | 30/30 [88.6%, 100.0%] |
| CEO(B-RF) − TO(B-RF) | B | −29.86 | +6.98 | 0/10 | 10/10 |
| CEO(RW-RF) − TO(RW-RF) | A | −35.62 | +6.53 | 0/30 [0.0%, 11.4%] | 30/30 [88.6%, 100.0%] |
| CEO(RW-RF) − TO(RW-RF) | B | −31.20 | +6.15 | 0/10 | 10/10 |
| CEO(NN) − TO(NN) | A | −41.37 | +5.02 | 0/30 [0.0%, 11.4%] | 30/30 [88.6%, 100.0%] |
| CEO(NN) − TO(NN) | B | −35.93 | +4.41 | 0/10 | 10/10 |
| CEO(ADB) − TO(ADB) | A | −29.71 | −0.09 | 0/30 [0.0%, 11.4%] | 30/30 [88.6%, 100.0%] |
| CEO(ADB) − TO(ADB) | B | −32.50 | +2.64 | 0/10 | 10/10 |

## Reproduction

Run in the reference environment with the linked A comparisons, A reliability, F1 and B reports. The first command verifies the stored evidence, replays fixed-test and split draws and checks the A combined intervals against the original reports. The second redraws F4. No fitting is required.

~~~powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_t5
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_f4
~~~
