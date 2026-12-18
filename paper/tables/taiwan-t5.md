# Taiwan Credit · Table T5 and Figure F4

[Overview](experiment-t5.md) · [Figure F4](../figures/taiwan-f4.png) · [Evidence](taiwan-t5-230b2ba19421f503.json) · [All A results](taiwan-a-f1.md) · [A events](taiwan-a-reliability.md) · [All B results](taiwan-b.md)

All differences are first minus second in percentage points. Higher balanced accuracy (BA) and a lower equalized-odds gap (EO gap) favor the first system. The gap is the larger absolute group difference in true-positive or false-positive rates.

A varies 30 training seeds on split s0. The fixed-test interval resamples seed pairs. The combined interval also resamples the same test observations for all runs in a draw, within group and outcome, keeping Adult duplicate blocks together. B varies ten splits at training seed 1000. Its interval resamples paired splits conditional on the dataset and partition procedure. The test sets overlap. Both designs use prediction seed 3000 and share s0 at training seed 1000. Each interval is pointwise 95% from 10,000 percentile bootstrap draws (PCG64, seed 4000).

B and RW inside a model name mean baseline and reweighted training. LR is logistic regression, RF random forest, NN the neural control and ADB adversarial debiasing. EG is Exponentiated Gradient. CEO is calibrated equalized odds and TO is threshold optimization. Parentheses identify the fitted parent.

A dagger (†) marks a valid-only estimate conditional on successful pairs. Fixed indicates one conditional value for two verified training-seed-invariant logistic paths on the fixed test. A combined intervals still include variation from resampling the test rows.

![Taiwan Credit paired means and intervals by training seed and split](../figures/taiwan-f4.png)

## C4 · Exponentiated Gradient within family

Each comparison links to its original A report. The A and B rows have separate matched denominators.

| Comparison | Design | Pairs | BA | A fixed test | A combined or B splits | EO gap | A fixed test | A combined or B splits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [EG-LR − B-LR](taiwan-a-c4-eg-lr-b.md) | A | 30/30 | −0.14 | Fixed | [−0.43, +0.14] | −2.23 | Fixed | [−3.32, +1.03] |
| [EG-LR − B-LR](taiwan-a-c4-eg-lr-b.md) | B | 10/10 | −0.17 | — | [−0.26, −0.08] | −2.56 | — | [−3.36, −1.75] |
| [EG-LR − RW-LR](taiwan-a-c4-eg-lr-rw.md) | A | 30/30 | +0.23 | Fixed | [−0.15, +0.61] | +0.15 | Fixed | [−4.47, +4.79] |
| [EG-LR − RW-LR](taiwan-a-c4-eg-lr-rw.md) | B | 10/10 | −4.6e−05 | — | [−0.08, +0.08] | −0.26 | — | [−1.45, +1.00] |
| [EG-RF − B-RF](taiwan-a-c4-eg-rf-b.md) | A | 30/30 | +0.38 | [+0.29, +0.47] | [+0.22, +0.56] | −0.11 | [−0.43, +0.19] | [−0.63, +0.50] |
| [EG-RF − B-RF](taiwan-a-c4-eg-rf-b.md) | B | 10/10 | +0.31 | — | [+0.16, +0.46] | +0.28 | — | [−0.19, +0.77] |
| [EG-RF − RW-RF](taiwan-a-c4-eg-rf-rw.md) | A | 30/30 | +0.35 | [+0.25, +0.46] | [+0.15, +0.56] | +0.22 | [−0.08, +0.52] | [−0.50, +0.92] |
| [EG-RF − RW-RF](taiwan-a-c4-eg-rf-rw.md) | B | 10/10 | +0.15 | — | [−0.02, +0.35] | −0.07 | — | [−0.71, +0.52] |

### Group recall and events

Joint improvement requires a strictly smaller gap and a BA loss of at most two points or a gain. Recall loss means either group’s recall fell by more than two points. Both events can occur together. The two-point margin is a study choice. A reports Wilson 95% intervals for variable paths. B frequencies describe overlapping splits.

Recall columns give mean differences on the matched blocks. Event columns give counts and, where applicable, intervals for the event rate.

| Comparison | Design | Group 0 recall | Group 1 recall | Joint | Recall loss |
| --- | --- | ---: | ---: | ---: | ---: |
| EG-LR − B-LR | A | −0.17 | +0.33 | Yes · fixed | No · fixed |
| EG-LR − B-LR | B | −0.24 | +0.60 | 10/10 | 0/10 |
| EG-LR − RW-LR | A | +0.38 | −0.22 | No · fixed | No · fixed |
| EG-LR − RW-LR | B | +0.18 | −0.26 | 5/10 | 0/10 |
| EG-RF − B-RF | A | −0.28 | −0.29 | 16/30 [36.1%, 69.8%] | 0/30 [0.0%, 11.4%] |
| EG-RF − B-RF | B | −0.31 | −0.40 | 5/10 | 0/10 |
| EG-RF − RW-RF | A | −0.21 | −0.33 | 11/30 [21.9%, 54.5%] | 0/30 [0.0%, 11.4%] |
| EG-RF − RW-RF | B | −0.23 | −0.50 | 4/10 | 0/10 |

## C5 · Postprocessors versus their own parents

Each comparison links to its original A report. The A and B rows have separate matched denominators.

| Comparison | Design | Pairs | BA | A fixed test | A combined or B splits | EO gap | A fixed test | A combined or B splits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [CEO(B-LR) − B-LR](taiwan-a-c5-ceo-b-lr.md) | A | 30/30 | −2.99 | Fixed | [−3.67, −2.35] | +11.70 | Fixed | [+9.18, +13.83] |
| [CEO(B-LR) − B-LR](taiwan-a-c5-ceo-b-lr.md) | B | 10/10 | −3.79 | — | [−4.06, −3.52] | +14.84 | — | [+13.82, +15.86] |
| [TO(B-LR) − B-LR](taiwan-a-c5-to-b-lr.md) | A | 30/30 | +4.94 | Fixed | [+3.95, +5.96] | −2.66 | Fixed | [−7.00, +5.02] |
| [TO(B-LR) − B-LR](taiwan-a-c5-to-b-lr.md) | B | 10/10 | +3.81 | — | [+2.98, +4.52] | −2.17 | — | [−3.90, −0.37] |
| [CEO(RW-LR) − RW-LR](taiwan-a-c5-ceo-rw-lr.md) | A | 30/30 | −2.09 | Fixed | [−2.65, −1.55] | +4.32 | Fixed | [−4.44, +8.91] |
| [CEO(RW-LR) − RW-LR](taiwan-a-c5-ceo-rw-lr.md) | B | 10/10 | −2.75 | — | [−3.06, −2.44] | +6.45 | — | [+4.37, +8.65] |
| [TO(RW-LR) − RW-LR](taiwan-a-c5-to-rw-lr.md) | A | 30/30 | +5.26 | Fixed | [+4.23, +6.30] | −0.63 | Fixed | [−3.41, +3.26] |
| [TO(RW-LR) − RW-LR](taiwan-a-c5-to-rw-lr.md) | B | 10/10 | +4.13 | — | [+3.30, +4.84] | −0.08 | — | [−0.99, +0.90] |
| [CEO(B-RF) − B-RF](taiwan-a-c5-ceo-b-rf.md) | A | 30/30 | −3.23 | [−3.29, −3.17] | [−3.91, −2.56] | +13.68 | [+13.46, +13.90] | [+8.60, +15.53] |
| [CEO(B-RF) − B-RF](taiwan-a-c5-ceo-b-rf.md) | B | 10/10 | −3.78 | — | [−4.14, −3.45] | +15.48 | — | [+13.91, +17.02] |
| [TO(B-RF) − B-RF](taiwan-a-c5-to-b-rf.md) | A | 30/30 | −0.51 | [−0.87, −0.12] | [−0.95, −0.07] | −1.05 | [−1.50, −0.53] | [−3.53, +3.04] |
| [TO(B-RF) − B-RF](taiwan-a-c5-to-b-rf.md) | B | 10/10 | −1.27 | — | [−2.78, +0.18] | −0.99 | — | [−2.39, +0.20] |
| [CEO(RW-RF) − RW-RF](taiwan-a-c5-ceo-rw-rf.md) | A | 30/30 | −3.16 | [−3.24, −3.09] | [−3.85, −2.50] | +13.36 | [+13.06, +13.66] | [+7.59, +15.21] |
| [CEO(RW-RF) − RW-RF](taiwan-a-c5-ceo-rw-rf.md) | B | 10/10 | −3.67 | — | [−3.90, −3.44] | +15.00 | — | [+13.85, +16.06] |
| [TO(RW-RF) − RW-RF](taiwan-a-c5-to-rw-rf.md) | A | 30/30 | +0.05 | [−0.31, +0.41] | [−0.37, +0.48] | −0.74 | [−1.18, −0.29] | [−3.04, +2.81] |
| [TO(RW-RF) − RW-RF](taiwan-a-c5-to-rw-rf.md) | B | 10/10 | −1.15 | — | [−2.62, −0.06] | −0.75 | — | [−1.42, −0.10] |
| [CEO(NN) − NN](taiwan-a-c5-ceo-nn.md) | A | 30/30 | −3.24 | [−3.34, −3.14] | [−3.94, −2.58] | +13.12 | [+12.67, +13.57] | [+5.63, +15.05] |
| [CEO(NN) − NN](taiwan-a-c5-ceo-nn.md) | B | 10/10 | −3.71 | — | [−4.09, −3.36] | +15.07 | — | [+13.69, +16.55] |
| [TO(NN) − NN](taiwan-a-c5-to-nn.md) | A | 30/30 | −0.55 | [−1.08, −0.06] | [−1.14, −0.01] | +0.48 | [+0.17, +0.80] | [−2.83, +2.73] |
| [TO(NN) − NN](taiwan-a-c5-to-nn.md) | B | 10/10 | −0.49 | — | [−1.28, +0.31] | −1.21 | — | [−2.50, +0.06] |
| [CEO(ADB) − ADB](taiwan-a-c5-ceo-adb.md) | A | 30/30 | −2.85 | [−3.27, −2.40] | [−3.55, −2.20] | +10.61 | [+8.44, +12.58] | [+4.92, +13.33] |
| [CEO(ADB) − ADB](taiwan-a-c5-ceo-adb.md) | B | 10/10 | −2.73 | — | [−3.99, −1.55] | +9.97 | — | [+4.30, +15.86] |
| [TO(ADB) − ADB](taiwan-a-c5-to-adb.md) | A | 30/30 | −0.48 | [−0.99, +0.05] | [−1.03, +0.09] | −2.23 | [−3.64, −0.99] | [−4.30, +0.71] |
| [TO(ADB) − ADB](taiwan-a-c5-to-adb.md) | B | 10/10 | −0.30 | — | [−1.10, +0.46] | −5.32 | — | [−8.53, −2.47] |

### Group recall and events

Joint improvement requires a strictly smaller gap and a BA loss of at most two points or a gain. Recall loss means either group’s recall fell by more than two points. Both events can occur together. The two-point margin is a study choice. A reports Wilson 95% intervals for variable paths. B frequencies describe overlapping splits.

Recall columns give mean differences on the matched blocks. Event columns give counts and, where applicable, intervals for the event rate.

| Comparison | Design | Group 0 recall | Group 1 recall | Joint | Recall loss |
| --- | --- | ---: | ---: | ---: | ---: |
| CEO(B-LR) − B-LR | A | +1.05 | 0.00 | No · fixed | No · fixed |
| CEO(B-LR) − B-LR | B | +1.36 | 0.00 | 0/10 | 0/10 |
| TO(B-LR) − B-LR | A | −5.78 | −2.88 | Yes · fixed | Yes · fixed |
| TO(B-LR) − B-LR | B | −4.16 | −2.21 | 8/10 | 10/10 |
| CEO(RW-LR) − RW-LR | A | +0.80 | 0.00 | No · fixed | No · fixed |
| CEO(RW-LR) − RW-LR | B | +1.06 | 0.00 | 0/10 | 0/10 |
| TO(RW-LR) − RW-LR | A | −5.33 | −3.49 | Yes · fixed | Yes · fixed |
| TO(RW-LR) − RW-LR | B | −3.92 | −3.18 | 6/10 | 9/10 |
| CEO(B-RF) − B-RF | A | +2.14 | 0.00 | 0/30 [0.0%, 11.4%] | 0/30 [0.0%, 11.4%] |
| CEO(B-RF) − B-RF | B | +2.24 | 0.00 | 0/10 | 0/10 |
| TO(B-RF) − B-RF | A | −1.15 | +0.60 | 24/30 [62.7%, 90.5%] | 6/30 [9.5%, 37.3%] |
| TO(B-RF) − B-RF | B | −0.67 | +0.87 | 3/10 | 3/10 |
| CEO(RW-RF) − RW-RF | A | +2.13 | 0.00 | 0/30 [0.0%, 11.4%] | 0/30 [0.0%, 11.4%] |
| CEO(RW-RF) − RW-RF | B | +2.15 | 0.00 | 0/10 | 0/10 |
| TO(RW-RF) − RW-RF | A | −1.53 | +0.10 | 22/30 [55.6%, 85.8%] | 11/30 [21.9%, 54.5%] |
| TO(RW-RF) − RW-RF | B | −0.57 | +0.77 | 5/10 | 2/10 |
| CEO(NN) − NN | A | +1.82 | 0.00 | 0/30 [0.0%, 11.4%] | 0/30 [0.0%, 11.4%] |
| CEO(NN) − NN | B | +1.89 | 0.00 | 0/10 | 0/10 |
| TO(NN) − NN | A | −0.79 | +0.51 | 5/30 [7.3%, 33.6%] | 5/30 [7.3%, 33.6%] |
| TO(NN) − NN | B | −1.33 | +0.55 | 6/10 | 3/10 |
| CEO(ADB) − ADB | A | +1.54 | +0.10 | 2/30 [1.8%, 21.3%] | 0/30 [0.0%, 11.4%] |
| CEO(ADB) − ADB | B | +1.34 | +0.16 | 1/10 | 0/10 |
| TO(ADB) − ADB | A | −0.61 | +0.26 | 18/30 [42.3%, 75.4%] | 5/30 [7.3%, 33.6%] |
| TO(ADB) − ADB | B | −0.40 | −0.27 | 7/10 | 5/10 |

## C6 · Calibrated equalized odds versus threshold optimization

Each comparison links to its original A report. The A and B rows have separate matched denominators.

| Comparison | Design | Pairs | BA | A fixed test | A combined or B splits | EO gap | A fixed test | A combined or B splits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [CEO(B-LR) − TO(B-LR)](taiwan-a-c6-b-lr.md) | A | 30/30 | −7.93 | Fixed | [−9.06, −6.84] | +14.36 | Fixed | [+5.73, +18.40] |
| [CEO(B-LR) − TO(B-LR)](taiwan-a-c6-b-lr.md) | B | 10/10 | −7.60 | — | [−8.39, −6.80] | +17.01 | — | [+14.88, +19.15] |
| [CEO(RW-LR) − TO(RW-LR)](taiwan-a-c6-rw-lr.md) | A | 30/30 | −7.35 | Fixed | [−8.51, −6.26] | +4.95 | Fixed | [−3.40, +8.54] |
| [CEO(RW-LR) − TO(RW-LR)](taiwan-a-c6-rw-lr.md) | B | 10/10 | −6.89 | — | [−7.68, −6.07] | +6.53 | — | [+4.21, +8.95] |
| [CEO(B-RF) − TO(B-RF)](taiwan-a-c6-b-rf.md) | A | 30/30 | −2.72 | [−3.08, −2.37] | [−3.52, −1.95] | +14.72 | [+14.18, +15.22] | [+5.80, +17.75] |
| [CEO(B-RF) − TO(B-RF)](taiwan-a-c6-b-rf.md) | B | 10/10 | −2.51 | — | [−3.88, −1.02] | +16.47 | — | [+14.78, +18.04] |
| [CEO(RW-RF) − TO(RW-RF)](taiwan-a-c6-rw-rf.md) | A | 30/30 | −3.22 | [−3.59, −2.84] | [−4.01, −2.44] | +14.10 | [+13.50, +14.68] | [+5.05, +17.11] |
| [CEO(RW-RF) − TO(RW-RF)](taiwan-a-c6-rw-rf.md) | B | 10/10 | −2.52 | — | [−3.62, −1.01] | +15.76 | — | [+14.46, +16.77] |
| [CEO(NN) − TO(NN)](taiwan-a-c6-nn.md) | A | 30/30 | −2.70 | [−3.15, −2.20] | [−3.53, −1.86] | +12.64 | [+11.99, +13.30] | [+3.35, +16.63] |
| [CEO(NN) − TO(NN)](taiwan-a-c6-nn.md) | B | 10/10 | −3.21 | — | [−3.99, −2.45] | +16.28 | — | [+14.57, +18.03] |
| [CEO(ADB) − TO(ADB)](taiwan-a-c6-adb.md) | A | 30/30 | −2.38 | [−3.04, −1.66] | [−3.26, −1.51] | +12.84 | [+10.70, +15.02] | [+5.05, +16.65] |
| [CEO(ADB) − TO(ADB)](taiwan-a-c6-adb.md) | B | 10/10 | −2.43 | — | [−3.88, −0.98] | +15.29 | — | [+9.22, +21.78] |

### Group recall and events

Joint improvement requires a strictly smaller gap and a BA loss of at most two points or a gain. Recall loss means either group’s recall fell by more than two points. Both events can occur together. The two-point margin is a study choice. A reports Wilson 95% intervals for variable paths. B frequencies describe overlapping splits.

Recall columns give mean differences on the matched blocks. Event columns give counts and, where applicable, intervals for the event rate.

| Comparison | Design | Group 0 recall | Group 1 recall | Joint | Recall loss |
| --- | --- | ---: | ---: | ---: | ---: |
| CEO(B-LR) − TO(B-LR) | A | +6.83 | +2.88 | No · fixed | No · fixed |
| CEO(B-LR) − TO(B-LR) | B | +5.52 | +2.21 | 0/10 | 0/10 |
| CEO(RW-LR) − TO(RW-LR) | A | +6.13 | +3.49 | No · fixed | No · fixed |
| CEO(RW-LR) − TO(RW-LR) | B | +4.98 | +3.18 | 0/10 | 0/10 |
| CEO(B-RF) − TO(B-RF) | A | +3.29 | −0.60 | 0/30 [0.0%, 11.4%] | 0/30 [0.0%, 11.4%] |
| CEO(B-RF) − TO(B-RF) | B | +2.91 | −0.87 | 0/10 | 3/10 |
| CEO(RW-RF) − TO(RW-RF) | A | +3.66 | −0.10 | 0/30 [0.0%, 11.4%] | 1/30 [0.6%, 16.7%] |
| CEO(RW-RF) − TO(RW-RF) | B | +2.72 | −0.77 | 0/10 | 1/10 |
| CEO(NN) − TO(NN) | A | +2.61 | −0.51 | 0/30 [0.0%, 11.4%] | 2/30 [1.8%, 21.3%] |
| CEO(NN) − TO(NN) | B | +3.22 | −0.55 | 0/10 | 0/10 |
| CEO(ADB) − TO(ADB) | A | +2.15 | −0.16 | 0/30 [0.0%, 11.4%] | 4/30 [5.3%, 29.7%] |
| CEO(ADB) − TO(ADB) | B | +1.74 | +0.43 | 0/10 | 3/10 |

## Reproduction

Run in the reference environment with the linked A comparisons, A reliability, F1 and B reports. The first command verifies the stored evidence, replays fixed-test and split draws and checks the A combined intervals against the original reports. The second redraws F4. No fitting is required.

~~~powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_t5
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_f4
~~~
