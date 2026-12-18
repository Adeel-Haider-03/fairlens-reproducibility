# T5 and F4 · Which comparisons hold across training seeds and data splits?

[Matched means and intervals](experiment-t5.tsv) · [All paired blocks](experiment-t5-blocks.tsv) · [Group recall and events](experiment-t5-events.tsv) · [Study design](../../research/analysis_plan.md#5-comparison-family)

**Threshold optimization had the smaller mean equalized-odds gap in 23 of 24 comparisons with calibrated equalized odds in each experiment.** Both methods used the same fitted parent. The exception in both designs was reweighted logistic regression on German Credit. Its A combined and B split intervals both included zero. The gap intervals favored threshold optimization in 16 of 24 A combined comparisons and 22 of 24 B split comparisons. Balanced accuracy favored threshold optimization in 16 of 24 comparisons across training seeds and 15 of 24 across splits.

All differences are first minus second in percentage points. Higher balanced accuracy (BA) and a lower equalized-odds gap (EO gap) favor the first system. The gap is the larger absolute group difference in true-positive or false-positive rates.

A varies 30 training seeds on split s0. The fixed-test interval resamples seed pairs. The combined interval also resamples the same test observations for all runs in a draw, within group and outcome, keeping Adult duplicate blocks together. B varies ten splits at training seed 1000. Its interval resamples paired splits conditional on the dataset and partition procedure. The test sets overlap. Both designs use prediction seed 3000 and share s0 at training seed 1000. Each interval is pointwise 95% from 10,000 percentile bootstrap draws (PCG64, seed 4000).

## Tables and figures

Each dataset has 22 comparisons. The counts below are available pairs out of planned pairs. C4 compares Exponentiated Gradient with baseline and reweighted models within the same family. C5 compares each postprocessor with its own fitted parent. C6 compares the two postprocessors directly.

| Table T5 | Figure | A C4 | A C5 | A C6 | B C4 | B C5 | B C6 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [German Credit](german-t5.md) | [F4](../figures/german-f4.png) | 120/120 | 328/360 | 148/180 | 40/40 | 93/120 | 33/60 |
| [COMPAS](compas-t5.md) | [F4](../figures/compas-f4.png) | 120/120 | 360/360 | 180/180 | 40/40 | 120/120 | 60/60 |
| [Taiwan Credit](taiwan-t5.md) | [F4](../figures/taiwan-f4.png) | 120/120 | 360/360 | 180/180 | 40/40 | 120/120 | 60/60 |
| [Adult Census](adult-t5.md) | [F4](../figures/adult-f4.png) | 120/120 | 360/360 | 180/180 | 40/40 | 120/120 | 60/60 |

A has 2,576 of 2,640 planned pairs and B has 826 of 880. All losses follow German Credit CEO fit failures. There were 32 failures in A and 27 in B, including one shared failure. Counting that fit once gives 58 distinct failures and 58 blocked predictions across 3,120 distinct fit attempts. Each failed CEO fit affects two comparisons. A dagger (†) marks valid-only results.

## What changed with the comparator?

B and RW inside a model name mean baseline and reweighted training. LR is logistic regression, RF random forest, NN the neural control and ADB adversarial debiasing. EG is Exponentiated Gradient. CEO is calibrated equalized odds and TO is threshold optimization. Parentheses identify the fitted parent.

Against their own parents, CEO reduced mean balanced accuracy in all 24 comparisons in each design. TO narrowed the mean gap in 20 of 24 comparisons in each design, with mean balanced accuracy lower in 18 of 24 comparisons in A and 19 of 24 in B.

On COMPAS, EG with a random forest narrowed the mean gap relative to the baseline forest but widened it relative to the reweighted forest in both designs. The A combined intervals included zero in both comparisons. In B, only the comparison with the baseline excluded zero for the gap.

For CEO after adversarial debiasing on COMPAS, even the direction depended on the design. The gap widened across training seeds on s0 and narrowed across splits at training seed 1000. The designs change which factor varies, so this difference cannot isolate a cause. COMPAS uses the historical cohort. See the [screening-date sensitivity](compas-d21.md) for the evaluation-only restriction.

On German Credit, TO after adversarial debiasing narrowed the gap while losing at most two points of BA or gaining accuracy on every split. Yet group 1 recall fell by more than two points on nine of the ten splits, with a mean change of −7.63 points over all ten. The accuracy margin applies to overall BA. It places no lower bound on either group’s recall.

The examples below show A combined and B split intervals. The dataset tables also show A fixed-test intervals and matched recall differences for both groups.

| Dataset | Comparison | Design | Pairs | BA, 95% | EO gap, 95% |
| --- | --- | --- | ---: | ---: | ---: |
| COMPAS | EG-RF − B-RF | A | 30/30 | +0.14 [−0.37, +0.69] | −2.40 [−4.15, +2.04] |
| COMPAS | EG-RF − B-RF | B | 10/10 | −0.04 [−0.42, +0.35] | −3.35 [−4.93, −1.45] |
| COMPAS | EG-RF − RW-RF | A | 30/30 | −0.04 [−0.40, +0.33] | +1.64 [−1.70, +2.75] |
| COMPAS | EG-RF − RW-RF | B | 10/10 | +0.13 [−0.14, +0.43] | +0.97 [−0.18, +2.18] |
| COMPAS | CEO(ADB) − ADB | A | 30/30 | −1.18 [−2.07, −0.41] | +9.09 [+4.53, +13.48] |
| COMPAS | CEO(ADB) − ADB | B | 10/10 | −1.60 [−2.53, −0.80] | −5.51 [−8.53, −2.18] |
| German Credit | TO(ADB) − ADB | A | 30/30 | −2.20 [−5.18, +0.84] | −8.25 [−27.18, +8.79] |
| German Credit | TO(ADB) − ADB | B | 10/10 | +6.46 [+3.69, +9.20] | −38.17 [−45.32, −31.06] |
| German Credit | CEO(RW-LR) − TO(RW-LR) | A | 30/30 | −0.12 [−5.71, +5.36] | −5.11 [−24.66, +20.45] |
| German Credit | CEO(RW-LR) − TO(RW-LR) | B | 7/10 † | −4.05 [−8.03, +0.26] | −3.17 [−11.11, +8.19] |
| German Credit | CEO(B-RF) − TO(B-RF) | A | 13/30 † | −4.99 [−10.76, +0.83] | +36.73 [−0.26, +55.50] |
| German Credit | CEO(B-RF) − TO(B-RF) | B | 3/10 † | −10.87 [−14.52, −7.98] | +9.09 [+2.84, +14.20] |

## Why C6 uses the common successful pairs

For the German Credit baseline forest, CEO produced predictions on three splits and TO on ten. Restricting both to s1, s3 and s9 gives a mean gap difference of **+9.09 points** for CEO minus TO. Subtracting the two C5 averages with different denominators would give +14.92 points. Only the common three splits compare the same parent fits and test observations. [Excluded blocks and matched C5 differences](german-t5.md#german-credit-exclusions-and-common-parents)

## Direction of mean differences

The minus, zero and plus columns count signs of the paired means. The last column for each metric counts A combined or B split intervals wholly above or below zero. The same data and fitted systems appear in multiple rows. These are descriptive counts with no simultaneous coverage. An interval containing zero does not establish equivalence.

| Comparison | Design | Total | BA − | BA 0 | BA + | BA excludes 0 | Gap − | Gap 0 | Gap + | Gap excludes 0 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EG − family comparator | A | 16 | 10 | 0 | 6 | 7 | 8 | 1 | 7 | 2 |
| EG − family comparator | B | 16 | 11 | 0 | 5 | 8 | 10 | 0 | 6 | 6 |
| CEO − parent | A | 24 | 24 | 0 | 0 | 17 | 1 | 0 | 23 | 17 |
| CEO − parent | B | 24 | 24 | 0 | 0 | 24 | 5 | 0 | 19 | 19 |
| TO − parent | A | 24 | 18 | 0 | 6 | 14 | 20 | 0 | 4 | 5 |
| TO − parent | B | 24 | 19 | 0 | 5 | 18 | 20 | 0 | 4 | 12 |
| CEO − TO | A | 24 | 16 | 0 | 8 | 11 | 1 | 0 | 23 | 16 |
| CEO − TO | B | 24 | 15 | 0 | 9 | 17 | 1 | 0 | 23 | 22 |

The [registered recipes](../../PLAN.md) have different objectives. EG fits new estimators in the specified family under an equalized-odds constraint. CEO uses a weighted error cost and a 0.5 decision threshold. TO optimizes validation accuracy under an equalized-odds constraint. The observed test gaps describe these particular fits and choices. [Calibration of CEO inputs](experiment-a-calibration.md) · [Prediction-seed sensitivity](experiment-p.md)

## Reading the exports

Joint improvement requires a strictly smaller gap and a BA loss of at most two points or a gain. Recall loss means either group’s recall fell by more than two points. Both events can occur together. The two-point margin is a study choice. A reports Wilson 95% intervals for variable paths. B frequencies describe overlapping splits.

TSV differences and interval endpoints are on the original scale. Multiply by 100 for percentage points. The main file has one row per comparison, experiment and metric. The left and right means use exactly the same pairs. The common-parent columns show C5 changes on the C6 intersection. Counts ending in attempted, completed, failed or blocked refer to prediction requests. Counts for fits are separate. A fixed-test interval is blank for a verified invariant path. The combined interval remains available. Other empty interval columns belong to the other design.

The blocks file retains every scheduled position, including missing observations with reasons and the shared s0/m0 position in each design. Event flags use the original exact confusion ratios. In the events file a fixed A result has a single yes or no value and no Wilson interval. German C6 on the reweighted forest has a group 0 recall difference of exactly zero across splits by the confusion counts. Its table shows 0.00 and its export retains the floating-point residual. The event counts describe the same scheduled assignments as the differences. The two studies must be read separately.

For the original evidence see [A intervals and distributions](experiment-a-f1.md), [A reliability](experiment-a-reliability.md) and [B split results](experiment-b.md). The lineage check compares registry nodes, parent run IDs and validation-score checksums. A also carries the C4 estimator hashes. B uses its registered training seed and original recipe checks for EG because its report has no separate EG estimator hash.

## Reproduction

Run in the reference environment with the linked A comparisons, A reliability, F1 and B reports. The first command verifies the stored evidence, replays fixed-test and split draws and checks the A combined intervals against the original reports. The second redraws F4. No fitting is required.

~~~powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_t5
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_f4
~~~
