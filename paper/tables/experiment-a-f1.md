# F1 · How much did the paired results vary across training seeds?

[All 30 seed positions, both intervals and exclusions](experiment-a-f1.tsv) · [Reliability events](experiment-a-reliability.md) · [Registered comparisons](../../research/analysis_plan.md#5-comparison-family)

**On Adult Census, threshold optimization narrowed the neural control’s equalized-odds gap on all 30 training seeds. The combined interval still included zero.** The reductions ranged from 4.46 to 13.28 percentage points on the original test rows. Reusing those rows makes it possible to see consistent differences across seeds even when the estimate is sensitive to which observations are in the test sample.

Experiment A varies training seeds 1000–1029 on split s0. Prediction seed 3000 and the original guard decisions stay fixed. Resampling methods share sampler seed 5000. Each difference subtracts the second system from the first on the same training seed. The units are percentage points. Positive balanced accuracy (BA) differences and negative equalized-odds gap differences favor the first system. The gap is the larger absolute group difference in true-positive or false-positive rates.

Both views use the same paired mean. **Fixed test** resamples training-seed pairs on the original test rows. **Combined** also resamples the test set within group and outcome, applying the same draw to every system and seed in a replicate. Adult Census uses whole duplicate blocks. The original fits and validation choices remain fixed in each draw. Neither view varies the training sample or partition. Both use 10,000 draws and pointwise 95% percentile intervals (PCG64, seed 4000).

### [Adult Census · Threshold optimization minus its neural parent](adult-a-c5-to-nn.md)

| Metric | Lower / tied / higher | Mean | Fixed test 95% | Combined 95% |
| --- | ---: | ---: | ---: | ---: |
| Balanced accuracy | 28 / 0 / 2 | −1.34 | [−1.73, −0.95] | [−1.86, −0.84] |
| Equalized-odds gap | 30 / 0 / 0 | −9.03 | [−9.77, −8.27] | [−15.75, +2.35] |

The first column of counts gives the direction of the difference across seeds. A lower gap benefits the first model. A lower BA is an accuracy loss.

## Figures and coverage

Each figure shows all 39 main comparisons. Points represent paired training-seed differences. The intervals describe the mean difference. The dataset tables link every row to its original C1–C7 analysis. Counts include repeated uses of the same parent or fallback.

| Figure | Tables | Matched seeds | Complete | Partial | Unavailable |
| --- | --- | ---: | ---: | ---: | ---: |
| [German Credit](../figures/german-a-f1.png) | [C1–C7](german-a-f1.md) | 1,102/1,170 | 29 | 10 | 0 |
| [COMPAS](../figures/compas-a-f1.png) | [C1–C7](compas-a-f1.md) | 1,170/1,170 | 39 | 0 | 0 |
| [Taiwan Credit](../figures/taiwan-a-f1.png) | [C1–C7](taiwan-a-f1.md) | 1,170/1,170 | 39 | 0 | 0 |
| [Adult Census](../figures/adult-a-f1.png) | [C1–C7](adult-a-f1.md) | 1,170/1,170 | 39 | 0 | 0 |

German Credit had 32 failed CEO fits. Each blocked one prediction. Shared comparisons lost 68 seed pairs in total, leaving 13 to 29 pairs in the ten affected comparisons. Results for those comparisons are conditional on successful pairs. The raw CEO result remains unavailable at a failed seed even when the guard returns a fallback. [German exclusions](german-a-f1.md)

## How often did the direction change?

A comparison has both signs when at least one seed has a positive difference and another has a negative difference. The varying columns also count differences that changed size while keeping the same sign. Each dataset contributes 39 comparisons for each metric.

| Dataset | BA both signs | BA varying | Gap both signs | Gap varying |
| --- | ---: | ---: | ---: | ---: |
| German Credit | 21 | 26 | 19 | 26 |
| COMPAS | 21 | 28 | 10 | 28 |
| Taiwan Credit | 18 | 24 | 17 | 24 |
| Adult Census | 14 | 24 | 8 | 24 |
| **Total** | 74 | 102 | 54 | 102 |

## What changed when the test rows were resampled?

The next counts use only comparisons with varying differences on the indicated metric. They describe pointwise intervals. The comparisons share data and systems and are not independent tests. No simultaneous coverage or confirmatory claim is intended.

| Metric | Varying | Fixed test excludes 0 | Combined excludes 0 | Only fixed test excludes 0 |
| --- | ---: | ---: | ---: | ---: |
| Balanced accuracy | 102 | 70 | 49 | 21 |
| Equalized-odds gap | 102 | 82 | 47 | 35 |

The combined interval was wider in 204 of 204 cases. In 56 cases it included zero even though the fixed-test interval excluded zero. These counts describe this campaign on split s0.

## Repeated and fixed values

**Fixed** marks a single conditional difference from two verified training-seed-invariant logistic paths at prediction seed 3000. **Forced** marks a zero difference when validation support requires the guard to copy the comparator. In both cases the combined column still shows test resampling. A point interval on any other row records zero spread in the sampled values. Identical observations alone do not prove invariance.

Nine comparisons per dataset have verified invariant paths. On German Credit, the validation comparison group has 38 rows, so thresholds 50 and 100 force the guard to use RW-RF. Both differences against that same fallback are exactly zero.

The reweighting comparisons for XGBoost and LightGBM repeated the same differences across the 30 seeds in each dataset. On Taiwan Credit and Adult Census all four guards selected CEO(ADB) every time, giving zero differences against the candidate. These are observations about this sample of seeds. The LR and forced-fallback classifications do not apply to them.

## Reading the download

The TSV gives differences and bounds on the original scale. Multiply by 100 for percentage points. Columns 1000–1029 retain the evaluator’s floating-point results. Blank seed cells correspond to explicit exclusions. Sign counts use exact ratios of confusion counts, so floating-point noise at a tie does not create a directional change. JSON distinct-value counts use the stored floating-point values. The TSV omits fixed-test bounds for proven single values. The JSON retains the numerical bootstrap checks, paired seed IDs, guard summaries and checksums of the original analyses.

## Reproduction

Use the reference environment with the saved campaign, linked A main comparisons and reliability reports, and Experiment B results. The first command replays the co-primary intervals and checks them against the linked evidence. The second redraws the four figures from the verified F1 reports.

```powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_a_f1
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.figure_f1
```
