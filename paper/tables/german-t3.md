# German Credit · T3 weight and score checks

[Overview](experiment-t3.md) · [Full evidence](german-t3-090332644defe469.json) · [A distributions](german-a-f1.md) · [B split results](german-b.md) · [Postprocessors](german-t5.md)

Experiment A uses 30 training seeds on split s0. Its fixed-test interval resamples training-seed pairs. Its combined interval also resamples the same test rows for both arms and all seeds, within group and outcome, keeping Adult duplicate blocks intact. Experiment B uses ten splits at training seed 1000. Its interval resamples paired splits conditional on the dataset and split procedure. Test sets overlap. Both designs use prediction seed 3000 and share s0 at training seed 1000. All bootstrap intervals are pointwise 95% percentile intervals from 10,000 draws with PCG64 seed 4000.

Differences are first minus second in percentage points. Higher balanced accuracy (BA) and a smaller equalized-odds gap (EO gap) favor the first system. The gap is the larger absolute group difference in true-positive or false-positive rates.

## C1 · Did reweighing change test outputs?

Each pair uses the same preprocessing and estimator settings. The counts show pairs with at least one different test score or decision in the indicated column. The last two columns count distinct pairs after removing the shared s0/m0 pair.

| Family | A scores | A decisions | B scores | B decisions | Distinct scores | Distinct decisions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LR | 30/30 | 30/30 | 10/10 | 10/10 | 39/39 | 39/39 |
| RF | 30/30 | 30/30 | 10/10 | 10/10 | 39/39 | 39/39 |
| XGBoost | 30/30 | 30/30 | 10/10 | 10/10 | 39/39 | 39/39 |
| LightGBM | 30/30 | 30/30 | 10/10 | 10/10 | 39/39 | 39/39 |
| TabNet | 30/30 | 30/30 | 10/10 | 10/10 | 39/39 | 39/39 |

## C1–C3 · Matched test results

B and RW in model names denote baseline and reweighted training. NN is the matched neural control and ADB is adversarial debiasing. C1 compares each reweighted model with its baseline. C2 changes the debiasing switch. C3 changes the rows supplied to ADB.

RRS-ADB samples training rows in proportion to their reweighing weights. URS-ADB samples uniformly. Both draw with replacement in stable source-ID order using the same uniform random numbers at sampler seed 5000. ADB uses the original rows. All three pass unit instance weights to the neural network.

Each A row links to its original analysis. Each B row links to the complete split results. The means use 30 pairs in A and ten in B. Fixed marks a single conditional difference between two verified training-seed-invariant logistic paths. A dash means the column applies only to A.

| Comparison | Design | BA | A fixed test | A combined or B splits | EO gap | A fixed test | A combined or B splits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [C1 · RW-LR − B-LR](german-a-c1-lr.md) | A | −0.83 | Fixed | [−3.81, +2.02] | +4.55 | Fixed | [−21.02, +21.02] |
| [C1 · RW-LR − B-LR](german-b.md) | B | −0.62 | — | [−1.85, +0.65] | −3.54 | — | [−9.86, +3.28] |
| [C1 · RW-RF − B-RF](german-a-c1-rf.md) | A | +0.22 | [−0.51, +0.98] | [−1.08, +1.54] | −1.55 | [−3.67, +0.55] | [−5.75, +2.42] |
| [C1 · RW-RF − B-RF](german-b.md) | B | +1.60 | — | [+0.07, +3.05] | −3.02 | — | [−6.00, −0.44] |
| [C1 · RW-XGBoost − B-XGBoost](german-a-c1-xgboost.md) | A | +2.50 | [+2.50, +2.50] | [−1.90, +7.26] | +7.03 | [+7.03, +7.03] | [−16.18, +23.86] |
| [C1 · RW-XGBoost − B-XGBoost](german-b.md) | B | +0.39 | — | [−0.87, +1.57] | −5.54 | — | [−10.48, −0.38] |
| [C1 · RW-LightGBM − B-LightGBM](german-a-c1-lightgbm.md) | A | −0.48 | [−0.48, −0.48] | [−5.60, +4.40] | −6.25 | [−6.25, −6.25] | [−22.84, +9.09] |
| [C1 · RW-LightGBM − B-LightGBM](german-b.md) | B | −0.39 | — | [−1.83, +1.04] | −3.98 | — | [−8.01, −0.49] |
| [C1 · RW-TabNet − B-TabNet](german-a-c1-tabnet.md) | A | +0.71 | [−1.36, +2.79] | [−2.27, +3.80] | −2.55 | [−5.98, +0.76] | [−8.04, +4.97] |
| [C1 · RW-TabNet − B-TabNet](german-b.md) | B | −0.45 | — | [−3.73, +2.61] | −2.08 | — | [−8.88, +4.72] |
| [C2 · ADB − NN](german-a-c2.md) | A | −0.90 | [−2.50, +0.51] | [−3.87, +1.88] | +15.54 | [+8.48, +23.33] | [+2.07, +25.08] |
| [C2 · ADB − NN](german-b.md) | B | −11.06 | — | [−12.82, −9.42] | +37.00 | — | [+32.17, +42.13] |
| [C3 · RRS-ADB − URS-ADB](german-a-c3-rrs-urs.md) | A | −2.15 | [−3.13, −0.96] | [−5.04, +0.60] | −9.93 | [−12.74, −6.98] | [−17.78, −0.18] |
| [C3 · RRS-ADB − URS-ADB](german-b.md) | B | −1.86 | — | [−2.96, −0.76] | −12.78 | — | [−20.28, −5.97] |
| [C3 · RRS-ADB − ADB](german-a-c3-rrs-adb.md) | A | −2.29 | [−3.29, −1.10] | [−5.14, +0.53] | −8.22 | [−12.17, −4.13] | [−17.59, +0.71] |
| [C3 · RRS-ADB − ADB](german-b.md) | B | −1.95 | — | [−2.50, −1.35] | −12.67 | — | [−20.06, −5.11] |
| [C3 · URS-ADB − ADB](german-a-c3-urs-adb.md) | A | −0.14 | [−0.94, +0.67] | [−3.02, +2.91] | +1.71 | [−0.94, +4.56] | [−7.99, +9.36] |
| [C3 · URS-ADB − ADB](german-b.md) | B | −0.10 | — | [−1.18, +1.05] | +0.11 | — | [−5.57, +5.40] |

### How often did the gap narrow within the accuracy margin?

Joint improvement means a smaller gap with a BA loss of at most two points or a gain. Recall loss means either group’s recall fell by more than two points. The final column counts blocks where the two events coincided. B counts are descriptive. Verified invariant A paths show a single outcome. The export includes Wilson 95% intervals for the two individual A events on other paths.

| Comparison | Design | Joint | Recall loss | Both |
| --- | --- | ---: | ---: | ---: |
| C1 · RW-LR − B-LR | A | No | No | No |
| C1 · RW-LR − B-LR | B | 5/10 | 1/10 | 1/10 |
| C1 · RW-RF − B-RF | A | 14/30 | 17/30 | 8/30 |
| C1 · RW-RF − B-RF | B | 7/10 | 4/10 | 2/10 |
| C1 · RW-XGBoost − B-XGBoost | A | 0/30 | 0/30 | 0/30 |
| C1 · RW-XGBoost − B-XGBoost | B | 5/10 | 2/10 | 1/10 |
| C1 · RW-LightGBM − B-LightGBM | A | 30/30 | 0/30 | 0/30 |
| C1 · RW-LightGBM − B-LightGBM | B | 5/10 | 3/10 | 1/10 |
| C1 · RW-TabNet − B-TabNet | A | 11/30 | 17/30 | 7/30 |
| C1 · RW-TabNet − B-TabNet | B | 3/10 | 7/10 | 3/10 |
| C2 · ADB − NN | A | 7/30 | 15/30 | 3/30 |
| C2 · ADB − NN | B | 0/10 | 8/10 | 0/10 |
| C3 · RRS-ADB − URS-ADB | A | 13/30 | 10/30 | 3/30 |
| C3 · RRS-ADB − URS-ADB | B | 5/10 | 2/10 | 2/10 |
| C3 · RRS-ADB − ADB | A | 6/30 | 2/30 | 0/30 |
| C3 · RRS-ADB − ADB | B | 4/10 | 0/10 | 0/10 |
| C3 · URS-ADB − ADB | A | 6/30 | 9/30 | 2/30 |
| C3 · URS-ADB − ADB | B | 2/10 | 3/10 | 1/10 |

## C3 · Which rows entered training?

Each draw contains as many positions as the training set. Distinct counts refer to source row IDs. Repeat draws count positions beyond the first occurrence of each selected ID. Same position counts matches between the uniform and weighted draws at the same draw index. ADB shuffles each epoch and uses full batches of 256. The remainder gives the number of shuffled positions omitted each epoch.

| Split | Rows | Weight range | URS distinct | URS repeat draws | RRS distinct | RRS repeat draws | Same position | Remainder |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| s0 | 600 | 0.7125–1.2091 | 382 | 218 | 385 | 215 | 266 | 88 |
| s1 | 600 | 0.7125–1.2091 | 382 | 218 | 396 | 204 | 250 | 88 |
| s2 | 600 | 0.7125–1.2091 | 382 | 218 | 376 | 224 | 139 | 88 |
| s3 | 600 | 0.7125–1.2091 | 382 | 218 | 388 | 212 | 195 | 88 |
| s4 | 600 | 0.7125–1.2091 | 382 | 218 | 386 | 214 | 236 | 88 |
| s5 | 600 | 0.7125–1.2091 | 382 | 218 | 373 | 227 | 242 | 88 |
| s6 | 600 | 0.7125–1.2091 | 382 | 218 | 390 | 210 | 257 | 88 |
| s7 | 600 | 0.7125–1.2091 | 382 | 218 | 385 | 215 | 308 | 88 |
| s8 | 600 | 0.7125–1.2091 | 382 | 218 | 386 | 214 | 200 | 88 |
| s9 | 600 | 0.7125–1.2091 | 382 | 218 | 387 | 213 | 230 | 88 |

The [sampling export](experiment-t3-sampling.tsv) includes the group and outcome counts before and after each draw. The same ordered training IDs, labels, groups and unit weights were verified across [all four representation conditions](german-d.md).

## Which fitted scores did the postprocessors use?

Each parent contributes 39 distinct split and training seed combinations. CEO is calibrated equalized odds and TO is threshold optimization. Completed fits used the listed parent’s validation scores and then used that parent’s held-out scores for the test decisions. The changed columns count successful children that changed at least one test label relative to their own parent.

| Parent | CEO completed | CEO failed | CEO changed | TO completed | TO failed | TO changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B-LR | 36 | 3 | 36 | 39 | 0 | 39 |
| RW-LR | 36 | 3 | 36 | 39 | 0 | 39 |
| B-RF | 16 | 23 | 16 | 39 | 0 | 39 |
| RW-RF | 20 | 19 | 20 | 39 | 0 | 39 |
| NN | 37 | 2 | 37 | 39 | 0 | 39 |
| ADB | 31 | 8 | 29 | 39 | 0 | 39 |

The strict CEO fits that failed had a mixing rate above one. Each blocked its own prediction. The fitted parent remains available. The [lineage export](experiment-t3-lineage.tsv) gives the failed fit IDs and the recorded rates.

## Reproduction

Run in the reference environment with the frozen synthetic fixture, prepared splits, campaign store and linked A, F1, B and D evidence. This command reads saved outputs, replays the checks and rebuilds the tables without training.

~~~powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_t3
~~~
