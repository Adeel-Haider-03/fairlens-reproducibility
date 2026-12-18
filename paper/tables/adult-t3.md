# Adult Census · T3 weight and score checks

[Overview](experiment-t3.md) · [Full evidence](adult-t3-a8c4a46376def404.json) · [A distributions](adult-a-f1.md) · [B split results](adult-b.md) · [Postprocessors](adult-t5.md)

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
| [C1 · RW-LR − B-LR](adult-a-c1-lr.md) | A | −0.23 | Fixed | [−0.58, +0.14] | −13.64 | Fixed | [−17.54, −2.58] |
| [C1 · RW-LR − B-LR](adult-b.md) | B | −0.34 | — | [−0.47, −0.22] | −1.58 | — | [−6.69, +3.09] |
| [C1 · RW-RF − B-RF](adult-a-c1-rf.md) | A | −0.03 | [−0.10, +0.04] | [−0.16, +0.11] | −0.28 | [−0.74, +0.15] | [−1.12, +0.57] |
| [C1 · RW-RF − B-RF](adult-b.md) | B | +0.05 | — | [−0.08, +0.19] | −0.11 | — | [−0.71, +0.42] |
| [C1 · RW-XGBoost − B-XGBoost](adult-a-c1-xgboost.md) | A | +0.45 | [+0.45, +0.45] | [−0.03, +0.93] | −9.92 | [−9.92, −9.92] | [−13.94, −0.09] |
| [C1 · RW-XGBoost − B-XGBoost](adult-b.md) | B | +0.04 | — | [−0.15, +0.21] | −1.46 | — | [−5.16, +2.20] |
| [C1 · RW-LightGBM − B-LightGBM](adult-a-c1-lightgbm.md) | A | −0.45 | [−0.45, −0.45] | [−0.85, −0.04] | −10.22 | [−10.22, −10.22] | [−13.65, −0.27] |
| [C1 · RW-LightGBM − B-LightGBM](adult-b.md) | B | −0.36 | — | [−0.45, −0.27] | −0.76 | — | [−3.85, +2.26] |
| [C1 · RW-TabNet − B-TabNet](adult-a-c1-tabnet.md) | A | −0.71 | [−1.57, +0.20] | [−1.59, +0.23] | −7.31 | [−8.56, −5.99] | [−12.87, +2.23] |
| [C1 · RW-TabNet − B-TabNet](adult-b.md) | B | −0.46 | — | [−1.97, +1.03] | −4.21 | — | [−8.14, −0.02] |
| [C2 · ADB − NN](adult-a-c2.md) | A | −1.33 | [−1.58, −1.10] | [−1.76, −0.91] | −1.21 | [−2.37, −0.02] | [−12.48, +9.91] |
| [C2 · ADB − NN](adult-b.md) | B | −0.53 | — | [−0.80, −0.26] | −2.68 | — | [−4.78, −0.53] |
| [C3 · RRS-ADB − URS-ADB](adult-a-c3-rrs-urs.md) | A | +2.45 | [+1.96, +2.90] | [+1.73, +3.14] | −11.61 | [−14.56, −7.86] | [−15.92, −4.26] |
| [C3 · RRS-ADB − URS-ADB](adult-b.md) | B | +1.94 | — | [+0.61, +3.25] | −11.43 | — | [−17.55, −4.63] |
| [C3 · RRS-ADB − ADB](adult-a-c3-rrs-adb.md) | A | +0.33 | [−0.08, +0.72] | [−0.23, +0.89] | −4.88 | [−6.97, −2.25] | [−8.31, +1.59] |
| [C3 · RRS-ADB − ADB](adult-b.md) | B | −1.10 | — | [−1.60, −0.61] | +5.99 | — | [+2.27, +10.41] |
| [C3 · URS-ADB − ADB](adult-a-c3-urs-adb.md) | A | −2.12 | [−2.64, −1.64] | [−2.80, −1.49] | +6.73 | [+4.83, +8.54] | [+3.34, +10.08] |
| [C3 · URS-ADB − ADB](adult-b.md) | B | −3.05 | — | [−4.26, −1.84] | +17.41 | — | [+12.78, +22.28] |

### How often did the gap narrow within the accuracy margin?

Joint improvement means a smaller gap with a BA loss of at most two points or a gain. Recall loss means either group’s recall fell by more than two points. The final column counts blocks where the two events coincided. B counts are descriptive. Verified invariant A paths show a single outcome. The export includes Wilson 95% intervals for the two individual A events on other paths.

| Comparison | Design | Joint | Recall loss | Both |
| --- | --- | ---: | ---: | ---: |
| C1 · RW-LR − B-LR | A | Yes | No | No |
| C1 · RW-LR − B-LR | B | 4/10 | 4/10 | 0/10 |
| C1 · RW-RF − B-RF | A | 15/30 | 0/30 | 0/30 |
| C1 · RW-RF − B-RF | B | 5/10 | 0/10 | 0/10 |
| C1 · RW-XGBoost − B-XGBoost | A | 30/30 | 0/30 | 0/30 |
| C1 · RW-XGBoost − B-XGBoost | B | 4/10 | 1/10 | 0/10 |
| C1 · RW-LightGBM − B-LightGBM | A | 30/30 | 0/30 | 0/30 |
| C1 · RW-LightGBM − B-LightGBM | B | 4/10 | 3/10 | 1/10 |
| C1 · RW-TabNet − B-TabNet | A | 17/30 | 17/30 | 5/30 |
| C1 · RW-TabNet − B-TabNet | B | 5/10 | 5/10 | 1/10 |
| C2 · ADB − NN | A | 17/30 | 30/30 | 17/30 |
| C2 · ADB − NN | B | 7/10 | 4/10 | 3/10 |
| C3 · RRS-ADB − URS-ADB | A | 27/30 | 27/30 | 25/30 |
| C3 · RRS-ADB − URS-ADB | B | 8/10 | 8/10 | 7/10 |
| C3 · RRS-ADB − ADB | A | 26/30 | 25/30 | 23/30 |
| C3 · RRS-ADB − ADB | B | 2/10 | 8/10 | 2/10 |
| C3 · URS-ADB − ADB | A | 1/30 | 24/30 | 0/30 |
| C3 · URS-ADB − ADB | B | 0/10 | 9/10 | 0/10 |

## C3 · Which rows entered training?

Each draw contains as many positions as the training set. Distinct counts refer to source row IDs. Repeat draws count positions beyond the first occurrence of each selected ID. Same position counts matches between the uniform and weighted draws at the same draw index. ADB shuffles each epoch and uses full batches of 256. The remainder gives the number of shuffled positions omitted each epoch.

| Split | Rows | Weight range | URS distinct | URS repeat draws | RRS distinct | RRS repeat draws | Same position | Remainder |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| s0 | 29,305 | 0.8977–1.5686 | 18,432 | 10,873 | 18,479 | 10,826 | 1,839 | 121 |
| s1 | 29,305 | 0.8977–1.5686 | 18,432 | 10,873 | 18,370 | 10,935 | 2,397 | 121 |
| s2 | 29,304 | 0.8977–1.5684 | 18,501 | 10,803 | 18,394 | 10,910 | 914 | 120 |
| s3 | 29,304 | 0.8977–1.5684 | 18,501 | 10,803 | 18,421 | 10,883 | 1,565 | 120 |
| s4 | 29,305 | 0.8977–1.5686 | 18,432 | 10,873 | 18,360 | 10,945 | 2,608 | 121 |
| s5 | 29,304 | 0.8977–1.5684 | 18,501 | 10,803 | 18,330 | 10,974 | 1,665 | 120 |
| s6 | 29,305 | 0.8977–1.5686 | 18,432 | 10,873 | 18,395 | 10,910 | 1,295 | 121 |
| s7 | 29,304 | 0.8977–1.5684 | 18,501 | 10,803 | 18,396 | 10,908 | 1,538 | 120 |
| s8 | 29,305 | 0.8977–1.5686 | 18,432 | 10,873 | 18,449 | 10,856 | 3,114 | 121 |
| s9 | 29,305 | 0.8977–1.5686 | 18,432 | 10,873 | 18,423 | 10,882 | 2,241 | 121 |

The [sampling export](experiment-t3-sampling.tsv) includes the group and outcome counts before and after each draw. The same ordered training IDs, labels, groups and unit weights were verified across [all four representation conditions](adult-d.md).

## Which fitted scores did the postprocessors use?

Each parent contributes 39 distinct split and training seed combinations. CEO is calibrated equalized odds and TO is threshold optimization. Completed fits used the listed parent’s validation scores and then used that parent’s held-out scores for the test decisions. The changed columns count successful children that changed at least one test label relative to their own parent.

| Parent | CEO completed | CEO failed | CEO changed | TO completed | TO failed | TO changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B-LR | 39 | 0 | 39 | 39 | 0 | 39 |
| RW-LR | 39 | 0 | 39 | 39 | 0 | 39 |
| B-RF | 39 | 0 | 39 | 39 | 0 | 39 |
| RW-RF | 39 | 0 | 39 | 39 | 0 | 39 |
| NN | 39 | 0 | 39 | 39 | 0 | 39 |
| ADB | 39 | 0 | 39 | 39 | 0 | 39 |

## Reproduction

Run in the reference environment with the frozen synthetic fixture, prepared splits, campaign store and linked A, F1, B and D evidence. This command reads saved outputs, replays the checks and rebuilds the tables without training.

~~~powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_t3
~~~
