# Taiwan Credit · T3 weight and score checks

[Overview](experiment-t3.md) · [Full evidence](taiwan-t3-cabd7b6dc07133f8.json) · [A distributions](taiwan-a-f1.md) · [B split results](taiwan-b.md) · [Postprocessors](taiwan-t5.md)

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
| [C1 · RW-LR − B-LR](taiwan-a-c1-lr.md) | A | −0.37 | Fixed | [−0.83, +0.10] | −2.38 | Fixed | [−7.19, +4.96] |
| [C1 · RW-LR − B-LR](taiwan-b.md) | B | −0.17 | — | [−0.30, −0.02] | −2.30 | — | [−3.96, −0.58] |
| [C1 · RW-RF − B-RF](taiwan-a-c1-rf.md) | A | +0.03 | [−0.10, +0.15] | [−0.18, +0.24] | −0.33 | [−0.69, +0.01] | [−1.01, +0.52] |
| [C1 · RW-RF − B-RF](taiwan-b.md) | B | +0.16 | — | [+0.00065, +0.32] | +0.35 | — | [−0.45, +1.23] |
| [C1 · RW-XGBoost − B-XGBoost](taiwan-a-c1-xgboost.md) | A | −0.70 | [−0.70, −0.70] | [−1.57, +0.17] | +1.03 | [+1.03, +1.03] | [−3.26, +4.25] |
| [C1 · RW-XGBoost − B-XGBoost](taiwan-b.md) | B | −0.10 | — | [−0.38, +0.15] | −1.79 | — | [−2.97, −0.69] |
| [C1 · RW-LightGBM − B-LightGBM](taiwan-a-c1-lightgbm.md) | A | +0.39 | [+0.39, +0.39] | [−0.11, +0.89] | −0.33 | [−0.33, −0.33] | [−2.83, +2.69] |
| [C1 · RW-LightGBM − B-LightGBM](taiwan-b.md) | B | −0.00279 | — | [−0.18, +0.17] | −1.45 | — | [−2.09, −0.87] |
| [C1 · RW-TabNet − B-TabNet](taiwan-a-c1-tabnet.md) | A | +0.01 | [−0.36, +0.37] | [−0.39, +0.40] | −0.03 | [−0.35, +0.37] | [−1.12, +1.22] |
| [C1 · RW-TabNet − B-TabNet](taiwan-b.md) | B | +0.47 | — | [−0.03, +0.95] | −0.17 | — | [−0.99, +0.53] |
| [C2 · ADB − NN](taiwan-a-c2.md) | A | −0.08 | [−0.18, +0.02] | [−0.26, +0.08] | +2.72 | [+1.45, +4.15] | [−0.07, +4.20] |
| [C2 · ADB − NN](taiwan-b.md) | B | −0.18 | — | [−0.53, +0.13] | +4.16 | — | [+0.52, +8.15] |
| [C3 · RRS-ADB − URS-ADB](taiwan-a-c3-rrs-urs.md) | A | +0.04 | [−0.31, +0.37] | [−0.52, +0.60] | −0.60 | [−2.09, +0.68] | [−3.62, +2.41] |
| [C3 · RRS-ADB − URS-ADB](taiwan-b.md) | B | −0.26 | — | [−1.05, +0.61] | −1.60 | — | [−5.30, +1.98] |
| [C3 · RRS-ADB − ADB](taiwan-a-c3-rrs-adb.md) | A | −0.51 | [−0.82, −0.19] | [−1.00, −0.04] | −1.02 | [−2.58, +0.42] | [−3.52, +1.67] |
| [C3 · RRS-ADB − ADB](taiwan-b.md) | B | −0.82 | — | [−1.59, −0.04] | −4.78 | — | [−7.04, −2.13] |
| [C3 · URS-ADB − ADB](taiwan-a-c3-urs-adb.md) | A | −0.55 | [−0.91, −0.20] | [−1.08, −0.03] | −0.42 | [−2.01, +1.04] | [−2.34, +1.44] |
| [C3 · URS-ADB − ADB](taiwan-b.md) | B | −0.55 | — | [−0.96, −0.16] | −3.18 | — | [−7.52, +1.03] |

### How often did the gap narrow within the accuracy margin?

Joint improvement means a smaller gap with a BA loss of at most two points or a gain. Recall loss means either group’s recall fell by more than two points. The final column counts blocks where the two events coincided. B counts are descriptive. Verified invariant A paths show a single outcome. The export includes Wilson 95% intervals for the two individual A events on other paths.

| Comparison | Design | Joint | Recall loss | Both |
| --- | --- | ---: | ---: | ---: |
| C1 · RW-LR − B-LR | A | Yes | No | No |
| C1 · RW-LR − B-LR | B | 7/10 | 0/10 | 0/10 |
| C1 · RW-RF − B-RF | A | 18/30 | 0/30 | 0/30 |
| C1 · RW-RF − B-RF | B | 4/10 | 0/10 | 0/10 |
| C1 · RW-XGBoost − B-XGBoost | A | 0/30 | 0/30 | 0/30 |
| C1 · RW-XGBoost − B-XGBoost | B | 8/10 | 0/10 | 0/10 |
| C1 · RW-LightGBM − B-LightGBM | A | 30/30 | 0/30 | 0/30 |
| C1 · RW-LightGBM − B-LightGBM | B | 10/10 | 0/10 | 0/10 |
| C1 · RW-TabNet − B-TabNet | A | 19/30 | 1/30 | 0/30 |
| C1 · RW-TabNet − B-TabNet | B | 5/10 | 0/10 | 0/10 |
| C2 · ADB − NN | A | 6/30 | 1/30 | 0/30 |
| C2 · ADB − NN | B | 3/10 | 3/10 | 0/10 |
| C3 · RRS-ADB − URS-ADB | A | 13/30 | 1/30 | 1/30 |
| C3 · RRS-ADB − URS-ADB | B | 5/10 | 2/10 | 1/10 |
| C3 · RRS-ADB − ADB | A | 17/30 | 4/30 | 2/30 |
| C3 · RRS-ADB − ADB | B | 7/10 | 1/10 | 1/10 |
| C3 · URS-ADB − ADB | A | 15/30 | 2/30 | 1/30 |
| C3 · URS-ADB − ADB | B | 7/10 | 1/10 | 1/10 |

## C3 · Which rows entered training?

Each draw contains as many positions as the training set. Distinct counts refer to source row IDs. Repeat draws count positions beyond the first occurrence of each selected ID. Same position counts matches between the uniform and weighted draws at the same draw index. ADB shuffles each epoch and uses full batches of 256. The remainder gives the number of shuffled positions omitted each epoch.

| Split | Rows | Weight range | URS distinct | URS repeat draws | RRS distinct | RRS repeat draws | Same position | Remainder |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| s0 | 18,000 | 0.9153–1.0647 | 11,373 | 6,627 | 11,390 | 6,610 | 1,478 | 80 |
| s1 | 18,000 | 0.9153–1.0647 | 11,373 | 6,627 | 11,382 | 6,618 | 512 | 80 |
| s2 | 18,000 | 0.9153–1.0647 | 11,373 | 6,627 | 11,376 | 6,624 | 783 | 80 |
| s3 | 18,000 | 0.9153–1.0647 | 11,373 | 6,627 | 11,398 | 6,602 | 1,692 | 80 |
| s4 | 18,000 | 0.9153–1.0647 | 11,373 | 6,627 | 11,353 | 6,647 | 1,470 | 80 |
| s5 | 18,000 | 0.9153–1.0647 | 11,373 | 6,627 | 11,397 | 6,603 | 2,292 | 80 |
| s6 | 18,000 | 0.9153–1.0647 | 11,373 | 6,627 | 11,319 | 6,681 | 5,633 | 80 |
| s7 | 18,000 | 0.9153–1.0647 | 11,373 | 6,627 | 11,313 | 6,687 | 1,501 | 80 |
| s8 | 18,000 | 0.9153–1.0647 | 11,373 | 6,627 | 11,322 | 6,678 | 876 | 80 |
| s9 | 18,000 | 0.9153–1.0647 | 11,373 | 6,627 | 11,357 | 6,643 | 1,692 | 80 |

The [sampling export](experiment-t3-sampling.tsv) includes the group and outcome counts before and after each draw. The same ordered training IDs, labels, groups and unit weights were verified across [all four representation conditions](taiwan-d.md).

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
