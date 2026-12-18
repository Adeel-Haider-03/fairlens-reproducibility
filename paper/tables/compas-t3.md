# COMPAS · T3 weight and score checks

[Overview](experiment-t3.md) · [Full evidence](compas-t3-d076f5904db289b0.json) · [A distributions](compas-a-f1.md) · [B split results](compas-b.md) · [Postprocessors](compas-t5.md)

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
| [C1 · RW-LR − B-LR](compas-a-c1-lr.md) | A | −1.85 | Fixed | [−3.22, −0.45] | −12.66 | Fixed | [−19.15, −2.59] |
| [C1 · RW-LR − B-LR](compas-b.md) | B | −0.96 | — | [−1.25, −0.68] | −16.64 | — | [−18.14, −15.06] |
| [C1 · RW-RF − B-RF](compas-a-c1-rf.md) | A | +0.19 | [+0.04, +0.34] | [−0.37, +0.74] | −4.04 | [−4.78, −3.31] | [−5.53, +3.41] |
| [C1 · RW-RF − B-RF](compas-b.md) | B | −0.17 | — | [−0.59, +0.19] | −4.32 | — | [−5.32, −3.15] |
| [C1 · RW-XGBoost − B-XGBoost](compas-a-c1-xgboost.md) | A | −0.78 | [−0.78, −0.78] | [−2.11, +0.54] | −10.72 | [−10.72, −10.72] | [−14.61, −1.88] |
| [C1 · RW-XGBoost − B-XGBoost](compas-b.md) | B | −0.58 | — | [−1.18, +0.00217] | −10.49 | — | [−12.02, −8.95] |
| [C1 · RW-LightGBM − B-LightGBM](compas-a-c1-lightgbm.md) | A | +0.08 | [+0.08, +0.08] | [−1.20, +1.36] | −15.37 | [−15.37, −15.37] | [−20.87, −0.93] |
| [C1 · RW-LightGBM − B-LightGBM](compas-b.md) | B | −0.43 | — | [−0.76, −0.16] | −12.93 | — | [−14.61, −10.99] |
| [C1 · RW-TabNet − B-TabNet](compas-a-c1-tabnet.md) | A | −0.03 | [−0.41, +0.39] | [−0.70, +0.66] | −10.07 | [−12.24, −8.04] | [−12.94, −6.25] |
| [C1 · RW-TabNet − B-TabNet](compas-b.md) | B | −0.72 | — | [−1.34, −0.12] | −9.95 | — | [−13.68, −5.95] |
| [C2 · ADB − NN](compas-a-c2.md) | A | −1.09 | [−2.04, −0.31] | [−2.16, −0.25] | +1.03 | [−3.30, +6.45] | [−3.39, +6.90] |
| [C2 · ADB − NN](compas-b.md) | B | +0.06 | — | [−0.13, +0.26] | +2.63 | — | [+1.00, +4.11] |
| [C3 · RRS-ADB − URS-ADB](compas-a-c3-rrs-urs.md) | A | −0.26 | [−0.65, +0.15] | [−1.37, +0.80] | −6.38 | [−9.04, −3.77] | [−10.93, −2.03] |
| [C3 · RRS-ADB − URS-ADB](compas-b.md) | B | +0.41 | — | [+0.14, +0.67] | −0.23 | — | [−4.58, +3.96] |
| [C3 · RRS-ADB − ADB](compas-a-c3-rrs-adb.md) | A | −0.74 | [−1.21, −0.20] | [−1.78, +0.22] | −9.14 | [−11.99, −6.52] | [−13.39, −4.85] |
| [C3 · RRS-ADB − ADB](compas-b.md) | B | −0.08 | — | [−0.48, +0.31] | −1.00 | — | [−4.01, +1.73] |
| [C3 · URS-ADB − ADB](compas-a-c3-urs-adb.md) | A | −0.48 | [−0.76, −0.15] | [−1.22, +0.24] | −2.76 | [−4.94, −0.73] | [−5.82, +0.40] |
| [C3 · URS-ADB − ADB](compas-b.md) | B | −0.49 | — | [−0.72, −0.26] | −0.77 | — | [−3.63, +1.86] |

### How often did the gap narrow within the accuracy margin?

Joint improvement means a smaller gap with a BA loss of at most two points or a gain. Recall loss means either group’s recall fell by more than two points. The final column counts blocks where the two events coincided. B counts are descriptive. Verified invariant A paths show a single outcome. The export includes Wilson 95% intervals for the two individual A events on other paths.

| Comparison | Design | Joint | Recall loss | Both |
| --- | --- | ---: | ---: | ---: |
| C1 · RW-LR − B-LR | A | Yes | Yes | Yes |
| C1 · RW-LR − B-LR | B | 10/10 | 10/10 | 10/10 |
| C1 · RW-RF − B-RF | A | 30/30 | 18/30 | 18/30 |
| C1 · RW-RF − B-RF | B | 10/10 | 2/10 | 2/10 |
| C1 · RW-XGBoost − B-XGBoost | A | 30/30 | 30/30 | 30/30 |
| C1 · RW-XGBoost − B-XGBoost | B | 9/10 | 10/10 | 9/10 |
| C1 · RW-LightGBM − B-LightGBM | A | 30/30 | 30/30 | 30/30 |
| C1 · RW-LightGBM − B-LightGBM | B | 10/10 | 10/10 | 10/10 |
| C1 · RW-TabNet − B-TabNet | A | 30/30 | 26/30 | 26/30 |
| C1 · RW-TabNet − B-TabNet | B | 8/10 | 5/10 | 5/10 |
| C2 · ADB − NN | A | 14/30 | 9/30 | 3/30 |
| C2 · ADB − NN | B | 1/10 | 1/10 | 0/10 |
| C3 · RRS-ADB − URS-ADB | A | 21/30 | 26/30 | 19/30 |
| C3 · RRS-ADB − URS-ADB | B | 5/10 | 8/10 | 4/10 |
| C3 · RRS-ADB − ADB | A | 24/30 | 28/30 | 22/30 |
| C3 · RRS-ADB − ADB | B | 4/10 | 7/10 | 2/10 |
| C3 · URS-ADB − ADB | A | 18/30 | 13/30 | 7/30 |
| C3 · URS-ADB − ADB | B | 4/10 | 5/10 | 2/10 |

## C3 · Which rows entered training?

Each draw contains as many positions as the training set. Distinct counts refer to source row IDs. Repeat draws count positions beyond the first occurrence of each selected ID. Same position counts matches between the uniform and weighted draws at the same draw index. ADB shuffles each epoch and uses full batches of 256. The remainder gives the number of shuffled positions omitted each epoch.

| Split | Rows | Weight range | URS distinct | URS repeat draws | RRS distinct | RRS repeat draws | Same position | Remainder |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| s0 | 4,328 | 0.9057–1.1455 | 2,765 | 1,563 | 2,736 | 1,592 | 471 | 232 |
| s1 | 4,328 | 0.9057–1.1455 | 2,765 | 1,563 | 2,751 | 1,577 | 199 | 232 |
| s2 | 4,328 | 0.9057–1.1455 | 2,765 | 1,563 | 2,732 | 1,596 | 66 | 232 |
| s3 | 4,328 | 0.9057–1.1455 | 2,765 | 1,563 | 2,751 | 1,577 | 1,590 | 232 |
| s4 | 4,328 | 0.9057–1.1455 | 2,765 | 1,563 | 2,736 | 1,592 | 1,359 | 232 |
| s5 | 4,328 | 0.9057–1.1455 | 2,765 | 1,563 | 2,745 | 1,583 | 927 | 232 |
| s6 | 4,328 | 0.9057–1.1455 | 2,765 | 1,563 | 2,715 | 1,613 | 309 | 232 |
| s7 | 4,328 | 0.9057–1.1455 | 2,765 | 1,563 | 2,739 | 1,589 | 438 | 232 |
| s8 | 4,328 | 0.9057–1.1455 | 2,765 | 1,563 | 2,749 | 1,579 | 1,800 | 232 |
| s9 | 4,328 | 0.9057–1.1455 | 2,765 | 1,563 | 2,745 | 1,583 | 313 | 232 |

The [sampling export](experiment-t3-sampling.tsv) includes the group and outcome counts before and after each draw. The same ordered training IDs, labels, groups and unit weights were verified across [all four representation conditions](compas-d.md).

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
