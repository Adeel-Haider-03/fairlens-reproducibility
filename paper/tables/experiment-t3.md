# Table T3 · Where did the weights and fitted scores go?

[C1–C3 outcomes and events](experiment-t3.tsv) · [Parent fits](experiment-t3-fits.tsv) · [Training draws](experiment-t3-sampling.tsv) · [Postprocessor lineage](experiment-t3-lineage.tsv) · [Analysis plan](../../research/analysis_plan.md#14-planned-outputs)

**The pinned adversarial debiasing implementation did not use instance weights in its losses.** The adapter put weights on the dataset. AIF360 0.6.1 fitted a new neural network using unweighted mean losses for the classifier and adversary. It received no previously fitted baseline model. Reweighing could change this network’s inputs through the separate training-row resampling experiment.

## What the synthetic control established

The [registered full-recipe check](../../docs/phase1/full-recipes-61453c34ec464939.json) completed all 37 synthetic stages, including 12 postprocessor links. It used 1,024 training rows, training seed 1000 and prediction seed 3000. Reconstructed training weights ranged from 0.72845 to 1.59434. The table compares the saved outputs for unit and nonunit weights. Score changes are on the 0–1 scale.

| Method | Partition | Rows | Changed scores | Largest absolute change | Changed decisions |
| --- | --- | ---: | ---: | ---: | ---: |
| Adversarial debiasing | validation | 128 | 0 | 0.00000 | 0 |
| Adversarial debiasing | test | 128 | 0 | 0.00000 | 0 |
| Logistic regression | validation | 128 | 128 | 0.20463 | 12 |
| Logistic regression | test | 128 | 128 | 0.19704 | 17 |

The logistic regression control shows that the weight vector could change a fitted model on these rows. The ADB results are exact for this fixture. The source check establishes the scope of the finding. The [adapter](../../research/methods/aif_bridge.py) sets instance weights, while the pinned [neural path](../../research/methods/neural.py) calls the AIF360 fit routine, which reads features, labels and protected attributes and computes both losses without those weights. The adversary loss coefficient of 0.1 controls the training objective separately.

The synthetic training files retain row indices, labels and groups. The verifier reconstructs the weight vector from those inputs and checks the adapter, the saved nonunit flag and the original validator. The campaign files retain the actual training weight arrays. [Fixture verifier and pinned source checks](../../scripts/t3_fixture.py)

## How reweighing reached the estimators

The [instrumented fixture](../../scripts/validate_full_recipes.py) observed the library fit calls and TabNet sampler. In the campaign, each paired baseline and reweighted fit used the same training rows, preprocessing, family settings and training seed. The weights were recomputed from training counts alone and checked against the saved vectors. Changed pairs differ on at least one test row.

| Family | Weight input | Distinct pairs | Changed scores | Changed decisions |
| --- | --- | ---: | ---: | ---: |
| LR | LogisticRegression.fit(sample_weight) | 156 | 156 | 156 |
| RF | RandomForestClassifier.fit(sample_weight) | 156 | 156 | 156 |
| XGBoost | XGBClassifier.fit(sample_weight) | 156 | 156 | 156 |
| LightGBM | LGBMClassifier.fit(sample_weight) | 156 | 156 | 156 |
| TabNet | WeightedRandomSampler | 156 | 156 | 156 |

The first four families pass a weight for each training example to the estimator. TabNet samples with replacement using the weights, drawing one training set’s worth of positions per epoch. Its baseline uses shuffled batches. These checks distinguish how weights reach the model. A change in predictions alone gives no direction for either test metric. [Reweighing results](experiment-a-c1.md) · [Estimator adapters](../../research/methods/classical.py)

## What changed when ADB trained on resampled rows?

RRS-ADB samples training rows in proportion to their reweighing weights. URS-ADB samples uniformly. Both draw with replacement in stable source-ID order using the same uniform random numbers at sampler seed 5000. ADB uses the original rows. All three pass unit instance weights to the neural network.

The draw stays fixed across the 30 training seeds and all four representation conditions on a split. The draws change the examples seen by both networks. ADB shuffles the selected positions and uses only complete batches of 256 each epoch. The experiment measures the effect of the sampling rule with that fixed draw procedure. It cannot estimate sampler-seed variation or what a weighted ADB loss would have done.

**Weighted resampling had a smaller mean gap than uniform resampling in all eight dataset and design combinations.** The original training rows give a different comparison. On Adult Census across splits, weighted resampling raised balanced accuracy by 1.94 points and narrowed the gap by 11.43 points relative to uniform sampling. Relative to the original rows, balanced accuracy fell by 1.10 points and the gap widened by 5.99 points. The weighted method had lower balanced accuracy than original-row ADB on all ten splits.

Differences are first minus second in percentage points. Higher balanced accuracy (BA) and a smaller equalized-odds gap (EO gap) favor the first system. The gap is the larger absolute group difference in true-positive or false-positive rates.

Experiment A uses 30 training seeds on split s0. Its fixed-test interval resamples training-seed pairs. Its combined interval also resamples the same test rows for both arms and all seeds, within group and outcome, keeping Adult duplicate blocks intact. Experiment B uses ten splits at training seed 1000. Its interval resamples paired splits conditional on the dataset and split procedure. Test sets overlap. Both designs use prediction seed 3000 and share s0 at training seed 1000. All bootstrap intervals are pointwise 95% percentile intervals from 10,000 draws with PCG64 seed 4000.

The table gives A combined and B split intervals. The dataset pages also give A fixed-test intervals and the matched neural control (C2).

Joint improvement means a smaller gap with a BA loss of at most two points or a gain. Recall loss means either group’s recall fell by more than two points. The final column counts blocks where the two events coincided. B counts are descriptive. Verified invariant A paths show a single outcome. The export includes Wilson 95% intervals for the two individual A events on other paths.

| Dataset | Comparison | Design | BA, 95% | EO gap, 95% | Joint | Recall loss | Both |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| German Credit | RRS-ADB − URS-ADB | A | −2.15 [−5.04, +0.60] | −9.93 [−17.78, −0.18] | 13/30 | 10/30 | 3/30 |
| German Credit | RRS-ADB − URS-ADB | B | −1.86 [−2.96, −0.76] | −12.78 [−20.28, −5.97] | 5/10 | 2/10 | 2/10 |
| German Credit | RRS-ADB − ADB | A | −2.29 [−5.14, +0.53] | −8.22 [−17.59, +0.71] | 6/30 | 2/30 | 0/30 |
| German Credit | RRS-ADB − ADB | B | −1.95 [−2.50, −1.35] | −12.67 [−20.06, −5.11] | 4/10 | 0/10 | 0/10 |
| German Credit | URS-ADB − ADB | A | −0.14 [−3.02, +2.91] | +1.71 [−7.99, +9.36] | 6/30 | 9/30 | 2/30 |
| German Credit | URS-ADB − ADB | B | −0.10 [−1.18, +1.05] | +0.11 [−5.57, +5.40] | 2/10 | 3/10 | 1/10 |
| COMPAS | RRS-ADB − URS-ADB | A | −0.26 [−1.37, +0.80] | −6.38 [−10.93, −2.03] | 21/30 | 26/30 | 19/30 |
| COMPAS | RRS-ADB − URS-ADB | B | +0.41 [+0.14, +0.67] | −0.23 [−4.58, +3.96] | 5/10 | 8/10 | 4/10 |
| COMPAS | RRS-ADB − ADB | A | −0.74 [−1.78, +0.22] | −9.14 [−13.39, −4.85] | 24/30 | 28/30 | 22/30 |
| COMPAS | RRS-ADB − ADB | B | −0.08 [−0.48, +0.31] | −1.00 [−4.01, +1.73] | 4/10 | 7/10 | 2/10 |
| COMPAS | URS-ADB − ADB | A | −0.48 [−1.22, +0.24] | −2.76 [−5.82, +0.40] | 18/30 | 13/30 | 7/30 |
| COMPAS | URS-ADB − ADB | B | −0.49 [−0.72, −0.26] | −0.77 [−3.63, +1.86] | 4/10 | 5/10 | 2/10 |
| Taiwan Credit | RRS-ADB − URS-ADB | A | +0.04 [−0.52, +0.60] | −0.60 [−3.62, +2.41] | 13/30 | 1/30 | 1/30 |
| Taiwan Credit | RRS-ADB − URS-ADB | B | −0.26 [−1.05, +0.61] | −1.60 [−5.30, +1.98] | 5/10 | 2/10 | 1/10 |
| Taiwan Credit | RRS-ADB − ADB | A | −0.51 [−1.00, −0.04] | −1.02 [−3.52, +1.67] | 17/30 | 4/30 | 2/30 |
| Taiwan Credit | RRS-ADB − ADB | B | −0.82 [−1.59, −0.04] | −4.78 [−7.04, −2.13] | 7/10 | 1/10 | 1/10 |
| Taiwan Credit | URS-ADB − ADB | A | −0.55 [−1.08, −0.03] | −0.42 [−2.34, +1.44] | 15/30 | 2/30 | 1/30 |
| Taiwan Credit | URS-ADB − ADB | B | −0.55 [−0.96, −0.16] | −3.18 [−7.52, +1.03] | 7/10 | 1/10 | 1/10 |
| Adult Census | RRS-ADB − URS-ADB | A | +2.45 [+1.73, +3.14] | −11.61 [−15.92, −4.26] | 27/30 | 27/30 | 25/30 |
| Adult Census | RRS-ADB − URS-ADB | B | +1.94 [+0.61, +3.25] | −11.43 [−17.55, −4.63] | 8/10 | 8/10 | 7/10 |
| Adult Census | RRS-ADB − ADB | A | +0.33 [−0.23, +0.89] | −4.88 [−8.31, +1.59] | 26/30 | 25/30 | 23/30 |
| Adult Census | RRS-ADB − ADB | B | −1.10 [−1.60, −0.61] | +5.99 [+2.27, +10.41] | 2/10 | 8/10 | 2/10 |
| Adult Census | URS-ADB − ADB | A | −2.12 [−2.80, −1.49] | +6.73 [+3.34, +10.08] | 1/30 | 24/30 | 0/30 |
| Adult Census | URS-ADB − ADB | B | −3.05 [−4.26, −1.84] | +17.41 [+12.78, +22.28] | 0/10 | 9/10 | 0/10 |

On Adult Census the weighted-versus-uniform comparison met the joint criterion while recall fell by more than two points in at least one group on 25 of 30 A assignments and seven of ten B splits. The margin concerns overall BA. A smaller gap can coexist with lower group recall. [Adult Census details](adult-t3.md) · [COMPAS historical cohort limitation](compas-d21.md)

## Which models received weights inside Exponentiated Gradient?

Exponentiated Gradient (EG) calls an estimator repeatedly with weights derived from signed costs. These weights arise from the reduction. The reweighing vector used by RW plays no part in EG. The campaign recorded 18,279 estimator calls in 312 fits and kept weight summaries for 2,526 retained predictors. The logs cannot establish the weight spread for calls whose predictors were discarded.

The last two columns count **fits** with at least one qualifying predictor. Active means positive mixture mass. For this audit, a nonuniform vector has a maximum minus minimum above 10⁻¹². The export also reports exact floating-point inequality. Of 2,284 summaries with unequal extrema, 2,214 exceeded the tolerance. This display rule has no effect on the models or outcome estimates.

| Dataset | EG model | Fits | Calls | Retained | Active | Fits with nonuniform weights | Fits with active nonuniform weights |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| German Credit | EG-LR | 39 | 902 | 550 | 116 | 39 | 39 |
| German Credit | EG-RF | 39 | 9,906 | 39 | 39 | 0 | 0 |
| COMPAS | EG-LR | 39 | 989 | 329 | 117 | 39 | 39 |
| COMPAS | EG-RF | 39 | 882 | 468 | 112 | 39 | 39 |
| Taiwan Credit | EG-LR | 39 | 1,801 | 444 | 44 | 39 | 39 |
| Taiwan Credit | EG-RF | 39 | 1,398 | 80 | 39 | 30 | 22 |
| Adult Census | EG-LR | 39 | 1,005 | 532 | 114 | 39 | 39 |
| Adult Census | EG-RF | 39 | 1,396 | 84 | 39 | 28 | 23 |

For example, the German Credit EG forest at s0 and training seed 1000 made 254 calls and retained one predictor. Its weight vector was all ones. All 39 distinct German EG forest fits had no retained predictor above the spread tolerance. [EG comparisons and limitations](experiment-t5.md)

## Where did the fitted scores go?

The six parent models were baseline and reweighted logistic regression and random forest, the neural control and ADB. Calibrated equalized odds (CEO) and threshold optimization (TO) used the actual parent’s validation scores to fit their rules. For each completed child we verified the parent IDs, validation rows and stored parent scores on validation and test, then replayed the fitted rule at prediction seed 3000. Each parent stayed fixed. TO outputs favorable-decision probabilities. CEO transforms scores under a weighted error-cost constraint. [Calibration checks](experiment-a-calibration.md) · [Direct postprocessor comparisons](experiment-t5.md)

Each dataset has 39 distinct combinations of training seed and split after counting the shared reference run once. The Fits column includes all 16 upstream systems. The Parents column counts the six systems supplying scores. The Changed columns count completed children that changed at least one test decision relative to their parent. Dataset links open the detailed tables and supporting JSON.

| Dataset | Fits | Parents | CEO completed | CEO failed | CEO changed | TO completed | TO failed | TO changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [German Credit](german-t3.md) | 624 | 234 | 176 | 58 | 174 | 234 | 0 | 234 |
| [COMPAS](compas-t3.md) | 624 | 234 | 234 | 0 | 234 | 234 | 0 | 234 |
| [Taiwan Credit](taiwan-t3.md) | 624 | 234 | 234 | 0 | 234 | 234 | 0 | 234 |
| [Adult Census](adult-t3.md) | 624 | 234 | 234 | 0 | 234 | 234 | 0 | 234 |

Of 936 CEO attempts, 878 completed. Each of the 58 German failures had a mixing rate above one and blocked its prediction. The parent was still available. All 936 TO fits completed. The count of changed decisions measures output differences, while the score hashes establish which parent was used.

## Reading the evidence

- [Paired outcomes](experiment-t3.tsv) give the two metrics in their original units. Multiply by 100 for percentage points. Empty interval columns belong to the other design or a verified single fixed-test value. Event counts repeat across the two metric rows.
- [Parent fits](experiment-t3-fits.tsv) give the route, settings, hashes, neural batch counts and EG diagnostics. Fields that apply only to other estimators are empty. A and B flags identify the shared runs.
- [Training draws](experiment-t3-sampling.tsv) give one row per dataset and split, with group and outcome counts before and after sampling. The source row IDs and draws remain in the campaign store.
- [Postprocessor links](experiment-t3-lineage.tsv) identify each child, its actual parent and the successful rule or failed fit. Failed requests have no test decision count.

## Reproduction

Run in the reference environment with the frozen synthetic fixture, prepared splits, campaign store and linked A, F1, B and D evidence. This command reads saved outputs, replays the checks and rebuilds the tables without training.

~~~powershell
.\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_t3
~~~
