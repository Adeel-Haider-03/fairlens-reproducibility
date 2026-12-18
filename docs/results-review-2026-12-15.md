# Results review · 15 December 2026

**Updated 18 December 2026.** This record preserves the 15 December checks and corrects the interpretation of the [local rebuild](phase2/change_control_2026-12-14_reproduce_entry_point.md#result-15-december-2026), the protocols behind the Adult estimates and the scope of the comparisons. The 17 December arithmetic audit confirmed all 624 A/B co-primary contrast means and 860 intervals from saved predictions to within 10⁻¹² on the original scale. The [audit code](reviews/2026-12-17/check_primary.py) uses the original assignments, existing fits, private predictions and prepared Adult data. The [historical summary check](reviews/2026-12-17/check_historical.py) runs from released TSVs alone.

The [reproduction guide](REPRODUCE.md) separates the public aggregate replay from rebuilding estimates on the original machine. The [publication note](PUBLICATION.md) distinguishes the original internal freeze from the public plan and archive.

## What was checked on 15 December

| Check | Result |
| --- | --- |
| Local default rebuild (`scripts.reproduce_paper`) | In 491.6 min, 216 table files matched byte for byte and 283 matched after allowing changed script fingerprints and dependent references. All 27 figures matched before the formatting update. The default permits verified cache reuse. |
| Full unit test suite (`python -B -m unittest discover -s tests`) | The recorded run passed in 360 s without changing the result files. The current public suite has [conditional skips](REPRODUCE.md#5-tests). |
| Fixed sentences in the 13 table generators | The review checked about 70 result statements against the evidence JSON and TSV exports. |
| [Claim register](../paper/claim_evidence.csv) | The previous checker counted all 51 rows as matches, including three open items without a check. The current checker counts open items separately. |
| Wording across all 238 table pages | The review found no causal, "significant", "proves" or leakage claims or encoding errors. |
| All 27 figures inspected | The review identified number formatting issues in 14 figures. |
| Consistency across experiments | C, P, F1, T3, T5 and calibration stop if shared A or B runs differ. Spot checks agreed. German RW-LR − B-LR at s0 and seed 1000 gave −0.83 in A and B. |
| COMPAS source properties in T1 (aggregate check of the source file) | Every age equals completed years on 19 April 2016, 1–4 years above age at screening. All 998 people screened after 1 April 2014 are recorded recidivists (36.2% before). |
| [German RW-LR − B-LR gap interval](../paper/tables/german-a-c1-lr.md) | The registered combined interval is [−21.02, +21.02]. The earlier review recorded [−21.02, +21.59] from a separate stratified resample of the same predictions. The models differ on 5 of 200 test rows. |
| CEO mixing rates | The [Experiment F check](../scripts/f_predictions.py) compares rates to an independent calculation from weighted validation costs with absolute tolerance 10⁻¹². This checks mixing rates within that experiment. |

## Issues found

The corrections below change how to describe the evidence. The registered numerical estimates are unchanged.

1. **Number format in figures. Fixed on 15 December.** The Taiwan F4 figure showed "−4.6e−05" (EG-LR − RW-LR, B, balanced accuracy), the F3 figures showed variance components such as "7e−4", and several figures printed signed zeros ("−0.00", "+0.00") coloured by the sign of a rounded value. The figure scripts now never use scientific notation. Values print with two decimals, three below 0.005, and an unsigned zero below 0.0005, which keeps the sign of interval bounds such as −0.001. Variance components below 0.001 use four decimals. The B and D footnotes say that a zero can mark a difference below 0.0005 points. 14 of 27 figures changed (all B, D and F3 figures, the policy figure and Taiwan F4). No plotted position, interval or table changed. The [figure tests](../tests/test_figure_d.py) cover the new rule, and `scripts.reproduce_paper --aggregate` re-renders all 27 byte for byte.
2. **No variation observed across the 30 tested seeds for XGBoost and LightGBM.** For both families the baseline and reweighted paths produced identical scores and decisions across the tested seeds on each dataset. This does not establish invariance beyond those observations. The logistic paths have separate [implementation evidence](../paper/tables/experiment-a-f1.md#repeated-and-fixed-values).
3. **"All CEO failures were on German Credit" holds for A and B only.** Experiment F also has CEO failures on COMPAS (3) and Taiwan (1), and Experiment D has two on Adult (CEO(B-LR), ordinal with A, s3 and s9). Every failure had a mixing rate outside [0, 1]. Keep the scope explicit in the manuscript.

## Findings by research question

Differences are in percentage points. A varies 30 training seeds on split s0. B varies ten splits at training seed 1000. The designs share the s0 run at training seed 1000. Higher balanced accuracy (BA) and a narrower equalized-odds (EO) gap are favorable. The joint criterion requires a narrower gap with at most two points of BA loss.

**RQ1 · Reconstruction.** The [historical reconstruction](../paper/tables/experiment-t2.md) matched 240 of 384 archived FYP means at four decimals. All baseline and reweighing means matched. ADB and the final policy matched only on German Credit. None of the 96 comparable Table II entries matched at four decimals. The other 24 entries concerned SMOTE. For Adult, the four reconstructed baseline accuracies exceeded their respective paper values by 6.00–6.78 points. Table II reports 96.20–97.01% for adversarial debiasing (ADB). None of our three designs attained that range.

| Adult mean accuracy | ADB | Final or postprocessed system |
| --- | ---: | --- |
| [Historical, five indices](../paper/tables/experiment-t2-sources.tsv) | 85.16% | 83.95% historical policy |
| [Controlled A](../paper/tables/adult-a-c5-ceo-adb-c17277b81138763d.json) | 85.17% | 84.79% CEO(ADB) |
| [Controlled B](../paper/tables/adult-b-endpoints.tsv) | 85.68% | 85.27% CEO(ADB) |

The original aggregation and implementation remain uncertain. The [source update](phase0/literature_update_2026-12-17.md) discusses a related thesis with a different use of ADB predictions. Its listings cannot identify the code that produced Table II. The observed differences do not establish leakage or any other cause.

**RQ2 · What passes between stages.** In the [pinned AIF360 0.6.1 path](../paper/tables/experiment-t3.md), ADB trains a fresh network and ignores instance weights in both losses. In the synthetic control, changing weights changed zero of 128 ADB test scores and all 128 logistic regression scores. Across A and B, 878 of 936 calibrated equalized odds (CEO) fits completed. The 58 failures were on German Credit, each with a mixing rate above one. All 936 threshold optimization (TO) fits completed.

**RQ3 · Seeds, splits and prediction randomness.** Across splits, reweighing narrowed the mean EO gap in 19 of 20 dataset-model comparisons, while mean BA fell in 14 of 20. On COMPAS the reweighted forest met the joint criterion on all 30 A seeds while the reference group's recall fell by more than two points on 18. With the fitted model fixed, the prediction seed alone changed whether the criterion was met in 22 of 86 evaluable comparisons. In the exploratory crossed design, the training seed was the largest variance component for ADB − NN on COMPAS. For the forest comparison the residual (interaction plus implementation variation) was largest on all four datasets.

**RQ4 · Is the behaviour specific to ADB and CEO?**
- In [A](../paper/tables/experiment-a-c2.md), ADB had lower mean BA than the matched neural control on all four datasets. Two combined BA intervals included zero. The gap widened on German Credit (+15.54 [+2.07, +25.08]). No combined gap interval fell entirely below zero. On [Adult](../paper/tables/adult-a-c2.md), the gap narrowed by 1.21 points with a fixed-test interval of [−2.37, −0.02] and a combined interval of [−12.48, +9.91].
- In B, ADB was worse on both measures on all ten [German Credit](../paper/tables/german-b.md) splits (mean −11.06 BA, +37.00 gap). On [Adult](../paper/tables/adult-b.md) the mean gap narrowed by 2.68 [−4.78, −0.53] and BA fell by 0.53 [−0.80, −0.26].
- [CEO targets weighted score error](../paper/tables/experiment-t5.md). The measured EO gap uses thresholded decisions. Against the parent, CEO narrowed the mean gap in 1 of 24 A comparisons and 5 of 24 B comparisons. Mean BA fell in all 24 in each design. On matched successful blocks TO had the smaller mean gap in 23 of 24 comparisons in each design.
- For A paths classified as variable, CEO met the joint criterion in 3 of 448 evaluable assignments and TO in 280 of 480. The 240 repeated fixed-path checks per method produced 0 and 180 successes respectively. These assignments share seeds, observations and parents. The denominators differ because some CEO fits failed.
- At [150 epochs and weight 0.5](../paper/tables/experiment-f.md) the gap widened on German Credit (+61.89) and Adult, narrowed on COMPAS and was unclear on Taiwan.

**RQ5 · Representation, protected attribute and the guard.**
- Removing the race indicator on COMPAS (one-hot) reduced reweighing's gap advantage in every model family. For logistic regression it went from −16.64 to −0.18 points.
- On German Credit with ordinal predictors and no age indicator, ADB gave every test row the favourable decision on all ten splits. The gap was zero at 50% balanced accuracy.
- Restricting COMPAS test rows to screenings up to 1 April 2014 reversed the sign of at least one mean difference in 7 of 39 A and 1 of 39 B comparisons.

The [validation guard](../paper/tables/experiment-a-reliability.md) made 120 decisions at each threshold in A. One CEO(ADB) candidate failed. Of the 119 evaluable candidates, 118 had lower BA or a wider EO gap than the reweighted forest. Counts below apply to **each threshold separately**. The same seeds recur. The rejected-case breakdown is an additional descriptive check. The smaller German Credit validation group has 38 rows, forcing fallback at 50 and 100.

| Minimum group size | Accepted | Wider gap among accepted | Worse on both among accepted | Worse on either or both among accepted | Rejected among 118 worse candidates |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 or 25 | 114 | 103 | 76 | 113 | 5 |
| 50 or 100 | 89 | 88 | 62 | 88 | 30 |

## Limits of the evidence

A [coauthor](../CITATION.cff) who [declared independence from preparing the dataset mappings](phase2/independent_data_review_protocol-v1.json) checked those mappings. All controlled training ran on one reference machine. [Six of 37 shared fixture stages](phase2/cross_machine_2026-12-04.json) differed across laptops. The [second-student requirement was withdrawn](phase2/change_control_2026-12-15_independent_reproduction.md) and no independent retraining is established. Intervals are pointwise and the study uses no confirmatory tests (D22). COMPAS is subject to follow-up selection (D21). German Credit's small test set (200 rows, 38 in the younger group) makes its estimates coarse. The [supplement](../paper/supplement.md) documents endpoint scope, coverage and exclusions.
