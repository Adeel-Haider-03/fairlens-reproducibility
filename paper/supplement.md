# Supplementary tables

These exports bring together the [registered analyses](../research/analysis_plan.md). Follow the source filename in each row to [tables](tables) for the underlying report. Tables use original units, including proportions, counts and log ratios. Multiply differences in proportions by 100 for percentage points. A contrast subtracts the right system from the left. Higher balanced accuracy (BA) and a smaller equalized-odds gap favor the left system. The gap is the larger of the absolute differences in true-positive and false-positive rates across groups.

## S1 · Coverage and reliability

[Coverage by dataset, design and system](supplement/coverage.tsv) contains 296 records. Experiment A varies 30 training seeds on a single split. Experiment B varies ten splits at training seed 1000. Each includes 37 systems, counting the policy sensitivities. The designs share one seed–split setting. A failed fit can block a prediction used in multiple comparisons. Do not sum fit and output failures or count repeated uses as separate stages.

In A, compare the number of distinct score and decision vectors with the implementation verification flag. XGBoost and LightGBM baselines and reweighted models repeated the same outputs on all 30 seeds tested. Their flags do not establish invariance for other seeds. B leaves these fields blank. See [A failures, guard decisions and recall losses](tables/experiment-a-reliability.md), [B by split](tables/experiment-b.md), [same-machine repeatability](../docs/phase2/four_dataset_repeatability_eg_contract_2026-11-20.json) and [cross-machine comparison](../docs/phase2/cross_machine_2026-12-04.json).

## S2 · Experiment A

- [System summaries](supplement/a-systems.tsv) contain 11,840 rows. Each dataset contributes 37 systems × 80 quantities. Descriptives include sample SD and empirical quantiles over valid observations.
- [Paired comparisons](supplement/a-comparisons.tsv) contain 14,080 rows. Each dataset contributes 39 main and five sensitivity contrasts × 80 quantities. Check planned, matched and metric-valid counts, excluded seeds and undefined reasons. See [S1, alternative fallback](tables/experiment-a-s1.md) and [S2, adaptive policy](tables/experiment-a-s2.md) for the experiment labels.
- [Co-primary differences by seed](tables/experiment-a-f1.tsv) and [uncertainty by design](tables/experiment-a-f1.md) explain fixed-test and combined intervals. The latter also resample test observations under the registered scheme. Both are pointwise 95% intervals.
- [Calibration summaries](tables/experiment-a-calibration-summary.tsv), [runs](tables/experiment-a-calibration-runs.tsv) and [bins](tables/experiment-a-calibration-bins.tsv) cover the parent probabilities. See [reliability diagrams](tables/experiment-a-calibration.md).

The 80 quantities span overall, subgroup and between-group results and include counts. A blank value is missing or inapplicable. `valid_only` flags incomplete observation coverage. For each view, `full` denotes a reported full interval, `valid_draws` a conditional interval over defined draws, `single_value` a fixed result with the interval suppressed, `outside_view` an endpoint outside that view and `unavailable` no usable bounds. Read the valid and undefined replicate counts alongside each interval. The estimate stays blank when the source withholds it, even if some resamples defined a conditional interval. The consolidated tables use `Guard[t]` for the forest fallback, also called `Guard-RF[t]` in S1 source reports.

## S3 · Experiment B and the COMPAS cohort

[All B endpoints](supplement/b-endpoints.tsv) combine 25,920 rows across four datasets, with 37 systems and 44 contrasts per dataset. Columns s0 through s9 carry split values. Use the separate valid-only bounds and exclusion fields where applicable. The overlapping test sets limit inference beyond this partition procedure.

[COMPAS D21](supplement/compas-d21.tsv) gives 156 rows covering both outcomes for 39 main contrasts per design. The [screening-date restriction](tables/compas-d21.md) leaves 6,216 of 7,214 source rows eligible and changes only the test evaluation. At least one difference reversed sign in 7/39 A contrasts and 1/39 B contrasts. Ties do not count. A sign change alone does not establish a reliable difference.

## S4 · Additional experiments

[Experiment C](tables/experiment-c.md) covers BA and the gap only. See [matrices](tables/experiment-c-matrices.tsv) and [variance components](tables/experiment-c-components.tsv). The registered changes in paired comparisons for D also cover only these two outcomes. The following per-dataset exports provide the broader endpoint results for the analyses that calculated them.

| Analysis | Adult | COMPAS | German Credit | Taiwan |
| --- | --- | --- | --- | --- |
| [D · predictors](tables/experiment-d.md) | [TSV](tables/adult-d-endpoints.tsv) | [TSV](tables/compas-d-endpoints.tsv) | [TSV](tables/german-d-endpoints.tsv) | [TSV](tables/taiwan-d-endpoints.tsv) |
| [F · adversarial settings](tables/experiment-f.md) | [TSV](tables/adult-f-endpoints.tsv) | [TSV](tables/compas-f-endpoints.tsv) | [TSV](tables/german-f-endpoints.tsv) | [TSV](tables/taiwan-f-endpoints.tsv) |
| [P · prediction seeds](tables/experiment-p.md) | [TSV](tables/adult-p-endpoints.tsv) | [TSV](tables/compas-p-endpoints.tsv) | [TSV](tables/german-p-endpoints.tsv) | [TSV](tables/taiwan-p-endpoints.tsv) |

## S5 · Provenance and historical results

[T1 cohort and split audit](tables/experiment-t1.md) · [T2 historical ladder](tables/experiment-t2.md) · [Historical source comparison](tables/experiment-t2-sources.tsv) · [T3 implementation checks](tables/experiment-t3.md) · [T5 matched parents](tables/experiment-t5.md)

From the project root, run `python -B -m scripts.supplement` in the reference environment to regenerate and compare all five consolidated files. To retain a separate copy, append `--output-dir rebuilt/supplement` with a new destination. These operations read aggregate reports and exports and fit no models.
