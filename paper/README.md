# FairLens results index

[Study overview](../README.md) · [Supplementary exports](supplement.md) · [Claim register](claim_evidence.csv) · [All figures](figures) · [Reproduction guide](../docs/REPRODUCE.md)

Choose a question below to open a result page. Most pages link to a tab-separated export for analysis and a JSON report for provenance. Large files may be easier to read in a local checkout.

**Replaying these results.** For public verification in PowerShell, run `& $python -B -m scripts.reproduce_paper --aggregate` after [environment setup](../docs/REPRODUCE.md#1-environment). The regeneration snippets in the generated table pages describe the authors’ analysis environment. Many assume access to the private campaign store and write to the table directory by default. Public replay uses a temporary directory.

## Start with a research question

| Question | Read | Inspect the evidence |
| --- | --- | --- |
| Who was included, and which outcome is favorable? | [T1 · Cohorts and groups](tables/experiment-t1.md) | [Cohort counts](tables/experiment-t1.tsv) · [Split checksums and support](tables/experiment-t1-splits.tsv) |
| Which earlier numbers could be reconstructed? | [T2 · Track L and the Adult balancing branch](tables/experiment-t2.md) | [Source comparisons](tables/experiment-t2-sources.tsv) · [Cumulative changes](tables/experiment-t2-changes.tsv) |
| Which model used the weights, and which scores were reused? | [T3 · Stage inputs and controls](tables/experiment-t3.md) | [Fitted models](tables/experiment-t3-fits.tsv) · [Training draws](tables/experiment-t3-sampling.tsv) · [Parent and child records](tables/experiment-t3-lineage.tsv) |
| Can changing a prediction seed change the conclusion? | [T4 · Experiment P](tables/experiment-p.md) | [Spread over 30 seeds](figures/experiment-p-spread.png) · [Paired differences](tables/experiment-p-differences.tsv) |
| How do methods compare within a model family or on the same fitted parent? | [T5 and F4 · Experiments A and B](tables/experiment-t5.md) | [Paired means](tables/experiment-t5.tsv) · [All matched blocks](tables/experiment-t5-blocks.tsv) · [Group recall](tables/experiment-t5-events.tsv) |
| Do encoding and access to the protected attribute matter? | [T6 and F5 · Experiment D](tables/experiment-d.md) | [Changes by split](tables/experiment-d-primary.tsv) · [Changes to individual systems](figures/experiment-d-edges.png) |
| Do adversary weight and training duration matter? | [T7 · Experiment F](tables/experiment-f.md) | [All eight settings](figures/experiment-f-sensitivity.png) · [Results by seed](tables/experiment-f-primary.tsv) |

## Training seeds and splits

[Experiment A](tables/experiment-a-f1.md) varies 30 training seeds on one split. [Experiment B](tables/experiment-b.md) varies ten splits at one training seed. Both use the same 39 main comparisons and five policy sensitivities. [Experiment C](tables/experiment-c.md) crosses ten splits with ten training seeds for a subset of comparisons.

| Dataset | Training seeds (A) | Data splits (B) | Crossed design (C) | Within-family and postprocessor comparisons (T5) |
| --- | --- | --- | --- | --- |
| Adult Census | [Intervals](tables/adult-a-f1.md) · [Reliability](tables/adult-a-reliability.md) | [Results](tables/adult-b.md) · [Figure](figures/adult-b-splits.png) | [Matrices](tables/adult-c.md) | [Table](tables/adult-t5.md) · [Figure](figures/adult-f4.png) |
| COMPAS | [Intervals](tables/compas-a-f1.md) · [Reliability](tables/compas-a-reliability.md) | [Results](tables/compas-b.md) · [Figure](figures/compas-b-splits.png) | [Matrices](tables/compas-c.md) | [Table](tables/compas-t5.md) · [Figure](figures/compas-f4.png) |
| German Credit | [Intervals](tables/german-a-f1.md) · [Reliability](tables/german-a-reliability.md) | [Results](tables/german-b.md) · [Figure](figures/german-b-splits.png) | [Matrices](tables/german-c.md) | [Table](tables/german-t5.md) · [Figure](figures/german-f4.png) |
| Taiwan Credit | [Intervals](tables/taiwan-a-f1.md) · [Reliability](tables/taiwan-a-reliability.md) | [Results](tables/taiwan-b.md) · [Figure](figures/taiwan-b-splits.png) | [Matrices](tables/taiwan-c.md) | [Table](tables/taiwan-t5.md) · [Figure](figures/taiwan-f4.png) |

### Reading a comparison

A difference is the **first system minus the second**. Higher balanced accuracy (BA) and a smaller equalized-odds gap favor the first system. The gap is the larger absolute group difference in true-positive or false-positive rates. A joint improvement requires a smaller gap with at most two percentage points of BA loss. Either group’s recall can still fall.

For example, [Adult ADB versus its neural control](tables/adult-a-c2.md) shows a mean gap difference of −1.21 points. The fixed-test interval [−2.37, −0.02] resamples seed pairs. The combined interval [−12.48, +9.91] also resamples test observations, keeping duplicate blocks together. Only the first interval excludes zero. [All paired values](tables/experiment-a-f1.tsv)

Tables label percentage-point changes. Many exports retain the original scale, so a difference of 0.01 in proportions is one percentage point. Check the units and the valid-pair count before comparing values. A blank cell can indicate a missing or undefined value. [Coverage and exclusions](supplement.md)

### Experiment A by comparison

| ID | What changes |
| --- | --- |
| [C1](tables/experiment-a-c1.md) | Reweighing versus the unweighted baseline for five model families |
| [C2](tables/experiment-a-c2.md) | Adversarial debiasing (ADB) versus the matched neural network |
| [C3](tables/experiment-a-c3.md) | Weighted resampling, uniform resampling or the original rows for ADB |
| [C4](tables/experiment-a-c4.md) | Exponentiated Gradient versus baseline and reweighted classifiers within a family |
| [C5](tables/experiment-a-c5.md) | Each postprocessor versus its own fitted parent |
| [C6](tables/experiment-a-c6.md) | Calibrated equalized odds (CEO) versus threshold optimization on the same fitted parent |
| [C7](tables/experiment-a-c7.md) | The validation guard versus its candidate and fallback at four minimum group sizes |
| [S1](tables/experiment-a-s1.md) | Logistic regression versus random forest as the reweighted fallback |
| [S2](tables/experiment-a-s2.md) | The adaptive policy versus a fixed CEO cost |

### Why the validation threshold matters

German Credit has 38 observations in the smaller validation group. At minimum sizes of 50 and 100, the main guard must choose the reweighted forest. The figure therefore shows a zero difference against that forest for both outcomes at these thresholds. Thresholds that select the same models share a row. [Selections by dataset](tables/experiment-a-c7.md) · [Event counts](tables/experiment-a-reliability.md)

[![Paired changes in balanced accuracy and equalized-odds gap for guard and adaptive policies across four datasets](figures/experiment-a-policies.png)](figures/experiment-a-policies.png)

## Additional checks

- [Calibration of parent probabilities](tables/experiment-a-calibration.md) shows Brier scores and reliability diagrams by group.
- [COMPAS cohort sensitivity](tables/compas-d21.md) applies the screening-date restriction to test observations while keeping the fitted models fixed.
- [Experiment G](../docs/phase2/four_dataset_repeatability_eg_contract_2026-11-20.json) records three repeats of 244 configurations on the reference laptop. The [separate two-laptop comparison](../docs/phase2/cross_machine_2026-12-04.json) covers a smaller synthetic workload.
- [Historical source review](../docs/phase0/literature_update_2026-12-17.md) explains which details of the published pipeline remain unresolved.
- [Claim checks](../docs/results-review-2026-12-15.md) record review scope and caveats. The [claim register](claim_evidence.csv) cites the supporting files for each claim.

## File inventory

The [tables directory](tables) holds 238 Markdown pages, 42 TSVs and 220 JSON reports. Current results use 219 of those reports. [The earlier German Credit C1 random-forest report](tables/german-a-c1-rf-7013b505abb86eaa.json) is preserved for provenance and excluded from the 499-file replay. Follow the report linked by the relevant current table when several filenames share a prefix.

The replay also checks [five supplementary exports](supplement) and [27 figures](figures) in addition to those 499 files. See the [supplement guide](supplement.md) for row counts, units and the scope of each analysis.

## Run records and analysis settings

The [per-run results](runs/README.md) provide whole-partition metrics and failure status. Use the [experiment configurations](../configs/README.md) to match a stage to its design and the [calculation checks](../docs/RUN_CHECKS.md) to verify covered comparisons. See the [reproduction checklist](../docs/REPRODUCIBILITY.md) for the scope of the public evidence and access to restricted inputs.
