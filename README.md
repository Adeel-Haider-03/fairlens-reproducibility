# FairLens reproducibility study

[Verification from saved predictions](docs/VERIFICATION.md) · [Public checks on GitHub](https://github.com/Adeel-Haider-03/fairlens-reproducibility/actions/workflows/verify.yml?query=branch%3Amain)

[Results](paper/README.md) · [Reproduction guide](docs/REPRODUCE.md) · [Per-run results](paper/runs/README.md) · [Experiment configurations](configs/README.md) · [Claims](paper/claim_evidence.csv) · [Supplement](paper/supplement.md) · [Provenance](docs/PUBLICATION.md)

FairLens studies how reweighing, adversarial debiasing (ADB) and calibrated equalized odds (CEO) interact on four tabular datasets. We reconstruct earlier results, trace which weights and scores pass between stages, and measure how conclusions change across training seeds and data splits.

In a [controlled test of AIF360 0.6.1](paper/tables/experiment-t3.md), changing instance weights changed **0 of 128** ADB test scores and **128 of 128** logistic regression scores. ADB trained a new neural network with unweighted losses. [Resampling the training rows](paper/tables/experiment-a-c3.md) is a separate experiment.

This repository contains the research code, per-run measurements and aggregate evidence. The [original FairLens application](https://github.com/Adeel-Haider-03/Fairlens) has its own repository. See the [historical source notes](backend/README.md) for the version under study.

## Verification completed on 19 December 2026

We recalculated the estimates and bootstrap intervals from saved predictions without loading previously published estimates. **All 21 analyses completed and no numerical results changed.** The comparison covered 499 current table files, 27 figures and five supplementary files. All figures matched byte for byte. Differences in the other files were confined to code fingerprints and references to regenerated reports.

This check used a separate installation on the original computer. It required restricted predictions and did not retrain the models. The [verification report](docs/VERIFICATION.md) explains how three interrupted analyses resumed and links to the [machine-readable record](docs/phase2/saved-prediction-verification-2026-12-19.json).

## Reproduce the public tables and figures

Use **Windows AMD64 and CPython 3.11.0**. Follow [setup](docs/REPRODUCE.md#1-environment) to install the 74 hash-locked packages and set `$python`. From the repository root in PowerShell, **one command regenerates the displayed results**. It needs no datasets or private files. Choose a new output folder or omit `--keep rebuilt/public` to verify in temporary storage.

```powershell
& $python -B -m scripts.reproduce_paper --aggregate --keep rebuilt/public
```

| Check | What to expect |
| --- | --- |
| Public protocol | The [public archive](docs/phase2/analysis-snapshot-v1.1-public.zip) includes ten files matching their original registered hashes and a separately checked plan with reviewer correspondence removed. |
| Configurations and runs | [Eight configurations](configs/README.md) cover the registered experiments. The [run files](paper/runs/README.md) preserve the disposition of every stage, including failures. The [calculation checks](docs/RUN_CHECKS.md) compare selected A and B estimates with the underlying per-run measurements. |
| Tables and figures | The replay verifies 219 JSON reports and five historical TSVs, then regenerates 238 Markdown pages and 37 TSVs. All **499 current table files**, **27 figures** and **five supplementary exports** must match byte for byte. |

The public command uses the released estimates. Commands embedded in individual table pages refer to the original analysis environment and may require restricted inputs.

| To go further | Start here |
| --- | --- |
| Run the 60 automated evidence checks and see the open supervisor review | [Evidence checks](docs/REPRODUCE.md#2-verify-the-released-results) |
| Review each reproducibility requirement and its limits | [Review checklist](docs/REPRODUCIBILITY.md) |
| Regenerate the datasets and 40 splits, check T1, run tests or exercise models on synthetic data | [Public steps 3–6](docs/REPRODUCE.md#3-data) |
| Check 77,808 historical summary rows against the five exported values per row | [Historical arithmetic check](docs/reviews/2026-12-17/check_historical.py) |
| Recompute estimates from saved predictions or retrain the controlled study | [Restricted inputs and training](docs/REPRODUCE.md#7-rebuild-every-table-from-raw-results) |

## Main results

**Experiment A** varies 30 training seeds on a fixed 60/20/20 split. **Experiment B** varies ten splits at training seed 1000. Both use prediction seed 3000 and share the run on split s0 at training seed 1000.

### Adult accuracy

| Protocol | ADB | Final system | Final accuracy |
| --- | ---: | --- | ---: |
| [Historical reconstruction across five indices](paper/tables/experiment-t2.md) | 85.16% | Historical selection policy | 83.95% |
| [Controlled A across training seeds](paper/tables/adult-a-c5-ceo-adb-c17277b81138763d.json) | 85.17% | CEO after ADB | 84.79% |
| [Controlled B across data splits](paper/tables/adult-b-endpoints.tsv) | 85.68% | CEO after ADB | 85.27% |

The [original paper](https://doi.org/10.1109/TENSYMP63728.2025.11145004) reported **96.20% to 97.01%** for Adult after reweighing and ADB. Neither controlled design recovered that range. The [historical reconstruction](paper/tables/experiment-t2-sources.tsv) matched 240 of 384 archived project means and 0 of 96 comparable Table II entries at four decimals. The other 24 entries involve SMOTE, which we did not run.

[Listing B.4 of the first author’s thesis](https://www.researchbank.ac.nz/server/api/core/bitstreams/be63e5bb-a916-43a9-b758-868bd00a53a2/content#page=128) illustrates a random forest trained on ADB predictions. We could not confirm which implementation or aggregation rule produced the paper’s Table II. The discrepancies do not establish leakage. [Source review and prior work](docs/phase0/literature_update_2026-12-17.md)

### Accuracy and fairness together

Higher balanced accuracy (BA) and a smaller equalized-odds gap are favorable. The gap is the larger of the absolute group differences in true-positive and false-positive rates. Differences below are in percentage points.

- **ADB versus a matched neural control.** Mean BA fell on all four datasets in [A](paper/tables/experiment-a-c2.md). No combined gap interval lay entirely below zero, although the [Adult fixed-test interval](paper/tables/adult-a-c2.md) favored ADB. In [B on Adult](paper/tables/adult-b.md), the gap narrowed by 2.68 points [−4.78, −0.53] while BA fell by 0.53. [German Credit](paper/tables/german-b.md) worsened on both measures on every split.
- **Postprocessing.** CEO targets weighted score error. Compared with its parent, CEO narrowed the mean thresholded gap in 1 of 24 A comparisons and 5 of 24 B comparisons. Mean BA fell in all 24 in each design. On the [same fitted parents](paper/tables/experiment-t5.md), threshold optimization had a smaller mean gap than CEO in 23 of 24 comparisons in each design.
- **Validation guard.** In A, 118 of 119 evaluable candidates using CEO after ADB had lower BA or a wider gap than the reweighted forest. One candidate failed. The [guard](paper/tables/experiment-a-c7.md) rejected 5 of those 118 at each minimum group size of 0 and 25, and 30 at each of 50 and 100. These descriptive counts reuse the same assignments across thresholds. [Reliability and exclusions](paper/tables/experiment-a-reliability.md)
- **Prediction randomness.** In 22 of 86 evaluable comparisons, varying only the [prediction seed](paper/tables/experiment-p.md) changed whether the gap narrowed with at most two points of BA loss.

## Study map

| Analysis | What varies |
| --- | --- |
| [A · Training seeds](paper/tables/experiment-a-f1.md) and [B · Data splits](paper/tables/experiment-b.md) | Each design covers 39 main comparisons and five policy sensitivities per dataset. |
| [C · Crossed design](paper/tables/experiment-c.md) | Ten splits crossed with ten training seeds for selected comparisons of BA and the gap. |
| [D · Predictors](paper/tables/experiment-d.md) | One-hot or ordinal encoding, with or without the protected attribute as a predictor. |
| [F · Training settings](paper/tables/experiment-f.md) | Two training durations and four adversary weights. |
| [P · Prediction seeds](paper/tables/experiment-p.md) | Thirty prediction seeds per fixed fit. |
| [G · Repeatability](docs/phase2/four_dataset_repeatability_eg_contract_2026-11-20.json) | Three repeats of 244 configurations on the reference machine. |
| [Track L · Historical study](paper/tables/experiment-t2.md) | Earlier project code, seven cumulative corrections and a class-balanced Adult branch. |

Of **32,468 controlled stages**, 31,727 succeeded, 327 failed numerically and 414 were blocked. Track L accounted for 4,080 historical stages separately. See the [results index](paper/README.md) for failure counts, subgroup results and figures.

## Data and methods

| Dataset | Source rows | Protected attribute |
| --- | ---: | --- |
| [Adult Census](https://archive.ics.uci.edu/dataset/2/adult) | 48,842 | Race |
| [COMPAS](https://github.com/propublica/compas-analysis) | 7,214 | Race |
| [German Credit](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) | 1,000 | Age above 25 |
| [Taiwan Credit](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) | 30,000 | Sex |

The [dataset specifications](research/configs/datasets/README.md) define the sources, groups and outcomes. The preparation scripts generate datasets and splits locally. Compare them against [Table T1](paper/tables/experiment-t1.md) and the [split checksums](paper/tables/experiment-t1-splits.tsv).

The [run exports](paper/runs/README.md) include whole-partition metrics, identifiers, settings and status. The preservation archive and full run stores remain private. Some predictions can be linked to source rows, group membership and outcomes. See [access and verification](docs/REPRODUCIBILITY.md#access-to-saved-predictions).

| Directory | Contents |
| --- | --- |
| [research/](research/README.md) | Data preparation, model recipes, validation policies, evaluation, execution and [environment lock](research/environments/README.md) |
| [scripts/](scripts) and [tests/](tests) | Analysis drivers, [replay entry point](scripts/reproduce_paper.py), checks and test fixtures |
| [paper/](paper/README.md) | Result tables, figures, full-precision evidence, supplementary exports and claim register |
| [docs/](docs) | [Source checks](docs/phase0), [method validation](docs/phase1), [protocol evidence](docs/phase2) and [results review](docs/results-review-2026-12-15.md) |
| [backend/](backend/README.md) | Historical implementation examined by Track L |

## Protocol and limitations

The team recorded an **internal protocol freeze** on 4 December 2026, before controlled training. The [freeze ledger](docs/phase2/campaign-gates-protocol-v1.json) retains the original digests. The [public study plan](PLAN.md) omits reviewer correspondence. The [statistical analysis plan](research/analysis_plan.md) is version 1.1. The public checks establish file consistency. They cannot independently date the original freeze.

- The [dataset reviewer](docs/phase2/independent_data_review_protocol-v1.json) was a coauthor who declared independence from creating the original mappings. The [worksheet](docs/phase2/manual-data-review.md) specifies that scope.
- Controlled training ran on one laptop. A [shared synthetic fixture](docs/phase2/cross_machine_2026-12-04.json) differed on 6 of 37 stages on a second laptop. The [15 December decision](docs/phase2/change_control_2026-12-15_independent_reproduction.md) withdrew the second-student requirement. Independent retraining and a complete external reproduction remain unverified.
- The [15 December rebuild](docs/phase2/change_control_2026-12-14_reproduce_entry_point.md) allowed cached estimates. The [19 December verification](docs/VERIFICATION.md) separately recalculated the bootstrap intervals from saved predictions.
- The 95% intervals are pointwise and exploratory. Test sets overlap across splits. We ran no confirmatory tests or multiplicity adjustment.
- Baseline and reweighted XGBoost and LightGBM produced identical scores and decisions across the 30 tested seeds per dataset. [Those observations](paper/tables/experiment-a-f1.md#repeated-and-fixed-values) do not establish invariance to other seeds.
- The [COMPAS screening-date restriction](paper/tables/compas-d21.md) reversed at least one mean difference in 7 of 39 A comparisons and 1 of 39 B comparisons. German Credit had only 38 younger people in its 200-row test set.

**Review status as of 19 December 2026.** The tabular experiments and the verification from saved predictions are complete. Supervisor and external review remain open. [Questions for review](docs/reviewer-guide-2026-12-18.md)

## Citation and licensing

Please cite the version you used. [CITATION.cff](CITATION.cff) provides the study metadata. The original paper is Loganathan, Sharifzadeh and Keivanmarz, [*Towards Improving Fairness in AI Systems: A Framework for Bias Mitigation*](https://doi.org/10.1109/TENSYMP63728.2025.11145004), IEEE TENSYMP 2025.

The [MIT License](LICENSE) covers code. The tables, figures, evidence and claim register in `paper/` use [CC BY 4.0](paper/LICENSE). Use each dataset under its source’s terms.

This work was carried out at the Department of Computer Science and IT, University of Engineering and Technology Peshawar, under the supervision of Dr. Imran Khalil.
