# FairLens · review before manuscript preparation

The study asks which published results can be reconstructed, how the mitigation stages interact and whether conclusions carry across training seeds and data splits. We would appreciate a decision on experimental completeness and on the scope of the reproducibility claim. Start at the [results index](../paper/README.md) for the experiment pages or the [results review](results-review-2026-12-15.md) for a summary. The [claim register](../paper/claim_evidence.csv) records evidence and limitations for the proposed conclusions.

| Reviewer request | Evidence to inspect | Scope or limitation |
| --- | --- | --- |
| Separate the baseline, reweighting, adversarial training and postprocessing | [Stage inputs and weight checks](../paper/tables/experiment-t3.md) · [Paired postprocessing results](../paper/tables/experiment-t5.md) | The AIF360 0.6.1 result applies to the tested implementation. The original authors’ exact pipeline is unknown. |
| Add a method that uses the base estimator and an alternative postprocessor | [Exponentiated Gradient](../paper/tables/experiment-a-c4.md) · [Threshold optimization against CEO](../paper/tables/experiment-a-c6.md) | Compare postprocessors on common successful parents. A narrower thresholded gap and a lower weighted score cost answer different questions. |
| Separate 30 training seeds from ten data splits and report paired uncertainty | [A by training seed](../paper/tables/experiment-a-f1.md) · [B by split](../paper/tables/experiment-b.md) · [P by prediction seed](../paper/tables/experiment-p.md) | The combined A intervals also resample test observations. B uses overlapping test sets. All intervals are pointwise. |
| Include overall and subgroup metrics, dispersion and failure counts | [Supplementary tables](../paper/supplement.md) · [Reliability](../paper/tables/experiment-a-reliability.md) | The 80 quantities include counts. Undefined values and failed predictions affect denominators. [C](../paper/tables/experiment-c.md) covers the two co-primary outcomes. |
| Check predictors, encoding and the guard | [Factorial comparison](../paper/tables/experiment-d.md) · [Guard versus candidate and fallback](../paper/tables/experiment-a-c7.md) | Minimum group sizes 0, 25, 50 and 100 reuse assignments. German Credit’s smaller validation group has 38 observations. |
| Bound the dataset scope and the historical comparison | [Cohorts](../paper/tables/experiment-t1.md) · [Historical reconstruction](../paper/tables/experiment-t2.md) · [Source review](phase0/literature_update_2026-12-17.md) | Four tabular datasets only. The image experiment is excluded. The Table II discrepancies do not identify their cause. |
| Supply pinned dependencies, preparation scripts, configurations and a single replay command | [Environment](../research/environments/README.md) · [Configurations](../research/configs) · [Replay code](../scripts/reproduce_paper.py) | The release regenerates the displayed results from aggregate evidence. Individual predictions and the preservation archive remain private. Rebuilding from the saved fits requires the original runtime and stores. |

## Decisions requested

1. Are the analyses and treatment of failed or undefined results sufficient for manuscript preparation? Please identify any comparison that needs more work.
2. Is the distinction between the historical reconstruction, the controlled protocol and the related thesis clear enough to avoid implying an exact replication?
3. Is public aggregate replay plus the documented private rebuild adequate for review? If additional verification is needed, please specify which outputs require independent checking.

## What an outside reviewer can check

Follow [steps 1 and 2 of the guide](REPRODUCE.md#1-environment) to verify the snapshot, check the claim register and run `python -B -m scripts.reproduce_paper --aggregate` with the pinned interpreter. The public replay verifies 224 input files and regenerates 275 table files, 27 figures and five supplementary exports. [Steps 3 and 4](REPRODUCE.md#3-data) independently check the data preparation and cohort table against the public sources. The commands printed on individual table pages describe the original analysis environment and can require private predictions.

The [public plan and archive](PUBLICATION.md) omit correspondence. Ten registered files retain their original digests. The public plan is checked separately. The internal freeze record is dated 4 December 2026, before the first public commit. A [coauthor](../CITATION.cff) reviewed all four dataset definitions and [declared independence from creating the mappings](phase2/independent_data_review_protocol-v1.json). The [second-student training requirement](phase2/change_control_2026-12-15_independent_reproduction.md) was subsequently withdrawn. No independent retraining is claimed.
