# Change control · second-student reproduction withdrawn

**15 December 2026 · Laptop A · Decided by Adeel Haider in chat on 15 December 2026**

## Change

[PLAN.md §10](../../PLAN.md#10-artifacts-environment-and-compute) states that "a second student must reproduce a dataset and all figures/tables in a fresh environment". [§13](../../PLAN.md#13-definition-of-done-and-change-control) lists the same item under experimental completion. The authors withdraw this requirement. No second-student reproduction will be run.

## Reasons

- **The team added the requirement in PLAN v3.** The separate [review checklist](../reviewer-guide-2026-12-18.md) covers pinned packages, data preparation, individual run records, configurations and a single command to regenerate the tables and figures.
- **Training is bound to laptop A.** Under D20 the controlled launcher and the T2 step verify laptop A's machine identity. A reproduction on another computer would need a separate exploratory training route and a tolerance rule for cross-machine differences, which were observed on 6 of 37 shared fixture stages.
- **The supervisor's instruction**, as reported by Adeel, is to complete the research and report the outcomes.

## Evidence that remains

- A [coauthor](../../CITATION.cff) checked all four dataset definitions and [declared independence from creating the mappings](independent_data_review_protocol-v1.json). This review covered the data definitions only.
- Same-configuration repeatability on Laptop A covered 244 configurations and 732 stages ([report](four_dataset_repeatability_eg_contract_2026-11-20.json)).
- The [15 December local rebuild](change_control_2026-12-14_reproduce_entry_point.md#result-15-december-2026) used saved fits and permitted verified reuse of cached estimates.
- Dataset acquisition and reconstruction from pinned public sources, tested in a fresh temporary directory ([research guide](../../research/README.md)).
- The cross-machine fixture result and the D20 disposition ([report](cross_machine_2026-12-04.json)).

## Scope and affected cells

- **Affected cells: none.** No procedure, dataset, seed, model, comparison or result changes.
- The withdrawal left the original internal freeze unchanged. The [public plan and archive](../PUBLICATION.md) omit correspondence.
- The manuscript must not describe the results as independently reproduced by another person or on another machine. The public [aggregate replay](../REPRODUCE.md#2-verify-the-released-results) redraws the displayed results from released evidence. Rebuilding estimates from predictions requires the internal inputs listed in [step 7](../REPRODUCE.md#7-rebuild-every-table-from-raw-results).
