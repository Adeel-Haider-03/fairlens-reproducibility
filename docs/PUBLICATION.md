# Public evidence and provenance

[Results index](../paper/README.md) · [Reproduction guide](REPRODUCE.md) · [Claim register](../paper/claim_evidence.csv)

## What changed in v1.1.0

The [review checklist](REPRODUCIBILITY.md) maps the reproduction requirements to files and commands. This version adds [per-run measurements](../paper/runs/README.md), [experiment configurations](../configs/README.md), [independent arithmetic checks](RUN_CHECKS.md) and a [saved-prediction analysis](REPRODUCE.md#7-rebuild-every-table-from-raw-results). It preserves the original registration and public redactions. No changes to scientific values in the published tables or figures were needed. The software release number and the study's internal analysis version are separate.

The public run tables are allowlisted exports of saved measurements. No per-person score, outcome, protected-group value or row key is included. Distinct executions of the repeatability protocol can have the same configuration ID as a campaign stage. The two sources remain separate. See the [run file guide](../paper/runs/README.md) before comparing them.

## Original public edition v1.0.0

The 18 December 2026 release contains the tabular study, aggregate reports, figures, source checks, comparison code and supplementary exports. The [original application](../backend/README.md) is maintained separately. The release includes neither the datasets nor the private preservation archive, campaign outputs or individual predictions. Some private output fields can be linked to source rows, group membership and outcomes. Any distribution of those records requires a separate review.

| Date in the research records | Event | Scope |
| --- | --- | --- |
| 4 December 2026 | [Internal protocol freeze](phase2/campaign-gates-protocol-v1.json) | The [approval record](phase2/analysis_plan_2026-12-04.json) identifies 11 files and an archive. The publication date cannot independently establish when the internal decision occurred. |
| 6 December | [Controlled campaign completed](phase2/campaign_completion_2026-12-06.json) | 32,468 terminal stages on the reference laptop, including failures and blocked stages. |
| 15 December | [Local rebuild](phase2/change_control_2026-12-14_reproduce_entry_point.md) and [change of reproduction requirement](phase2/change_control_2026-12-15_independent_reproduction.md) | A rebuild from saved fits allowed verified cache reuse. The project withdrew the second-student retraining requirement. |
| 18 December | Public evidence edition | The public history was replaced to omit reviewer correspondence. Remaining changes cover reporting, verification and documentation. The original estimated values and figures are unchanged. |
| 19 December | [Verification from saved predictions](VERIFICATION.md) | All published estimates and intervals were recalculated from saved predictions without cached estimates. No numerical result changed. No model was retrained. |

A coauthor reviewed all four dataset mappings and [declared independence from creating those mappings](phase2/independent_data_review_protocol-v1.json). This role is distinct from external review and independent retraining. Supervisor review remains open. No independent full reproduction is claimed.

## What was redacted

The [public plan](../PLAN.md) preserves the registered text through the end of the project log. A short notice replaces the private correspondence in Appendix A. The [public v1.1 ZIP](phase2/analysis-snapshot-v1.1-public.zip) includes the same public plan and ten unmodified registered files. The [recovered v1.0 archive](phase2/analysis-snapshot-v1.0-recovered-2026-12-04.zip) contains no correspondence and is unchanged. Never restore private copies of the plan or archive to the public repository. Start new work from a fresh clone of the published branch.

| Object | SHA-256 |
| --- | --- |
| Original study plan, private | `f1326a227caca1d2d156801d6153c46b6ecc6f03ae2c9804d28ae1a3cab00215` |
| Public study plan | `2b769a87a500ba8b747dbc140c03785455ea0635d49e8a116aeaa6a4eee56f20` |
| Original v1.1 archive, private | `1751b64056f9be665461d9756c003dee6cb80c6da4a9b7ab6a9f60a390db1aa5` |
| Public v1.1 archive | `ef5c3b4d0df6afb7a6a06237f2a0245dca870bf63e57f43960087106f25f3489` |

The original ledger, approval, registered verification code and numerical report bindings still identify the original study. With the public checkout, use `python -B -m scripts.verify_public_snapshot`. The [public verification code](../scripts/verify_public_snapshot.py) pins the original ledger and approval by digest. For the duration of public reporting, it supplies a separate in-memory file inventory to the [registered comparison function](../scripts/verify_analysis_snapshot.py). Only the plan digest and the archive path and digest differ. The comparison checks every ZIP member against its expected hash and its working file. The ledger and signed data review are still checked against the original references.

The output distinguishes ten original file matches from verification of the redacted public plan. It cannot authenticate the withheld text. No approval or signed file is rewritten. Original execution and the original internal driver require all 11 registered files. The separate read-only portable analysis uses the public derivative and independently verifies the saved execution identities. It cannot authorize new training. See [historical verification](HISTORICAL_REPLAY.md).

## Interpreting the checks

- The aggregate replay verifies 224 input files and regenerates 275 other table files, 27 figures and five consolidated TSVs. It leaves out one superseded German Credit JSON retained for provenance.
- [The historical arithmetic check](reviews/2026-12-17/check_historical.py) uses the five published index values per row. The [calculation from saved test labels](reviews/2026-12-17/check_primary.py) requires the private prediction store. Neither check recreates training.
- The public source and split procedure rebuilds T1 and verifies the signed audit digests. Reusing the original serialization metadata recovers the signed bytes. It does not create another signature or a new review.
- A passing [workflow](../.github/workflows/verify.yml) checks the public protocol, claim references, configuration plans, per-run exports, selected numerical calculations and aggregate replay on Windows. It does not run the private analysis or train the study models.

## Historical cross-references

The frozen documents preserve their original language and relative paths. Some references to working drafts, the completed review worksheet and private machine-comparison files cannot resolve outside the original working directory. The current public equivalents are the [study plan](../PLAN.md), [statistical analysis plan](../research/analysis_plan.md), [review form](phase2/manual-data-review.md), [recorded decisions](phase2/independent_data_review_protocol-v1.json) and [cross-machine summary](phase2/cross_machine_2026-12-04.json). For current instructions and completion status use the [reproduction guide](REPRODUCE.md) and [review questions](reviewer-guide-2026-12-18.md).
