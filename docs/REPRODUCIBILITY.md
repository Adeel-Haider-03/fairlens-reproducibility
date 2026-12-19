# Reproducibility checklist

[Setup and commands](REPRODUCE.md) · [Results index](../paper/README.md) · [Evidence register](../paper/claim_evidence.csv) · [Verification workflow](../.github/workflows/verify.yml)

This checklist distinguishes three questions. Can a reader recover the displayed results, recalculate them from saved predictions, or rerun training? Each needs different inputs. The public route works offline once the environment is installed. The other two use restricted materials.

## Requirements and evidence

| Requirement | What to inspect | Verification |
| --- | --- | --- |
| Exact versions | [Windows CPU lock](../research/environments/windows-cp311.lock.txt) and [wheel inventory](../research/environments/windows-cp311.wheels.json) | CPython 3.11.0 on Windows AMD64. The lock includes 74 exact versions and wheel hashes, including transitive dependencies and build tools. Use [step 1](REPRODUCE.md#1-environment). |
| Dataset preparation | [Source specifications](../research/configs/datasets/README.md), [preparation](../research/prepare_data.py) and [split generator](../research/smoke.py) | [Steps 3 and 4](REPRODUCE.md#3-data) check the four reconstructed CSVs, 40 split manifests and four T1 files against the registered study. The source datasets are downloaded separately. |
| Per-run results | [Stage records and schema](../paper/runs/README.md), [controlled completion](phase2/campaign_completion_2026-12-06.json) and [historical completion](phase2/legacy_completion_2026-12-14.json) | Each stage has an outcome. Failed or blocked stages have no fabricated score. Public tables include selected whole-partition metrics. Private stores retain the underlying measurements and individual outputs. |
| Configuration for each experiment | [A, B, C, D, F, G, P and L](../configs/README.md) | The planner checks eight JSON configurations, including historical D18, against the execution manifest. It can export a subset with its prerequisites. A plan identifies the work and does not execute it. |
| One-command reproduction | [Public command](REPRODUCE.md#2-verify-the-released-results) and [saved-prediction command](REPRODUCE.md#7-rebuild-every-table-from-raw-results) | The public command validates the per-run files, repeats selected calculations, then renders the paper from 224 aggregate inputs. The restricted route starts with saved predictions and a new output directory. Its [19 December run](VERIFICATION.md) changed no numerical result. |
| Interpretation of the earlier result | [Adult results](../README.md#adult-accuracy), [T2](../paper/tables/experiment-t2.md) and [source review](phase0/literature_update_2026-12-17.md) | Under the controlled protocol, the study could not reproduce the earlier Adult accuracy of 96.20% to 97.01%. The reason for the discrepancy is unknown. The evidence does not establish leakage. |

## What the public command actually checks

After setup, run the following from the repository root in PowerShell.

```powershell
& $python -B -m scripts.reproduce_paper --aggregate --keep rebuilt/public
```

The command stops on a failed check. Use an unused output path. The shorter form without `--keep rebuilt/public` runs the same checks in temporary storage.

1. The public verifier checks ten files with their originally registered hashes and verifies the redacted plan separately. [Provenance and redaction](PUBLICATION.md)
2. The configuration checker validates 32,468 controlled stages and 600 historical tasks. Experiments share some stages. A task can include several stages.
3. The [run verifier](../scripts/run_results.py) checks the released files. The [calculation checks](RUN_CHECKS.md) join prediction identifiers to per-run measurements, check the reported A and B results for the covered systems and comparisons and reconstruct the Adult means. The historical arithmetic check is separately available in [step 2](REPRODUCE.md#2-verify-the-released-results).
4. The [renderer](../scripts/replay_tables.py) uses 219 JSON reports and five historical TSVs. It regenerates 238 Markdown table pages, 37 tabular exports, 27 figures and five supplementary TSVs. The 499 current table files include the 224 inputs. One old German Credit report is retained only for provenance.

The released scalar metrics cannot recover the joint pattern of errors across individuals or the resampled test populations. The public estimates and intervals therefore remain inputs to the renderer. The per-run cross-check adds an independent arithmetic check for the covered endpoints. It cannot establish that the original labels, fitted scores or all intervals were correct.

## Access to saved predictions

Full run directories contain linkable observations, protected group membership, labels and predictions. The historical preservation ZIP also contains material outside this study's public scope. Keep these files out of commits, CI artifacts, issue attachments and release archives.

A reviewer who needs the individual records can contact the [repository owner](https://github.com/Adeel-Haider-03) with the version, datasets, requested files, intended checks and proposed storage arrangements. Use a public issue only for a general access enquiry. Exchange contact details and any sensitive material through an agreed private channel. The authors must assess disclosure risks, source permissions and the proposed access arrangements before sharing. Access is not automatic. Where transfer is unsuitable, a reviewer can request a supervised verification using the original holdings.

The reader needs only the following original items for the [portable analysis](REPRODUCE.md#7-rebuild-every-table-from-raw-results), along with a prepared public checkout.

| Relative path | Purpose |
| --- | --- |
| `artifacts/campaign/` | Batch receipts, run configurations, status, failure evidence and saved controlled predictions |
| `artifacts/track-l-v1/` and `artifacts/track-l-recovery-v1/` | Historical attempt records, including the interruption and verified recovery |
| `artifacts/full-recipes-eg-contract/` | The original 37-stage T3 fixture |
| `fairlens-pre-research-2026-11-16.zip` | Preserved historical inputs for the T2 comparison |

Keep any received stores read-only and outside the checkout. The release provides no private download URL. The public version of the protocol is sufficient for the read-only analysis. Do not restore the original correspondence.

## Limits on claims

The recorded training used a single reference laptop. The cross-machine fixture showed differences on [six of 37 synthetic stages](phase2/cross_machine_2026-12-04.json). Recalculating estimates from saved predictions is distinct from independent model training. A successful public workflow does not establish either private recomputation or independent retraining. The [supervisor review](reviewer-guide-2026-12-18.md) remains a human decision. The manuscript should retain the uncertainty about the earlier result and report both the data-access conditions and the scope of the checks.
