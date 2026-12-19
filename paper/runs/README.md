# Per-run results

These four compressed TSVs retain stage outcomes and full-precision scores for whole validation and test partitions. Each row represents a stage within a particular execution. A fit, its prediction and a policy using that prediction can all have the same scores. Use the stage and configuration IDs to identify the intended comparison before averaging.

## Verify and read the files

From the repository root with the interpreter in the [setup guide](../../docs/REPRODUCE.md), run the following command. The verifier uses only the Python standard library and released files.

```powershell
& $python -B -m scripts.run_results
```

The [verifier](../../scripts/run_results.py) checks the four SHA-256 digests, headers, numeric ranges and missing values. It reconstructs the controlled run IDs using the registered parent dependencies, checks the counts and failure links, and checks the historical recovery, guard selections, G audit and synthetic fixture against their public records. The last output compares G with the later campaign. These checks cannot independently derive metrics from the private predictions.

To inspect records from Python, use the following example. Values are strings and an empty field means unavailable or inapplicable. Convert scores to numbers after filtering.

```python
from scripts.run_results import verified_rows

rows = verified_rows("controlled")
adult_adb = [
    r for r in rows if r["dataset"] == "adult" and r["stage"] == "prediction"
    and r["system"] == "ADB" and r["status"] == "success"
    and "A" in r["experiments"].split(",")
]
print(len(adult_adb))
```

Any gzip reader can decompress the TSV files. The files use an ASCII header, tabs and LF line endings. The two sets of score columns begin with `validation_` and `test_`. They contain accuracy, balanced accuracy, area under the ROC curve (`auroc`), average precision and F1 on a scale of 0 to 1. See the [evaluation code](../../research/evaluation.py) for definitions and the [historical protocol](../../docs/phase2/legacy_rung_protocol_2026-11-23.json) for label changes across historical steps.

## Which execution to use

| File | Rows | Scope |
| --- | ---: | --- |
| [controlled.tsv.gz](controlled.tsv.gz) | 32,468 | The [controlled campaign](../../docs/phase2/campaign_completion_2026-12-06.json) has 31,727 successes, 327 numerical failures and 414 blocked stages. The initial 72-stage subset also appears in a later receipt and counts once. |
| [repeatability.tsv.gz](repeatability.tsv.gz) | 732 | The [earlier G audit](../../docs/phase2/four_dataset_repeatability_eg_contract_2026-11-20.json) covers three repeats of 244 configurations. It has 726 successes, three numerical failures and three blocked stages. Keep this separate from the main campaign. |
| [historical.tsv.gz](historical.tsv.gz) | 4,085 | [Track L](../../docs/phase2/legacy_completion_2026-12-14.json) has 4,080 initial stages and five new results from one recovery. Filtering on `status == "success"` gives exactly 4,080 final results. |
| [fixture.tsv.gz](fixture.tsv.gz) | 37 | The [T3 synthetic fixture](../../docs/phase1/full-recipes-61453c34ec464939.json) has 25 model checks and 12 postprocessors. The [fixture generator](../../scripts/validate_full_recipes.py) saved empty metric objects for the 25 base checks. Their score fields are blank. All 12 postprocessor metric records are included. |

### Controlled and G fields

- Join `node_id` to the [campaign manifest](../../data/prepared/campaign/manifest-0b2a403dd197c243.json) for the complete configuration and dependency graph. The registered `run_id` hashes the configuration and parent IDs. Use the file name together with the ID to distinguish executions.
- `experiments` lists all design memberships of a node. `stage` distinguishes fit, postprocessor fit, prediction and policy. `system` is the model, postprocessor with its parent, or policy name. `split_seed`, `training_seed`, `prediction_seed` and `repeat_id` describe the registered context. Postprocessor fits show their fit prediction seed. A blank prediction seed indicates that the stage has no explicit prediction seed in its own specification.
- A blocked record identifies its failed dependency in `failed_parent_id`. Both numerical and blocked records have blank scores. `evidence_sha256` identifies the source metrics file for a success and the failure record otherwise.

### Historical and fixture fields

- The [historical bindings](../../docs/phase2/legacy_bindings_2026-12-13.json) map each historical `node_id` to the model family, correction step (`rung`), split and seed roles. There are 580 seven-stage tasks and 20 single-stage D18 tasks. One interrupted Taiwan LightGBM task retained one failed and four blocked stages. The recovery reused its successful baseline and reweighing, then completed the other five stages. `origin` distinguishes the initial and recovery records.
- `attempt_id` identifies the task execution and `stage_run_id` identifies the stage. A historical guard inherits its selected stage's scores. `selected_stage` names that source. `status_sha256` and `metrics_sha256` identify files for the whole attempt. Scores are blank for the original failed and blocked stages.
- The fixture uses the original `run_id`, system, epoch and adversary-weight settings, nonunit-weight audit flag and metrics file digest. The fixture is synthetic and contributes no observations to the four-dataset estimates.

## Why the G file is separate

The G audit and the later campaign share 732 run IDs and all corresponding statuses. Of these, 26 metrics files have different hashes, including 22 COMPAS and four Adult stages involving random forests or their CEO outputs. The exported scores differ for 24 stage pairs. Accuracy, balanced accuracy and F1 match throughout.

| Ranking metric | Maximum absolute validation difference | Maximum absolute test difference |
| --- | ---: | ---: |
| AUROC | 0.00000097003 | 0.00000872783 |
| Average precision | 0.00000622928 | 0.00003352105 |

The public verifier computes these differences before rounding. A separate internal check compared both saved prediction sets for the 26 affected stage pairs. All 52 validation and test partitions had identical sample order, true labels and predicted labels. The largest absolute score difference was 3.33 × 10⁻¹⁶. The 32 partitions with changed ranking or ties were exactly those where a released ranking metric changed. Recalculating AUROC and average precision on these partitions matched the saved values within 10⁻¹³. The cause of the tiny score differences has not been established.

## Privacy and provenance

The [exporter](../../scripts/run_export.py) accepts only the five named numeric measures for whole partitions of at least 100 observations. Other output fields are public configuration values, fixed status codes, stage identifiers or file digests. It omits sample IDs, outcomes, prediction arrays, group counts and metrics, arbitrary diagnostic text and logs. These summaries cannot reproduce every subgroup statistic or paired bootstrap. The original per-person stores remain private as described in [the raw rebuild guide](../../docs/REPRODUCE.md#7-rebuild-every-table-from-raw-results).

To verify a projection against the original stores internally, set `$artifacts` to the private artifact root containing `campaign`, `phase2-eg-contract`, `track-l-v1`, `track-l-recovery-v1` and `full-recipes-eg-contract`. Use the reference interpreter.

```powershell
& $python -B -m scripts.run_export $artifacts
```

The exporter checks the source records against the saved receipts, regenerates the compressed bytes in memory and compares them with the reviewed SHA-256 digests. It reads no prediction arrays. To write identical files, append `--output` and a new directory outside the private stores. The exporter refuses to write a changed or incomplete package.

### Optional internal G ranking check

For an independent calculation of the G differences, run the [ranking diagnostic](../../scripts/run_export_diagnostics.py) on the same private stores. This separate command reads the checksummed prediction arrays for the 26 affected pairs locally. It compares sample order, outcomes and predicted labels and recalculates both ranking measures for validation and test. Its output consists of counts and a maximum absolute score difference. It writes no files.

```powershell
& $python -B -m scripts.run_export_diagnostics $artifacts
```

Expect 52 matching partitions by order and labels, 32 with altered ranks or ties and changed ranking metrics, and a maximum absolute score difference of about 3.33 × 10⁻¹⁶.
