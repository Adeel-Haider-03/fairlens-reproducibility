# Verification from saved predictions, 19 December 2026

[Repository overview](../README.md) · [Reproduction guide](REPRODUCE.md) · [Reproducibility checklist](REPRODUCIBILITY.md) · [Machine-readable record](phase2/saved-prediction-verification-2026-12-19.json)

## Result

We recalculated every published estimate and bootstrap interval from the saved predictions of the controlled and historical runs. The analysis loaded no previously published estimates and trained no models. **All 21 analysis steps completed, and no numerical result changed.**

| Output | Compared | Byte for byte | Differed only in code fingerprints or links |
| --- | ---: | ---: | ---: |
| Table files (Markdown, JSON and TSV) | 499 | 216 | 283 |
| Figures | 27 | 27 | 0 |
| Supplementary exports | 5 | 2 | 3 |

The 283 table files that differ record the SHA-256 hashes of the analysis code that produced them. The study added portable analysis drivers after the original reports were written, so those hashes changed. File names that include a report digest, and links to those files, changed with them. Every estimate, interval, count and label is otherwise identical. The three supplementary exports differ only in links to the renamed reports.

## Scope

- **Inputs.** The original read-only stores of the controlled campaign, the historical Track L attempts and recovery, the 37-stage T3 fixture and the preserved historical archive. These contain individual predictions and remain restricted. See [access to saved predictions](REPRODUCIBILITY.md#access-to-saved-predictions).
- **Environment.** A separate installation from the [hash-locked environment](../research/environments/windows-cp311.lock.txt) (lock SHA-256 `7ae69575…606d403d`) on the reference laptop that ran the campaign.
- **Procedure.** The [portable analysis of saved predictions](REPRODUCE.md#portable-analysis-of-saved-predictions), with bootstrap recalculation enabled and a new output directory.
- **Not covered.** This check does not retrain any model and does not run on a second computer. Independent retraining remains unverified. See [limits on claims](REPRODUCIBILITY.md#limits-on-claims).

## Timeline and interruptions

The first analysis step started at 14:20 UTC on 18 December. The last finished at 09:57 UTC on 19 December. Three steps were interrupted before completion: C2, C3 and C5. Reports already written by those steps were kept. The missing comparisons were then run as separate jobs from the same saved predictions, each with its own log.

| Step | Reports kept from the interrupted run | Resumed jobs | Reports in total |
| --- | ---: | --- | ---: |
| C2 | 3 (COMPAS, German Credit, Taiwan Credit) | Adult | 4 |
| C3 | 3 (German Credit) | Adult, COMPAS, Taiwan Credit | 12 |
| C5 | 38 | 10 Adult comparisons | 48 |

The completion check required each of these steps to account for every expected report exactly once, with no report produced twice. It also regenerated each step's overview page. All other 18 steps ran without interruption and exited with code 0.

## What the record contains

The [machine-readable record](phase2/saved-prediction-verification-2026-12-19.json) gives, for each of the 21 steps, its start and end times, exit code and the SHA-256 hash of its log. For the three interrupted steps it lists the kept reports and each resumed job. It also records the hashes of the analysis drivers and of the reference and rebuilt inventories. The rebuilt figure inventory hash equals the published one.

Claim [OUT-13](../paper/claim_evidence.csv) checks this record automatically as part of the [evidence checks](REPRODUCE.md#2-verify-the-released-results).

## Relation to the earlier rebuild

The [15 December rebuild](phase2/change_control_2026-12-14_reproduce_entry_point.md) produced the same split of 216 byte-identical and 283 fingerprint-only table files. That run allowed cached estimates to be reused after validation, so it could not show which intervals had been recalculated. The 19 December run removes that uncertainty: no cached estimate was loaded.
