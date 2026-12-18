# Change control · release entry point renamed

**14 December 2026 · Laptop A · Approved by Adeel Haider in chat on 14 December 2026**

## Change

[PLAN.md §10](../../PLAN.md#10-artifacts-environment-and-compute) lists `python -m research.reproduce --from-results artifacts/release` as the reviewer command that regenerates the paper tables and figures. For public verification, use [aggregate replay](../REPRODUCE.md#2-verify-the-released-results). The following command requires the original registered plan, archive and private results on the provisioned reference machine.

```powershell
& $python -B -m scripts.reproduce_paper --from-results artifacts/campaign
```

The new module serves the same purpose. The example points to the controlled store on Laptop A. The other raw inputs have separate locations.

## Reason

[`research/artifacts.py`](../../research/artifacts.py) adds every `.py` file under `research/` to the code identity recorded with each fitted stage. A new `research/reproduce.py` would change that identity for all 32,468 controlled stages and could make `--resume` train them again. A module under `scripts/` is outside the identity, like the other analysis drivers.

## Scope and affected cells

- **Affected cells: none.** No statistical procedure, threshold, dataset, seed, model or comparison changes. No stage was trained or rerun.
- The entry point rename left all 11 registered files unchanged. The later [public edition](../PUBLICATION.md) removes correspondence from `PLAN.md` and the v1.1 archive. Its public verifier checks ten files against the original inventory and the edited plan separately.
- `--from-results` defaults to `artifacts/campaign` and selects only the controlled campaign store.
- The earlier aggregate-only replay, `scripts/replay_review.py`, is now the `--aggregate` level of the same command.

## Levels as clarified on 18 December 2026

| Level | Needs | Action |
| --- | --- | --- |
| `--aggregate` | 219 current JSON reports and five T2 exports, plus released files for comparison | Verify the aggregate inputs, render 238 Markdown pages and 37 TSVs, check five additional [supplementary exports](../../paper/supplement.md) and redraw 27 figures. No fits or bootstraps run. |
| `--prepare-t1` | Pinned source files, reconstructed data and 40 split manifests | Reconstruct missing audit files only after matching the signed hashes, preserve existing files and check all four T1 files. This creates no new review or signature. |
| `--preflight` | Same inputs as the default | Identify missing or mismatched prerequisites before a raw rebuild. Analysis drivers still have to validate the predictions. |
| default | Full original inputs on Laptop A, listed below | Reuse is permitted when the saved estimate's input accounting and code hashes match. |
| `--recompute` | Same inputs as the default | Recalculate bootstrap estimates from saved predictions without seeding the cache. |

The [raw rebuild](../REPRODUCE.md#7-rebuild-every-table-from-raw-results) requires the original plan and archive plus the registered Laptop A runtime and code identity under D20. It also needs the T1 source data, splits and both audit files matched to the signed review digests, the controlled campaign store, both historical stores (`artifacts/track-l-v1` and `artifacts/track-l-recovery-v1`), the private sibling preservation ZIP and the original 37-stage fixture at `artifacts/full-recipes-eg-contract`. A fresh fixture in another folder does not supply the registered evidence. See the [prerequisite checks](../../scripts/rebuild_inputs.py).

The three rebuild modes use a temporary folder and can retain results with `--keep` in a new folder outside `paper/`. They check for changes to `paper/tables` and `paper/figures`. The aggregate replay compares all 499 current table files and 27 figures byte for byte. Of those table files, 224 are inputs to the replay. The remaining 275 are regenerated. A superseded report, `german-a-c1-rf-7013b505abb86eaa.json`, has no current table link and may be absent.

For the two raw modes the comparison rule changed on 15 December after `scripts/campaign_predictions.py` and `scripts/reproduce.py` changed. The checker permits a different script fingerprint (`report_code_sha256`) and the resulting names, references and digests. Other JSON values must agree, and figures must match byte for byte.

## Result, 15 December 2026

The first default run, on 14–15 December, stopped after 8.3 hours at the calibration step. The step order ran calibration before Experiments B and P, whose outputs it reads, so it correctly refused the stale cached copies. The order now follows the inputs each module reads (`DEPENDS` in the script, enforced by a test). The temporary folder, and with it that partial run, was deleted, so a failed step now prints its log tail and keeps the partial rebuild under `--keep`.

Later on 15 December, the [formatting update](../results-review-2026-12-15.md#issues-found) removed scientific notation and signed zeros from 14 figures. The figure comparison below refers to the figures before that change. `--aggregate` re-rendered all 27 corrected figures byte for byte.

The second default run took 491.6 minutes. Its recorded output was `every table: 499 files match (216 byte for byte, 283 identical apart from the recorded code fingerprint and the file names it changes); figures: 27 match byte for byte`. Nothing was trained, and `paper/` was not written.

## Correction and supersession · 18 December 2026

The earlier assertion that every bootstrap was recomputed is withdrawn. The default run allowed verified cache reuse. The 17 December review found that only 124 of 219 current report fingerprints differed from the current code and that the [German S2 report](../../paper/tables/german-a-s2-adaptive-ceo-09eabbad0fdecc4b.json) could be reused for both views. No retained log establishes the cache decisions on 15 December. To document an uncached rebuild, run `python -B -m scripts.reproduce_paper --recompute --keep <new-folder>` on the original setup and retain the log. This still uses saved fits.

The [15 December change record](change_control_2026-12-15_independent_reproduction.md) withdrew the second-student requirement from PLAN §13. This supersedes the earlier open item. No independent retraining and full rebuild is claimed. The earlier record of a single regeneration command applies to a fully provisioned reference machine.
