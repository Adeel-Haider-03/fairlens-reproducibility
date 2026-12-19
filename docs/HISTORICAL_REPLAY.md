# Recalculating T2 and verifying the T3 fixture

[Reproduction guide](REPRODUCE.md) · [Historical reconstruction](../paper/tables/experiment-t2.md) · [Weight transmission](../paper/tables/experiment-t3.md)

The [saved-result rebuild](../scripts/portable_rebuild.py) reads the original prediction files on a compatible Windows AMD64 installation. The historical analysis and synthetic fixture use the [read-only adapter](../scripts/historical_replay.py). The adapter keeps the original machine identity attached to each training session. Training admission on Laptop A remains unchanged. Passing this replay establishes agreement with the saved fits. It cannot establish reproducibility of training on another computer.

## Inputs and commands

Use an isolated CPython 3.11.0 environment with the exact [wheel lock](../research/environments/windows-cp311.lock.txt). Follow steps 1–4 of the [guide](REPRODUCE.md) to set `$python`, prepare all four source datasets and generate the 40 splits and T1 audits. Start in the release directory. For public verification without the private stores use `& $python -B -m scripts.reproduce_paper --aggregate`.

For the full saved-result rebuild, the analyst needs authorized access to these files outside the checkout. The examples use a private folder called `E:\evidence`. Replace that prefix with your own path. Preserve the final folder name `artifacts` and the original subdirectory names because the receipts bind those names. Keep these inputs read-only.

| Relative path | Contents |
| --- | --- |
| `artifacts/track-l-v1/` | 600 original historical attempts, including the interruption |
| `artifacts/track-l-recovery-v1/` | One recovery attempt with the original and replacement stage identities |
| `artifacts/full-recipes-eg-contract/` | The registered synthetic fixture with 37 stages |
| `artifacts/campaign/` | The 32,468 controlled stages and their summaries for the other analyses, including the campaign part of T3 |
| `fairlens-pre-research-2026-11-16.zip` | Original preservation archive used to verify historical source files, partitions and cached project values |

The ZIP may be stored separately. Its expected SHA-256 is `9e50ffc5674db7b8a3a891026e80fb72f089809fa51a8e5e6e1ea36e568a6b72`. Do not place any of these inputs in a public release. The project archive and original outputs can contain individual records.

```powershell
$stores = 'E:\evidence\artifacts'
$archive = 'E:\evidence\fairlens-pre-research-2026-11-16.zip'
& $python -B -m scripts.portable_rebuild --artifacts $stores --archive $archive --preflight
if ($LASTEXITCODE -ne 0) { throw 'Saved evidence failed preflight' }
& $python -B -m scripts.portable_rebuild --artifacts $stores --archive $archive --output rebuilt/verification
if ($LASTEXITCODE -ne 0) { throw 'Inspect the stage logs in rebuilt/verification' }
```

Use a new output directory for each attempt. Preflight checks the training session receipt, historical status inventories and the registered fixture. The analysis itself checks the historical payload bytes, recomputes metrics and checks the installed sources used by T3. Keep the stage logs with the result. A preflight success does not establish that the rebuilt tables agree.

## What T2 checks

1. Verify the [completion record](phase2/legacy_completion_2026-12-14.json), its linked attempts, original training machine and runner file digests. The bound machine ID comes from the frozen campaign manifest. The current analysis environment must match the package lock, implementation hashes, platform and registered research code.
2. Check every member of the preservation ZIP against its inventory. Reconstruct the historical partitions, controlled splits used in the ladder, random seed roles and D18 sampling draws. Require an exact match to all [600 historical task bindings](phase2/legacy_bindings_2026-12-13.json).
3. The original [input reader](../scripts/t2_inputs.py) checks payload hashes and reconciles the interrupted Taiwan task with its recovery. The initial record retains 4,075 successes, one failure and four blocked stages. Recovery resolves the five affected stages. The final accounting covers 4,080 stages and 4,500 memberships because some historical stages serve more than one comparison.
4. Recompute the 3,500 non-guard test results from saved labels and scores. Guard decisions reuse the selected stage. Recalculate the five-index summaries, paired changes and D18 comparisons, then regenerate the five tabular exports, JSON evidence and table page. The original [report verifier](../scripts/experiment_t2.py) checks all seven files.

## What T3 checks

The [fixture reader](../scripts/t3_fixture.py) requires the original 37-stage report, validator digests, registered environment, complete stage identities and saved outputs. A freshly trained synthetic fixture cannot replace these inputs.

Installed package `RECORD` files can differ between installations because they include generated files. Within the T3 analysis process only, the adapter runs the [installed-file verification](../research/environment.py) against the current installation. Each of the five selected third-party sources must agree with both its local `RECORD` entry and the SHA-256 recorded in all four released T3 reports. The independent implementation hashes in the original fixture remain in force. A changed source still fails even when its local package metadata matches it.

The adapter restores the reader paths and source checker on exit. It never calls the training launcher or edits the original approval, machine identity or package lock. The [focused tests](../tests/test_historical_replay.py) cover altered records, invalid paths, source changes and restoration after errors.
