# Reproducing the study

**For a first review, run steps 1 and 2.** They require no dataset or individual predictions. The [results index](../paper/README.md) links to the evidence. The commands embedded in generated table pages are examples from the original analysis environment. Many of them read private campaign receipts and write to `paper/tables/`. Use the aggregate command in step 2 to check those pages from the public release.

Start in a short, writable path on Windows. Keep the same PowerShell session for the public checks. If a command fails, resolve it before continuing.

```powershell
git clone --branch main --depth 1 https://github.com/Adeel-Haider-03/fairlens-reproducibility.git
if ($LASTEXITCODE -ne 0) { throw 'Could not clone the research repository' }
Set-Location -LiteralPath fairlens-reproducibility
git rev-parse HEAD
```

Record the printed commit for your run. If you already have this checkout, start at its root. The [19 December verification report](VERIFICATION.md) identifies the exact analysis revision and explains the differences between the public and restricted checks.

| Goal | Steps | Inputs |
| --- | --- | --- |
| Check claims, tables, figures and supplementary tables | [1](#1-environment)–[2](#2-verify-the-released-results) | Release and pinned Python packages |
| Reconstruct datasets, splits and T1 | [3](#3-data)–[4](#4-splits) | Step 1 and the public source files |
| Run the test suite | [5](#5-tests) | Steps 1, 3 and 4 |
| Exercise model implementations on synthetic data | [6](#6-method-fixture) | Step 1 |
| Rebuild from saved predictions | [7](#7-rebuild-every-table-from-raw-results) | Steps 1, 3 and 4 plus restricted evidence |
| Train the controlled campaign again | [8](#8-retrain-the-controlled-campaign) | Original Laptop A runtime, internal snapshot and a separate checkout with public data and splits |

**Steps 1–6 use public materials. Step 7 needs saved predictions. Step 8 covers original training.** A [coauthor](../CITATION.cff) who [declared independence from creating the mappings](phase2/independent_data_review_protocol-v1.json) reviewed the four dataset definitions. The [15 December change record](phase2/change_control_2026-12-15_independent_reproduction.md) withdrew the second-student reproduction requirement. Independent retraining remains unverified.

## 1. Environment

Use **CPython 3.11.0 on Windows AMD64**. The Python launcher may select a later patch release. If it does, replace both occurrences of `py -3.11` below with the PowerShell call operator `&` followed by the quoted, absolute path to Python 3.11.0. Start in a new virtual environment.

```powershell
py -3.11 -c "import sys; sys.exit(sys.version_info[:3] != (3, 11, 0))"
if ($LASTEXITCODE -ne 0) { throw 'CPython 3.11.0 required' }
if (Test-Path .venvs/fairlens-reference) { throw 'Use a clean checkout or select a fresh environment path' }
py -3.11 -m venv .venvs/fairlens-reference
if ($LASTEXITCODE -ne 0) { throw 'Environment creation failed' }
$python = (Resolve-Path .venvs/fairlens-reference/Scripts/python.exe).Path
& $python -m pip install --only-binary=:all: --require-hashes -r research/environments/windows-cp311.lock.txt
if ($LASTEXITCODE -ne 0) { throw 'Installation failed' }
$validation = Join-Path 'environment' ([guid]::NewGuid().ToString())
& $python -B scripts/validate_reference_environment.py --output $validation
if ($LASTEXITCODE -ne 0) { throw 'Environment validation failed' }
$reports = @(Get-ChildItem -LiteralPath $validation -File -Filter 'environment-*.json')
if ($reports.Count -ne 1) { throw 'Expected one new environment report' }
$report = $reports[0].FullName
(Get-Content -LiteralPath $report -Raw | ConvertFrom-Json).status
```

Expect `passed`. The [lock](../research/environments/README.md) pins 74 packages and their wheel hashes. For a local wheel cache add `--no-index --find-links <wheel-folder>` to the installation command. Validation checks versions, import locations, installed files and dependencies. The report filename hashes the whole report, including local paths. Keep your own `$report` for step 6. The [original report](phase1/environment-e73d630ffcd54022.json) describes the study installation.

## 2. Verify the released results

**One command after setup** checks the public protocol, configurations and run files, repeats [selected calculations](RUN_CHECKS.md), and renders the tables, figures and supplements. It fails on a mismatch. Choose an unused folder. Omit `--keep rebuilt/public` for a temporary verification run.

```powershell
& $python -B -m scripts.reproduce_paper --aggregate --keep rebuilt/public
if ($LASTEXITCODE -ne 0) { throw 'Public reproduction failed' }
```

The output folders are `tables/`, `figures/` and `supplement/`. The reference copies in `paper/` remain unchanged. To inspect the individual checks and the separate claim audit, use the following commands.

```powershell
& $python -B -m scripts.verify_public_snapshot
if ($LASTEXITCODE -ne 0) { throw 'Public snapshot verification failed' }
& $python -B -m scripts.experiment_configs --check
if ($LASTEXITCODE -ne 0) { throw 'Configuration check failed' }
& $python -B -m scripts.run_results
if ($LASTEXITCODE -ne 0) { throw 'Run inventory failed' }
& $python -B -m scripts.run_checks
if ($LASTEXITCODE -ne 0) { throw 'Per-run calculation check failed' }
& $python -B -m scripts.claim_evidence
if ($LASTEXITCODE -ne 0) { throw 'Evidence check failed' }
```

See the [eight experiment configurations](../configs/README.md) for seed grids, model settings, dependencies and a one-cell example. The [per-run results guide](../paper/runs/README.md) explains the whole-partition measurements, recovery records, unavailable scores and separate repeatability records.

- Expect `verification_scope` of `public-redacted` and `files_verified` of `10`. Ten files match the original registered digests. The public [study plan](../PLAN.md) and [v1.1 snapshot](phase2/analysis-snapshot-v1.1-public.zip) omit correspondence. The verifier checks the public plan separately. See the [publication note](PUBLICATION.md) and [original freeze ledger](phase2/campaign-gates-protocol-v1.json). The internal freeze record is dated 4 December. The public Git history starts with the redacted release on 18 December.
- The [claim register](../paper/claim_evidence.csv) has 61 rows. Expect `60/60 evidence checks passed. 1 open item skipped.` The checks cover 33 excerpts, seven JSON lookups, seven inventory checks and 13 calculations. Ten claims are classified as derived. OUT-13 checks the published verification record. The checks cannot validate the interpretation of a claim. Supervisor review remains open.
- Aggregate replay checks **219 current JSON reports and five T2 TSVs** as inputs, regenerates **238 Markdown pages and 37 TSVs**, and redraws **27 figures**. All 499 current table files, including those 224 inputs, and all 27 figures must match byte for byte. One superseded German Credit JSON is excluded. Add `--keep rebuilt/public` to the aggregate command to retain the replay in a new directory.
- Aggregate replay also regenerates and compares the five [supplementary TSVs](../paper/supplement.md) byte for byte. Run `& $python -B -m scripts.supplement` to repeat that check alone. For a separate calculation of 77,808 historical summaries from individual index values, run `& $python -B docs/reviews/2026-12-17/check_historical.py` without Python optimization flags.

These commands leave `paper/` unchanged. The aggregate replay uses the released estimates. Fitting models and calculating estimates from individual predictions require separate procedures.

## 3. Data

```powershell
& $python -B -m research.prepare_data --download --reconstruct
if ($LASTEXITCODE -ne 0) { throw 'Data preparation failed' }
& $python -B -m research.prepare_data --verify-only
```

The first command downloads the files listed in the [dataset specifications](../research/configs/datasets) to `data/sources/`, checks their hashes and reconstructs the [four historical CSVs](../data/raw/SHA256SUMS.txt) in `data/raw/`. A different existing source or CSV fails verification. For offline use, place each pinned source file under its specified name in `data/sources/` and omit `--download`.

Expect `PASS` and exact source reconstruction for Adult (48,842 rows), COMPAS (7,214), German Credit (1,000) and Taiwan (30,000). See the [mapping review](phase0/dataset_verification.md) for the outcome and group definitions.

## 4. Splits

```powershell
& $python -B -m research.smoke --all-splits
if ($LASTEXITCODE -ne 0) { throw 'Split or preprocessing check failed' }
& $python -B -m scripts.reproduce_paper --prepare-t1
```

The first command generates or validates ten 60/20/20 splits per dataset (seeds 2000–2009) under `data/prepared/foundation-smoke/splits/`. It checks eight preprocessing conditions on each dataset's first split.

The second command compares the 40 locally generated split manifests against the registered campaign. The public [T1 split table](../paper/tables/experiment-t1-splits.tsv) gives counts and hashes for these splits.

The `--prepare-t1` command reconstructs `data-audit.json` and `split-audit.json` under `artifacts/manual-checks/data-review-20261128-184144/`, using the original audit timestamp and serialization for the digest comparison. It requires both digests in the signed review record to match before writing missing files and preserves existing originals. This creates no new review or signature. Expect `T1 from public data and splits: 4 files match byte for byte.`

## 5. Tests

```powershell
& $python -B -m scripts.verify_public_snapshot --tests
if ($LASTEXITCODE -ne 0) { throw 'Public test suite failed' }
```

Use this entry point so the suite checks the published plan and archive with the [public verifier](../scripts/verify_public_snapshot.py). Expect `OK` with conditional skips. Record the counts and reasons from this run. A checkout lacking the private sibling archive, historical pilots and registered fixture skips more tests than the original working tree. Some tests require a writable temporary directory on a filesystem that permits hard links. Treat failures and import errors as unresolved even if other tests pass.

## 6. Method fixture

This optional step runs 25 upstream fits and 12 postprocessors on synthetic data, with 1,024 training rows and 128 rows each for validation and testing. It checks weighting, parent reuse and prediction replay across 30 seeds. The 37 stages exclude the guard and adaptive policy. Step 5 covers both through the [policy tests](../tests/test_policies.py). Use the environment report from step 1 and a new store.

```powershell
$store = Join-Path 'artifacts' ('full-recipes-check-' + [guid]::NewGuid().ToString())
$log = & $python -B scripts/validate_full_recipes.py --environment-report $report --store $store
if ($LASTEXITCODE -ne 0) { throw 'Synthetic fixture failed' }
$fixture = Get-Content -LiteralPath $log[-1] -Raw | ConvertFrom-Json
$fixture.status
$fixture.runs.Count
$fixture.unexpected_failures.Count
$fixture.retained_numerical_failures.Count
```

Expect `passed`, `37`, `0` and `0` for an outcome like the [registered fixture](phase1/full-recipes-61453c34ec464939.json). The last three values are array lengths. A retained numerical failure of calibrated equalized odds can occur even when the overall status is `passed`. Check the last count. The final line of `$log` names a new local report under `docs/phase1/`. Keep this local file out of commits. It cannot replace the original T3 evidence.

## 7. Rebuild every table from raw results

### Portable analysis of saved predictions

The [19 December verification](VERIFICATION.md) completed all 21 analyses in a separate installation on the original computer. Three analyses resumed after interruption. The published record preserves their individual jobs. The following procedure starts a new analysis in an empty destination.

Start from **this public release**, complete steps 1, 3 and 4, and arrange [access to the restricted inputs](REPRODUCIBILITY.md#access-to-saved-predictions). The directory named `artifacts` must contain `campaign`, `track-l-v1`, `track-l-recovery-v1` and `full-recipes-eg-contract`. Keep its contents read-only. Point the two variables below to the original stores and preservation archive. No private plan or reviewer correspondence is needed.

```powershell
$stores = 'D:\evidence\artifacts'
$archive = 'D:\evidence\fairlens-pre-research-2026-11-16.zip'
& $python -B -m scripts.portable_rebuild --artifacts $stores --archive $archive --output rebuilt/uncached
if ($LASTEXITCODE -ne 0) { throw 'Saved-prediction analysis failed' }
```

Use `--preflight` in place of `--output rebuilt/uncached` for a prerequisite check alone. Preflight verifies the lock, installed versions, public snapshot, source and split bindings, campaign coverage and historical records. The analysis reads and verifies the prediction payloads as needed. [Historical verification](HISTORICAL_REPLAY.md) checks the original training identity separately from the installation reading the results. This route cannot admit a training run.

The [driver](../scripts/portable_rebuild.py) uses an empty destination and requests recalculation on all stages that can reuse estimates. It launches 21 analysis steps, including seven A contrast families. It never loads published estimates to seed a cache. Some analyses reuse identical calculations within the same invocation. All comparisons start from saved fits. Allow many hours. The default runs one stage at a time. Some stages use worker processes. On a machine with available memory, `--jobs 2` permits two independent stages at once.

Each step writes a local log. A successful run leaves `verified.json` plus `tables/`, `figures/` and `supplement/`. Check that the counts cover 499 table files, 27 figures and five supplements. Table comparisons allow changes in analysis code fingerprints and dependent names and checksums. Supplement comparisons allow the corresponding filenames. All other content must agree. Every figure must match byte for byte. On failure, inspect the step log and use a new destination after resolving the problem. Logs can contain local paths. Do not publish them without review.

### Original machine-bound procedure

The following is retained for the original investigators. Reviewers using the portable procedure can stop here.

The [cross-machine comparison](phase2/cross_machine_2026-12-04.json) found differences in six of 37 synthetic stages. Under [decision D20](../PLAN.md), the controlled launcher and original historical T2 admission require the original Laptop A runtime and code identity. A fresh installation does not confer that identity.

**Internal procedure.** Use the original registered interpreter and internal checkout on Laptop A with the original plan and unredacted v1.1 archive. The original verifier checks all 11 registered files against their original digests. It will reject a public checkout by design. Keep internal files separate from any public release. The release includes the [manifest](../data/prepared/campaign/manifest-0b2a403dd197c243.json). The raw stores and preservation ZIP remain private because some records contain linkable row identifiers, groups, outcomes and predictions.

| Required material | Location relative to the checkout |
| --- | --- |
| Registered plan and archive | Original `PLAN.md` and `docs/phase2/analysis-snapshot-v1.1-2026-12-04.zip` |
| Public sources, reconstructed CSVs, 40 split manifests and both T1 audits | Steps 3 and 4 |
| Controlled stage directories and batch summaries | `artifacts/campaign/` |
| Original and recovered Track L outputs | `artifacts/track-l-v1/` and `artifacts/track-l-recovery-v1/` |
| Preserved project archive used by T2 | `../FairLearn-archives/fairlens-pre-research-2026-11-16.zip` |
| Original registered 37-stage T3 fixture | `artifacts/full-recipes-eg-contract/` |

```powershell
# Set $python to the original registered interpreter on Laptop A.
& $python -B -m scripts.verify_analysis_snapshot --require-frozen
if ($LASTEXITCODE -ne 0) { throw 'Original registered files required' }
& $python -B -m scripts.reproduce_paper --preflight
if ($LASTEXITCODE -ne 0) { throw 'Missing or changed raw rebuild inputs' }
& $python -B -m scripts.reproduce_paper --recompute --keep rebuilt/uncached
```

Expect `files_verified` of `11` and `freeze` of `frozen` in the internal check. Preflight then checks prerequisites and coverage. The analysis drivers check prediction payloads during the rebuild. `--from-results` selects only the controlled store. `--keep` requires a new folder outside `paper/` and retains the log. Neither raw mode retrains models.

Use `--recompute` to recalculate bootstrap estimates from saved predictions. Omitting it permits reuse of estimates after validation of input accounting and code hashes. The [15 December default run](phase2/change_control_2026-12-14_reproduce_entry_point.md#result-15-december-2026) took 491.6 minutes and allowed cache reuse. That run could not establish which intervals were recalculated. The [19 December run](VERIFICATION.md) used the portable procedure with recalculation enabled and checked the current figures.

## 8. Retrain the controlled campaign

**Separate internal procedure.** Use a fresh internal checkout on Laptop A with the original plan, unredacted archive and registered interpreter from step 7. Run steps 3 and 4 there. This route does not require the archived result stores. The batch launcher always uses `artifacts/campaign/` and reuses matching attempts. Keep the original evidence intact and start with that path absent in the new checkout.

```powershell
if (Test-Path -LiteralPath 'artifacts/campaign') { throw 'Use a fresh checkout for retraining' }
& $python -B -m scripts.verify_analysis_snapshot --require-frozen
if ($LASTEXITCODE -ne 0) { throw 'Original registered files required' }
& $python -B -m scripts.run_controlled_batch --dataset german --split s0
if ($LASTEXITCODE -ne 0) { throw 'Campaign preview blocked' }
```

The preview covers all **3,311 stages** for German Credit on split s0. It trains nothing. The following block starts a full campaign. It runs the previewed batch first, then the other 39 dataset–split batches serially.

```powershell
foreach ($dataset in 'german','compas','taiwan','adult') {
    foreach ($index in 0..9) {
        & $python -B -m scripts.run_controlled_batch --dataset $dataset --split "s$index" --execute --check-outcome
        if ($LASTEXITCODE -ne 0) { throw "Inspect $dataset s$index before continuing" }
    }
}
& $python -B -m scripts.check_campaign_progress
```

The `--check-outcome` flag checks each selected batch. To recheck the first batch alone, run `& $python -B -m scripts.check_campaign_progress --dataset german --split s0`. Reserve the unfiltered progress command for the end. Keep the new summaries, attempts and failure records. After an interruption, investigate the affected batch before resuming. A matching completed attempt may be reused on resume. Numerical failures and affected descendants remain in the accounting. Only an explicit reviewed infrastructure retry creates a new attempt.

Compare the new coverage and outcomes with the original 32,468 terminal stages (31,727 successful, 327 numerical failures, 414 blocked). The progress check verifies stage metadata, file inventories and failure evidence. Matching counts alone cannot establish equality of predictions or estimates. This procedure covers the controlled campaign only. The [resource estimate](phase2/campaign_resource_estimate_2026-11-21.json) includes selected bootstrap work and contingency, so it is an approximate planning aid.
