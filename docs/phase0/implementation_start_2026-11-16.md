# Implementation started: 16 November 2026

Adeel confirmed that all supervisor recommendations D8–D19 were approved. This
record is based on that confirmation in the project chat; no separate supervisor
message was inspected. Phase 1 implementation may proceed. Protocol freezing,
pilot measurements and the full campaign remain later gates.

## Historical preservation

The local archive is `D:/FairLearn-archives/fairlens-pre-research-2026-11-16.zip`.
It contains 65 verified entries, including the four cached results, working
notebook, thesis DOCX/PDF, four raw CSVs, historical code and plans, and an archive
of tag `v1.0-fyp`. Every entry was read back and checked against its SHA-256.

- ZIP size: 13,518,076 bytes.
- ZIP SHA-256: `9e50ffc5674db7b8a3a891026e80fb72f089809fa51a8e5e6e1ea36e568a6b72`.
- Sidecar inventory: `D:/FairLearn-archives/fairlens-pre-research-2026-11-16.manifest.json`.
- Repeatable utility: `scripts/archive_legacy.py --output <new-path-outside-repo.zip>`.

This is a local preservation copy containing original datasets and documents,
not a public release. Its environment inventory describes the present environment,
not the unknown historical training environment. The pre-existing notebook edits
were preserved without modification.

## First implementation increment

The separate `research/` package establishes explicit outcome/group semantics,
versioned dataset specifications, joint-stratified split manifests, training-only
preprocessing and full-precision metrics. The historical dashboard backend stays
available for the later legacy reconstruction.

Validation results and remaining correctness gates are recorded in
[`research/README.md`](../../research/README.md). Dataset reconciliation evidence
is recorded in [`dataset_verification.md`](dataset_verification.md).

Neither supervisor approval nor this increment certifies the full experimental
pipeline. Model adapters, parent/child lineage checks, independent RNG streams,
the raw-result registry, statistical analysis and a complete environment lock
still require implementation and verification. No campaign outcomes have been
generated. No email, publication, git commit or push was performed by this work.
