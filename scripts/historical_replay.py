"""Read-only T2 and T3 replay from an existing evidence store.

Training admission stays in run_legacy.admit. This module never launches the
training runner. It authenticates the training machine and session recorded in
the saved artifacts, and checks the analysis machine independently.
"""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

from research import environment
from research.artifacts import canonical_hash, capture_provenance
from scripts import experiment_t2 as t2
from scripts import legacy_accounting as accounting, legacy_bind as bind
from scripts import run_legacy, t2_inputs, t2_sources, t2_statistics
from scripts.legacy_accounting import require
from scripts.run_measured_pilot import ROOT, read, sha
from scripts.verify_analysis_snapshot import FROZEN, verified_ledger


# Independently pinned source bytes recorded by all four released T3 reports.
# A fresh pip installation can produce different launcher or bytecode entries
# in RECORD, even when the audited implementation files are byte-identical.
FIXTURE_SOURCES = {
    ("aif360", "aif360/algorithms/inprocessing/adversarial_debiasing.py"):
        "6879cf264c655ee8e89b2f12fd3c6e04424a6f6bc6d9437deb0dda1fe83c775d",
    ("pytorch-tabnet", "pytorch_tabnet/utils.py"):
        "5a136bb46344fd654bf0ad6fc60b5615ff115968173226947f358e8051d79ccd",
    ("torch", "torch/utils/data/sampler.py"):
        "cb6379f5d3cf733faa220ac49b9f4d729567ec3c2639a71fd9fd7de92adcd420",
    ("xgboost", "xgboost/sklearn.py"):
        "3a3447c04201b47f7a38c22156085b0a3105621460bc015447c79fc6bccff136",
    ("lightgbm", "lightgbm/sklearn.py"):
        "0d1e4ed615464d26dcfa09549f4081573e6c12431a929e64b8e17684e31c2987",
}


def _fixture_source(installed, integrity, reference, package, relative):
    """Verify the installed RECORD entry and the independent study source pin."""
    # Only the local file lookup gets this host's checked RECORD inventory.
    # Keep the registered environment report and the fixture provenance intact.
    raw = installed({**reference, "installed_file_integrity": integrity}, package, relative)
    require(sha256(raw).hexdigest() == FIXTURE_SOURCES.get((package, relative)),
            f"Unregistered fixture implementation: {package}/{relative}")
    return raw


@contextmanager
def fixture_store(artifact_root):
    """Relocate the original fixture for one single-threaded T3 analysis process."""
    from scripts import t3_fixture

    store = Path(artifact_root).absolute() / "full-recipes-eg-contract"
    require(store.is_dir() and store.resolve() == store, "Missing or redirected registered T3 store")
    require(environment.isolated(), "T3 requires an isolated analysis environment")
    report = t3_fixture.portable.native_report(t3_fixture.portable.REFERENCE_ENV, "environment",
                                              t3_fixture.portable.ENV_SHA)
    require(environment.environment_identity() == report["environment"], "T3 environment differs from reference")
    # Validate all declared package files once when the source reader needs
    # them. A status-only preflight never reads implementation source here.
    integrity = None
    installed = t3_fixture._installed
    previous = t3_fixture.portable.REFERENCE_STORE

    def source(reference, package, relative):
        nonlocal integrity
        require(reference == report, "Expected the registered T3 environment report")
        if integrity is None:
            integrity = environment.verify_record_files()
        return _fixture_source(installed, integrity, reference, package, relative)

    try:
        t3_fixture.portable.REFERENCE_STORE = store
        t3_fixture._installed = source
        yield
    finally:
        t3_fixture._installed = installed
        t3_fixture.portable.REFERENCE_STORE = previous


def _paths(artifact_root, archive):
    root = Path(artifact_root).absolute()
    require(root.name == "artifacts" and root.is_dir() and root.resolve() == root,
            "Point to the original artifacts directory, without symlinks or redirects")
    archive = Path(archive).absolute()
    require(archive.is_file() and sha(archive) == accounting.ARCHIVE_HASH,
            "Missing or changed preservation ZIP")
    return root, archive


def validate_history(artifact_root, archive):
    """Check the status inventory, completion chain and saved training identity.

    Payload, source reconstruction and array checks run in replay_t2.
    """
    root, _ = _paths(artifact_root, archive)
    receipt = t2_inputs._document({"path": t2_inputs.COMPLETION, "sha256": t2_inputs.COMPLETION_SHA256})
    plan = t2_inputs._document(receipt["bindings"])
    initial = t2_inputs._document(receipt["initial_execution"])
    t2_inputs._document(receipt["interruption"])
    require(plan["report_id"] == run_legacy.REPORT_ID == receipt["binding_report_id"]
            == initial["binding_report_id"] == canonical_hash({k: v for k, v in plan.items() if k != "report_id"}),
            "Track L binding identity differs")
    context = plan["context"]
    session = {"schema_version": 1, "purpose": "track_l_d18", "binding_report_id": plan["report_id"],
               "machine_id": context["machine_id"], "provenance_id": context["provenance_id"],
               "runner_sha256": run_legacy._sources()}
    require(canonical_hash(session) == initial["session_sha256"], "Saved session or runner sources differ")
    require(initial["attempt_directory"] == receipt["initial_execution"]["attempt_directory"]
            == "artifacts/track-l-v1" and receipt["recovery"]["attempt_directory"] == "artifacts/track-l-recovery-v1",
            "Unexpected historical store layout")
    inventory = t2_inputs._inventory(root / "track-l-v1")
    recovery = receipt["recovery"]
    require(len(inventory) == len(plan["tasks"]) == 600
            and canonical_hash(inventory) == initial["status_inventory_sha256"]
            == receipt["initial_execution"]["status_inventory_sha256"],
            "Original Track L status inventory changed")
    require(t2_inputs._inventory(root / "track-l-recovery-v1")
            == {recovery["recovery_attempt_id"]: recovery["status_sha256"]}, "Recovery status inventory changed")
    return plan


def _check_bindings(plan, archive):
    """Regenerate requests from the frozen manifest, historical archive and local splits."""
    ledger, registration = verified_ledger(FROZEN, require_frozen=True)
    context = plan["context"]
    ref = ledger["evidence"]["legacy_accounting"]
    path = FROZEN.parent / ref["path"]
    require(sha(FROZEN) == context["freeze_sha256"]
            and sha(path) == ref["sha256"] == context["accounting_sha256"] == bind.ACCOUNTING_SHA256
            and sha(bind.RUNG_PROTOCOL) == context["rung_protocol_sha256"] == bind.RUNG_PROTOCOL_SHA256
            and sha(accounting.MANIFEST) == context["manifest_sha256"] == accounting.MANIFEST_HASH
            and context["archive_sha256"] == accounting.ARCHIVE_HASH,
            "Historical registration or archive binding differs")
    audit, manifest = read(path), read(accounting.MANIFEST)
    original, current = manifest["provenance"], capture_provenance(ROOT)
    require(environment.isolated() and environment.environment_identity() == manifest["environment"]
            and canonical_hash(manifest["environment"]) == context["environment_id"]
            and canonical_hash(original) == context["provenance_id"] == manifest["provenance_id"]
            and original["environment"]["machine_id"] == context["machine_id"]
            and original["code_and_config_sha256"] == current["code_and_config_sha256"]
            == registration["code_and_config_sha256"]
            and all(original["environment"][k] == current["environment"][k] for k in
                    ("python", "implementation", "machine", "system", "packages", "implementation_sha256"))
            and all(audit[k] == registration[k] for k in
                    ("manifest_id", "manifest_sha256", "registry_sha256", "environment_id"))
            and manifest["manifest_id"] == context["manifest_id"] == registration["manifest_id"]
            and context["source_files_sha256"] == {p: sha(ROOT / p) for p in bind.SOURCES},
            "Original provenance, analysis code, package versions or environment differ")
    work = accounting.account_legacy_nodes(manifest["nodes"])
    del manifest
    evidence, partitions = accounting.inspect_archive(archive)
    counts = accounting.attach_branch_counts(work, partitions)
    require(evidence == audit["archive_evidence"] and partitions == audit["historical_partitions"]
            and counts == audit["ceo_accounting"] and work == audit["workload"],
            "Reconstructed historical inventory differs")
    protocol = bind.legacy_rung_protocol.build_report()
    require(protocol == read(bind.RUNG_PROTOCOL), "Historical split or random seed mapping differs")
    bind.verify_d18_draws(partitions["adult"], bind.load_dataset("adult").labels)
    require(canonical_hash(context) == plan["context_id"]
            and bind.bind_tasks(audit, protocol, plan["context_id"]) == plan["tasks"],
            "Historical task assignments differ")


@contextmanager
def _locations(root, archive):
    # These two module-level paths are used only by the historical readers.
    # Scope relocation to a single CLI process. Keep the checked-in docs path
    # and the training runner's store and archive paths unchanged.
    old_root, old_archive = t2_inputs.ROOT, t2_sources.ARCHIVE
    try:
        t2_inputs.ROOT, t2_sources.ARCHIVE = root.parent, archive
        yield
    finally:
        t2_inputs.ROOT, t2_sources.ARCHIVE = old_root, old_archive


def replay_t2(output_dir, artifact_root, archive):
    """Recalculate T2 from signed-off records, without reusing table estimates."""
    root, archive = _paths(artifact_root, archive)
    output_dir = Path(output_dir).resolve()
    require(not output_dir.is_relative_to(root) and not output_dir.is_relative_to(ROOT / "paper"),
            "Use a separate output directory for historical replay")
    reg = t2.registration()
    plan = validate_history(root, archive)
    _check_bindings(plan, archive)
    print("Verified 600 historical task bindings and the saved training identity.", flush=True)
    with _locations(root, archive):
        records, inputs = t2_inputs.load_inputs()
        require(inputs["binding_report_id"] == plan["report_id"]
                and inputs["overall"]["tasks"] == len(plan["tasks"]), "Saved historical bindings differ")
        print("Recomputed", inputs["test_metrics_recomputed"], "historical test outputs.", flush=True)
        sources, comparison = t2_sources.compare_sources(records)
    systems, changes, d18 = t2_statistics.analyze(records)
    rows = dict(systems=systems, changes=changes, d18=d18, sources=sources, assignments=t2._assignments(records))
    require({k: len(v) for k, v in rows.items()} == t2.SIZES, "Historical output coverage differs")
    files = {k: t2._tsv(v) for k, v in rows.items()}
    require(t2.registration() == reg, "Historical analysis code changed during replay")
    report = {**reg, "inputs": inputs, "comparison": comparison,
              "files": {k: {"path": t2.FILES[k], "rows": t2.SIZES[k], "sha256": sha256(v).hexdigest()}
                        for k, v in files.items()}}
    t2.publish(report, files, output_dir)
    return t2.verify(output_dir)
