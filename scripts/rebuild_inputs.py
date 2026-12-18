"""Regenerate T1's signed aggregate inputs and check prerequisites for raw replay.

Nothing in this module trains a model, changes the frozen ledger or signs a review.
Only prepare_t1 can create files outside its temporary directory.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from research.artifacts import canonical_hash, capture_provenance
from research.data import DATASET_IDS, load_spec, sha256_file
from research.prepare_data import audit_dataset, _write_missing
from research.splits import SPLIT_SEEDS
from scripts import experiment_t1, review_split_inputs, t1_inputs
from scripts.verify_analysis_snapshot import ROOT


# Serialization metadata from the signed data-audit.json. All observations and
# counts come from a new source audit. The original timestamp and Windows line
# endings are necessary to replay the exact bytes covered by the review.
AUDIT_CREATED_UTC = "2026-11-28T13:41:47.821985+00:00"
AUDIT_FOLDER = Path("artifacts/manual-checks/data-review-20261128-184144")


def _windows_json(value):
    text = json.dumps(value, indent=2, allow_nan=False) + "\n"
    return text.replace("\n", "\r\n").encode("utf-8")


def _audit_files(review, root):
    for key in ("data_audit", "split_audit"):
        ref = review[key]
        path = root / AUDIT_FOLDER / (key.replace("_", "-") + ".json")
        if (root / ref["path"] != path or path.resolve() != path
                or ref["sha256"] != review[key + "_sha256"]):
            raise ValueError(f"Unexpected audit location or signed digest for {key}")
        yield key, path, ref["sha256"]


def _restore_audits(review, root):
    """Check both regenerated files and any originals before creating either file."""
    files = list(_audit_files(review, root))
    audits = {
        "data_audit": _windows_json({"schema_version": 1, "created_utc": AUDIT_CREATED_UTC,
                                     "datasets": [audit_dataset(ds, root) for ds in DATASET_IDS],
                                     "failures": []}),
        "split_audit": _windows_json(review_split_inputs.build_report()),
    }
    for key, path, expected in files:
        if sha256(audits[key]).hexdigest() != expected:
            raise ValueError(f"Regenerated {key} differs from its signed SHA-256")
        if path.exists() and sha256_file(path) != expected:
            raise ValueError(f"Refusing to overwrite changed audit: {path}")
    for key, path, expected in files:
        _write_missing(path, audits[key], expected)


def prepare_t1(tables):
    """Use the original T1 code to validate the audits and rebuild in isolation."""
    _, review = t1_inputs.registration()
    _restore_audits(review, ROOT)
    print(f"Both reconstructed audits match their signed hashes in {AUDIT_FOLDER}. Existing files were preserved.",
          flush=True)
    with TemporaryDirectory() as directory:
        out = Path(directory)
        experiment_t1.generate(out)
        actual = {p.name: sha256_file(p) for p in out.iterdir()}
        expected = {p.name: sha256_file(p) for p in tables.glob("experiment-t1*")}
        if len(actual) != 4 or actual != expected:
            raise ValueError("T1 rebuilt from the source data differs from the released files")
    print("T1 from public data and splits: 4 files match byte for byte.")


def _public_inputs(review):
    problems = []
    for dataset in DATASET_IDS:
        spec = load_spec(dataset)
        files = {ROOT / "data/raw" / spec["raw_file"]: spec["raw_sha256"]}
        files.update({ROOT / "data/sources" / entry["file"]: entry["sha256"]
                      for entry in spec["source_files"]})
        for path, expected in files.items():
            if not path.is_file() or sha256_file(path) != expected:
                problems.append(f"Missing or changed source data: {path}")
    splits = {}
    for key, path, expected in _audit_files(review, ROOT):
        if not path.is_file() or sha256_file(path) != expected:
            problems.append(f"Missing or changed T1 audit: {path} (check --prepare-t1)")
        elif key == "split_audit":
            splits = json.loads(path.read_bytes())["datasets"]
    for dataset in DATASET_IDS:
        hashes = {row["split_seed"]: row["split_file_sha256"] for row in splits.get(dataset, [])}
        folder = t1_inputs.SPLITS / dataset
        bad = []
        for seed in SPLIT_SEEDS:
            path = folder / f"s{seed - 2000}.json"
            if not path.is_file() or (hashes and sha256_file(path) != hashes[seed]):
                bad.append(path.name)
        if bad:
            problems.append(f"Missing or changed splits in {folder}: {', '.join(bad)}")
    return problems


def _campaign(store, manifest_id, expected):
    """Lightweight coverage check. The analysis drivers authenticate the payloads."""
    if not store.is_dir() or (store / ".executor-lease").exists():
        raise ValueError(f"Missing or active controlled campaign store: {store}")
    stages = {}
    for path in store.glob("summary-*.json"):
        report = json.loads(path.read_bytes())
        if (report["manifest_id"] != manifest_id or report["purpose"] != "campaign"
                or path.name != f"summary-{canonical_hash(report)[:16]}.json"):
            raise ValueError(f"Unexpected campaign summary: {path}")
        for row in report["runs"]:
            if stages.setdefault(row["node_id"], row["run_id"]) != row["run_id"]:
                raise ValueError(f"Conflicting run IDs in {path}")
    if len(stages) != expected or len(set(stages.values())) != expected:
        raise ValueError(f"{store}: summary-*.json cover {len(stages)} stages, expected {expected} unique runs")
    with os.scandir(store) as entries:
        missing = set(stages.values()) - {p.name for p in entries if p.is_dir()}
    if missing:
        raise ValueError(f"{store}: {len(missing)} missing run directories, first {min(missing)}")


def preflight(store):
    """List missing prerequisites together, without launching a raw analysis."""
    from scripts import legacy_bind, legacy_accounting, t2_inputs, t3_fixture

    registration, review = t1_inputs.registration()
    problems = _public_inputs(review)
    from scripts.verify_public_snapshot import ORIGINAL_PATH
    if not (ROOT / ORIGINAL_PATH).is_file():
        problems.append("Full analysis requires the original registered PLAN.md and original v1.1 archive.")
    manifest = review_split_inputs.CAMPAIGN
    if not manifest.is_file() or sha256_file(manifest) != registration["manifest_sha256"]:
        problems.append(f"Missing or changed campaign manifest: {manifest}")
    receipt = t2_inputs._document({"path": t2_inputs.COMPLETION, "sha256": t2_inputs.COMPLETION_SHA256})
    context = t2_inputs._document(receipt["bindings"])["context"]
    current = capture_provenance()
    if current["environment"]["machine_id"] != context["machine_id"]:
        problems.append("T2 requires the original laptop A under decision D20")
    elif canonical_hash(current) != context["provenance_id"]:
        problems.append("T2 requires the original laptop A runtime and code identity")
    archive = legacy_bind.ARCHIVE
    if not archive.is_file() or sha256_file(archive) != legacy_accounting.ARCHIVE_HASH:
        problems.append(f"Missing or changed private T2 preservation archive: {archive}")
    for key in ("initial_execution", "recovery"):
        item = receipt[key]
        path = ROOT / item["attempt_directory"]
        try:
            inventory = t2_inputs._inventory(path)
            if key == "initial_execution":
                ok = canonical_hash(inventory) == item["status_inventory_sha256"]
            else:
                ok = inventory == {item["recovery_attempt_id"]: item["status_sha256"]}
            if not ok:
                problems.append(f"T2 status inventory differs at {path}")
        except (OSError, ValueError, RuntimeError) as exc:
            problems.append(f"T2 {key}: {exc}")
    try:
        _campaign(store, registration["manifest_id"], 32468)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        problems.append(f"Controlled campaign: {exc}")
    try:
        t3_fixture._registered()
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        problems.append(f"T3 requires the original 37-stage fixture at {t3_fixture.portable.REFERENCE_STORE}: {exc}")
    return problems
