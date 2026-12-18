"""Record a signed independent review and optionally freeze protocol-v1 without training."""
import argparse
import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from research.artifacts import canonical_hash
from research.campaign import gate_blockers, verify_manifest
from research.data import DATASET_IDS
from research.prepare_data import audit_dataset
from scripts.review_split_inputs import build_report as regenerate_split_audit
from scripts.verify_analysis_snapshot import stage_evidence, verify_analysis_snapshot

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = Path("data/prepared/campaign/manifest-0b2a403dd197c243.json")
BASE_LEDGER_PATH = Path("docs/phase2/campaign-gates-after-review-corrections.json")
REVIEW_REPORT = "independent_data_review_protocol-v1.json"
REVIEW_LEDGER = "campaign-gates-after-data-review.json"
FREEZE_LEDGER = "campaign-gates-protocol-v1.json"
FREEZE_BLOCKER = "Protocol freeze is absent or not bound to this manifest and evidence"
DATASET_ROWS = {"Adult": "adult", "COMPAS": "compas", "German Credit": "german", "Taiwan Credit": "taiwan"}


def _digest(content):
    return hashlib.sha256(content).hexdigest()


def _json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def _identity(value):
    return " ".join(value.split()).casefold()


def _entry(rows, label):
    matches = [row[1] for row in rows if len(row) == 2 and row[0] == label]
    if len(matches) != 1:
        raise ValueError(f"Missing or duplicate worksheet field: {label}")
    value = matches[0]
    if (not value or "____" in value or "student to enter" in value.casefold()
            or _identity(value) in {"pending", "tbd", "unsigned"}):
        raise ValueError(f"Complete the worksheet field: {label}")
    return value


def _audit_hash(rows, label):
    value = _entry(rows, label)
    match = re.fullmatch(r"`?([0-9a-fA-F]{64})`?(?:\s+\([^\n]*\))?\.?", value)
    if not match:
        raise ValueError(f"Invalid worksheet digest: {label}")
    return match.group(1).lower()


def signed_review(text, reviewer):
    """Read the named sign-off fields and dataset decisions from either supported worksheet."""
    rows = [line.strip()[1:-1].split("|") for line in text.splitlines()
            if line.strip().startswith("|") and line.strip().endswith("|")]
    rows = [[cell.strip() for cell in row] for row in rows]

    name_and_role = _entry(rows, "Name and role")
    if _identity(name_and_role) != _identity(reviewer):
        raise ValueError("Enter the signed name and role in --reviewer exactly as recorded in the worksheet")
    if _entry(rows, "Independent of the dataset mappings (yes/no)").casefold() != "yes":
        raise ValueError("The reviewer must attest independence from the dataset mappings")
    authorship = _entry(rows, "Which parts of the reviewed work did you author, if any?")
    timestamp = _entry(rows, "Review date and time, including time zone")
    reviewed_at = datetime.fromisoformat(timestamp)
    if reviewed_at.utcoffset() is None:
        raise ValueError("Review timestamp must include a UTC offset")
    signature = _entry(rows, "Reviewer name and date confirming this decision")
    signer, separator, date_text = signature.rpartition(",")
    signed_name = _identity(signer)
    signed_identity = _identity(name_and_role)
    if (not separator or not signed_name or not signed_identity.startswith(signed_name + ",")
            or not signed_identity[len(signed_name) + 1:].strip() or date_text.strip() != reviewed_at.date().isoformat()):
        raise ValueError("Reviewer signature must match the signed name and local review date")
    overall = _entry(rows, "Overall decision (pass / changes required / unable to verify)")
    if overall.casefold() != "pass":
        raise ValueError("The signed overall decision must be pass")
    _entry(rows, "Tests run, observed outcome and any command errors")
    _entry(rows, "Machine label and project location")

    header = ["Dataset", "Source field or passage checked", "Observed counts, mappings and split checks",
              "Decision and discrepancies"]
    if rows.count(header) != 1:
        raise ValueError("Expected one dataset decision table")
    table = rows[rows.index(header) + 2:]
    decisions = {}
    for row in table:
        if len(row) != 4:
            break
        label, source, observations, decision = row
        if label not in DATASET_ROWS or label in decisions or not source or not observations:
            raise ValueError(f"Missing, duplicate or incomplete dataset decision: {label}")
        # The annotated working copy adds a labelled decision after its observations.
        decision = decision.replace("*", "").strip()
        if re.search(r"student decision:", decision, flags=re.I):
            pieces = re.split(r"student decision:", decision, flags=re.I)
            if len(pieces) != 2:
                raise ValueError(f"Duplicate student decision: {label}")
            decision = pieces[1].strip()
        if decision.casefold() != "agree":
            raise ValueError(f"{label}: each signed dataset decision must be agree")
        decisions[label] = "agree"
    if set(decisions) != set(DATASET_ROWS):
        raise ValueError("Expected a separate decision for Adult, COMPAS, German Credit and Taiwan Credit")
    return {"reviewer": name_and_role, "reviewed_at": timestamp, "signature": signature,
            "authorship": authorship, "independent_of_dataset_mappings": True, "dataset_decisions": decisions,
            "overall_decision": "pass", "data_audit_sha256": _audit_hash(rows, "Data audit SHA-256"),
            "split_audit_sha256": _audit_hash(rows, "Split audit SHA-256")}


def validate_audits(signed, data_content, split_content, manifest, manifest_sha, root):
    if _digest(data_content) != signed["data_audit_sha256"] or _digest(split_content) != signed["split_audit_sha256"]:
        raise ValueError("Audit bytes differ from the signed worksheet's SHA-256 values")
    data, split = json.loads(data_content), json.loads(split_content)
    if data.get("schema_version") != 1 or data.get("failures") != []:
        raise ValueError("The data audit must be successful with no failures")
    rows = data["datasets"]
    if len(rows) != len(DATASET_IDS) or {row["dataset_id"] for row in rows} != set(DATASET_IDS):
        raise ValueError("Expected exactly the four reviewed datasets in the data audit")
    for row in rows:
        dataset = row["dataset_id"]
        if row.get("status") != "passed" or row != audit_dataset(dataset, root=root):
            raise ValueError(f"{dataset}: the signed data audit differs from a fresh source audit")
    if (split.get("campaign_manifest_id") != manifest["manifest_id"] or split.get("campaign_file_sha256") != manifest_sha
            or split.get("split_manifests_checked") != 40 or split.get("partitions_checked") != 120
            or split != regenerate_split_audit()):
        raise ValueError("The signed split audit must match all 40 bound manifests and 120 verified partitions")


def _reuse_report(report, path):
    if path.exists():
        existing = json.loads(path.read_bytes())
        original = {key: value for key, value in existing.items() if key not in ("recorded_at", "recorded_by")}
        requested = {key: value for key, value in report.items() if key not in ("recorded_at", "recorded_by")}
        if (original != requested or not existing.get("recorded_at") or not existing.get("recorded_by")):
            raise ValueError(f"A different independent review is already recorded at {path}")
        return existing
    return report


def _publish(source, destination):
    """Publish complete bytes without replacement, accepting an identical concurrent write."""
    try:
        os.link(source, destination)
    except FileExistsError:
        if destination.read_bytes() != source.read_bytes():
            raise ValueError(f"A different immutable record exists at {destination}. Recheck and retry.")


def record_review(*, worksheet, reviewer, decision, recorded_by, freeze=False, dry_run=False,
                  data_audit=None, split_audit=None, root=ROOT):
    if decision != "pass" or not recorded_by.strip():
        raise ValueError("A passing decision and recorder name are required")
    root = Path(root).resolve()
    worksheet = Path(worksheet).resolve()
    data_audit = Path(data_audit or worksheet.with_name("data-audit.json")).resolve()
    split_audit = Path(split_audit or worksheet.with_name("split-audit.json")).resolve()
    manifest_path, baseline = root / MANIFEST_PATH, root / BASE_LEDGER_PATH
    phase = baseline.parent
    worksheet_content = worksheet.read_bytes()
    signed = signed_review(worksheet_content.decode("utf-8-sig"), reviewer)
    inputs = {worksheet: worksheet_content, data_audit: data_audit.read_bytes(), split_audit: split_audit.read_bytes(),
              manifest_path: manifest_path.read_bytes(), baseline: baseline.read_bytes()}
    manifest = json.loads(inputs[manifest_path])
    manifest_sha = _digest(inputs[manifest_path])
    validate_audits(signed, inputs[data_audit], inputs[split_audit], manifest, manifest_sha, root)
    verify_manifest(manifest, root=root)
    previous = json.loads(inputs[baseline])
    if previous.get("schema_version") != 1 or previous["freeze"] != {"status": "not_frozen"}:
        raise ValueError("Expected the unfrozen review-corrections gate list")
    refs = dict(previous["evidence"])
    if "independent_data_review" in refs:
        raise ValueError("Unexpected independent review in the pre-review gate list")

    now = datetime.now(timezone.utc).isoformat()
    report = {"schema_version": 1, "kind": "independent_data_review", "status": "passed", **signed,
              "manifest_id": manifest["manifest_id"], "manifest_sha256": manifest_sha,
              "registry_sha256": manifest["registry_sha256"], "environment_id": manifest["environment_id"],
              "code_and_config_sha256": manifest["provenance"]["code_and_config_sha256"],
              "worksheet": {"path": worksheet.relative_to(root).as_posix(), "sha256": _digest(worksheet_content)},
              "data_audit": {"path": data_audit.relative_to(root).as_posix(), "sha256": signed["data_audit_sha256"]},
              "split_audit": {"path": split_audit.relative_to(root).as_posix(), "sha256": signed["split_audit_sha256"]},
              "split_manifests_checked": 40, "partitions_checked": 120, "recorded_by": recorded_by,
              "recorded_at": now, "fit_calls": 0}
    report_path = phase / REVIEW_REPORT
    report = _reuse_report(report, report_path)
    ledger_path = phase / (FREEZE_LEDGER if freeze else REVIEW_LEDGER)

    # Mirror the evidence paths in staging so the gate checker reads the exact ledger bytes
    # and report digests that will be published. Nothing under the staging tree admits a live run.
    with tempfile.TemporaryDirectory(prefix=".review-stage-", dir=phase) as folder:
        stage_root = Path(folder)
        stage_phase = stage_root / phase.relative_to(root)
        stage_phase.mkdir(parents=True)
        inputs.update(stage_evidence(refs, phase, stage_phase, root))
        approval = json.loads(inputs[(phase / refs["analysis_plan"]["path"]).resolve()])
        if approval.get("manifest_id") != manifest["manifest_id"] or approval.get("manifest_sha256") != manifest_sha:
            raise ValueError("The analysis plan approval belongs to a different bound campaign")
        verify_analysis_snapshot(approval, root=root)
        staged_report = stage_phase / REVIEW_REPORT
        staged_report.write_bytes(_json_bytes(report))
        refs["independent_data_review"] = {"path": REVIEW_REPORT, "sha256": _digest(staged_report.read_bytes())}
        ledger = {"schema_version": 1, "previous_ledger": {"path": baseline.name, "sha256": _digest(inputs[baseline])},
                  "evidence": refs, "freeze": {"status": "not_frozen"}}
        if freeze:
            freeze_record = {"status": "frozen", "protocol_version": "protocol-v1", "manifest_id": manifest["manifest_id"],
                             "recorded_by": recorded_by, "recorded_at": now, "evidence_sha256": canonical_hash(refs),
                             "analysis_plan": refs["analysis_plan"]}
            if ledger_path.exists():
                old = json.loads(ledger_path.read_bytes())["controlled_campaign"]["freeze"]
                if not old.get("recorded_by") or not old.get("recorded_at"):
                    raise ValueError("Invalid existing freeze attribution")
                freeze_record.update(recorded_by=old["recorded_by"], recorded_at=old["recorded_at"])
            ledger["freeze"] = freeze_record
        legacy = stage_phase / "gate-check.json"
        legacy.write_bytes(_json_bytes(ledger))
        blockers = gate_blockers(manifest, legacy, "campaign")
        if blockers != ([] if freeze else [FREEZE_BLOCKER]):
            raise ValueError(f"Staged admission check failed: {blockers}")
        output = {"schema_version": 2, "controlled_campaign": ledger} if freeze else ledger
        staged_ledger = stage_phase / ledger_path.name
        staged_ledger.write_bytes(_json_bytes(output))
        if ledger_path.exists() and ledger_path.read_bytes() != staged_ledger.read_bytes():
            raise ValueError(f"A different immutable ledger exists at {ledger_path}")
        for path, content in inputs.items():
            if _digest(path.read_bytes()) != _digest(content):
                raise ValueError(f"Input changed during recording: {path.name}")
        verify_analysis_snapshot(approval, root=root)
        if not dry_run:
            # The ledger is the atomic commit point. After an interruption between these
            # links the complete, unreferenced report is reused on retry.
            _publish(staged_report, report_path)
            _publish(staged_ledger, ledger_path)
    return {"dry_run": dry_run, "gate_report": str(report_path), "ledger": str(ledger_path),
            "remaining_blockers": blockers}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worksheet", type=Path, required=True)
    parser.add_argument("--data-audit", type=Path)
    parser.add_argument("--split-audit", type=Path)
    parser.add_argument("--reviewer", required=True, help="Signed name and role of the independent reviewer")
    parser.add_argument("--decision", choices=["pass"], required=True)
    parser.add_argument("--recorded-by", required=True)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Perform the same validation without publishing")
    args = parser.parse_args(argv)
    try:
        result = record_review(**vars(args))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.exit(1, f"Review recording did not complete: {error}\n")
    print(json.dumps(result, indent=2))
    if args.freeze and not args.dry_run:
        print(f"Launch check: python -m scripts.controlled_campaign --manifest {MANIFEST_PATH.as_posix()} "
              f"--gates {(BASE_LEDGER_PATH.parent / FREEZE_LEDGER).as_posix()}")


if __name__ == "__main__":
    main()
