"""Verify the registered FairLens analysis files, or require their signed protocol freeze."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from research.artifacts import canonical_hash

ROOT = Path(__file__).resolve().parents[1]
PHASE2 = ROOT / "docs/phase2"
CANDIDATE = PHASE2 / "campaign-gates-after-review-corrections.json"
FROZEN = PHASE2 / "campaign-gates-protocol-v1.json"
REQUIRED_FILES = {"PLAN.md", "research/analysis_plan.md", "research/evaluation.py",
                  "scripts/paired_statistics.py", "scripts/bootstrap_metrics.py"}


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _checked_file(base, ref):
    path = base / ref["path"]
    data = path.read_bytes()
    if _digest(data) != ref["sha256"]:
        raise ValueError(f"Registered digest differs: {path}")
    return data


def stage_evidence(refs, base, staged_base, root):
    """Mirror the ledger's exact report bytes and relative references for the bound executor."""
    base, root = Path(base).resolve(), Path(root).resolve()
    files = {}
    for ref in refs.values():
        relative = Path(ref["path"])
        source = (base / relative).resolve()
        if relative.is_absolute() or not source.is_relative_to(root):
            raise ValueError(f"Evidence is outside the project: {relative}")
        data = _checked_file(base, ref)
        target = Path(staged_base) / os.path.relpath(source, base)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        files[source] = data
    return files


def verify_analysis_snapshot(report, root=ROOT):
    """Compare the current files and recoverable archive with the approved inventory."""
    if report.get("kind") != "analysis_plan" or report.get("status") != "passed":
        raise ValueError("A passed analysis-plan report is required")
    inventory = report.get("analysis_files_sha256", {})
    if not REQUIRED_FILES.issubset(inventory) or "snapshot" not in report:
        raise ValueError("Analysis report has no complete registered snapshot")
    plan_path = "research/analysis_plan.md"
    if (report["plan"]["path"] != plan_path or report["plan"]["sha256"] != inventory[plan_path]
            or report["code_and_config_sha256"]["research/evaluation.py"] != inventory["research/evaluation.py"]):
        raise ValueError("Analysis plan or metric implementation differs between bindings")
    root = Path(root).resolve()
    archive_path = root / report["snapshot"]["path"]
    if _digest(archive_path.read_bytes()) != report["snapshot"]["sha256"]:
        raise ValueError(f"Registered archive digest differs: {archive_path}")
    try:
        with ZipFile(archive_path) as archive:
            if sorted(archive.namelist()) != sorted(inventory):
                raise ValueError("Registered archive file inventory differs")
            for name, digest in inventory.items():
                path = (root / name).resolve()
                if not path.is_relative_to(root) or path.relative_to(root).as_posix() != name:
                    raise ValueError(f"Unexpected registered path: {name}")
                if _digest(archive.read(name)) != digest:
                    raise ValueError(f"Archived analysis file differs: {name}")
                if _digest(path.read_bytes()) != digest:
                    raise ValueError(f"Working analysis file differs from registered snapshot: {name}")
    except BadZipFile as exc:
        raise ValueError(f"Invalid registered archive: {archive_path}") from exc
    return report["snapshot"]["sha256"]


def verified_ledger(path, *, require_frozen=False, root=ROOT):
    """Validate the reviewed files before handing the ledger to a consumer."""
    path = Path(path)
    document = json.loads(path.read_bytes())
    frozen = document.get("schema_version") == 2
    ledger = document["controlled_campaign"] if frozen else document
    state = ledger["freeze"]
    if require_frozen and not frozen:
        raise ValueError("A signed protocol-v1 freeze is required")
    if not frozen and (ledger.get("schema_version") != 1 or state.get("status") != "not_frozen"):
        raise ValueError("Unrecognized ledger format for controlled admission")
    refs = ledger["evidence"]
    report = json.loads(_checked_file(path.parent, refs["analysis_plan"]))
    verify_analysis_snapshot(report, root=root)
    if frozen:
        if (ledger.get("schema_version") != 1 or state.get("status") != "frozen"
                or state.get("protocol_version") != "protocol-v1"
                or state.get("manifest_id") != report["manifest_id"]
                or state.get("analysis_plan") != refs["analysis_plan"]
                or state.get("evidence_sha256") != canonical_hash(refs)
                or not str(state.get("recorded_by") or "").strip() or not state.get("recorded_at")):
            raise ValueError("Frozen evidence does not match the registered analysis")
        review = json.loads(_checked_file(path.parent, refs["independent_data_review"]))
        if (review.get("kind") != "independent_data_review" or review.get("status") != "passed"
                or review.get("manifest_id") != report["manifest_id"] or review.get("overall_decision") != "pass"):
            raise ValueError("Frozen ledger has no matching passed independent data review")
    return ledger, report


def verify_if_frozen():
    """Existing pilots can run before freeze. Each frozen statistics call checks its inputs."""
    if FROZEN.exists():
        verified_ledger(FROZEN, require_frozen=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gates", type=Path)
    parser.add_argument("--require-frozen", action="store_true")
    args = parser.parse_args(argv)
    path = args.gates or (FROZEN if args.require_frozen or FROZEN.exists() else CANDIDATE)
    try:
        ledger, report = verified_ledger(path, require_frozen=args.require_frozen)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.exit(1, f"Analysis verification failed: {exc}\n")
    print(json.dumps({"analysis_version": report["plan"]["version"], "archive": report["snapshot"],
                      "files_verified": len(report["analysis_files_sha256"]), "freeze": ledger["freeze"]["status"]},
                     indent=2))


if __name__ == "__main__":
    main()
