"""Read-only experiment G audit of explicitly supplied immutable campaign summaries.

No fits, retries, gate-ledger edits or tolerance overrides are provided. Subset
audits are useful diagnostics but cannot pass the complete experiment G gate.
"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Set the same CPU reference before importing numeric dependencies.
from research.run import configure_cpu
configure_cpu(6)

import numpy as np

from research.apply_policies import SavedRun
from research.artifacts import ArtifactIntegrityError, canonical_hash, _file_hash
from research.campaign import verify_manifest, _write_immutable

DATASETS = frozenset({"adult", "compas", "german", "taiwan"})
REPEATS = (0, 1, 2)
SCORE_ATOL = 1e-6
HEX_ID = re.compile(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _normalize(value, references, *, drop_repeat=False, diagnostic=False):
    """Replace only known identifiers; leave all other scientific values intact."""
    if isinstance(value, dict):
        return {key: _normalize(item, references, drop_repeat=drop_repeat, diagnostic=diagnostic)
                for key, item in value.items()
                if not (drop_repeat and key == "repeat_id")
                and not (diagnostic and key in {"traceback", "warnings"})}
    if isinstance(value, list):
        return [_normalize(item, references, drop_repeat=drop_repeat, diagnostic=diagnostic) for item in value]
    if isinstance(value, str):
        if value in references:
            return references[value]
        # Dependency exception messages contain an embedded run identifier.
        if diagnostic:
            return HEX_ID.sub(lambda match: references.get(match[0], match[0]), value)
    return value


def normalized_nodes(manifest):
    """Normalize DAG structure in order, dropping repeat_id and no other setting."""
    references, normalized = {}, {}
    for node in manifest["nodes"]:
        if node["context"] is None:
            continue
        if any(parent not in references for parent in node["dependencies"]):
            raise ArtifactIntegrityError("Bound graph is not in dependency order")
        value = {"kind": node["kind"],
                 "spec": _normalize(node["spec"], references, drop_repeat=True),
                 "context": _normalize(node["context"], references, drop_repeat=True),
                 "dependencies": [references[parent] for parent in node["dependencies"]],
                 "provenance_id": manifest["provenance_id"], "environment_id": manifest["environment_id"]}
        key = canonical_hash(value)
        references[node["node_id"]] = key
        normalized[node["node_id"]] = {"normalized_id": key, "configuration": value}
    return normalized


def _load_sources(manifest, summary_paths):
    """Verify summary contents and every artifact; never trust its saved path."""
    nodes = {node["node_id"]: node for node in manifest["nodes"]}
    sources, summaries = {}, []
    seen_paths = set()
    for input_path in summary_paths:
        path = Path(input_path).resolve()
        if path in seen_paths:
            raise ValueError("Duplicate summary input")
        seen_paths.add(path)
        summary = _read(path)
        if (summary.get("schema_version") != 1 or summary.get("purpose") not in {"pilot", "campaign"}
                or summary.get("manifest_id") != manifest["manifest_id"]):
            raise ArtifactIntegrityError("Summary is not bound to this campaign manifest")
        if path.name != f"summary-{canonical_hash(summary)[:16]}.json":
            raise ArtifactIntegrityError("Summary content-addressed filename differs")
        rows = summary.get("runs", [])
        requested = summary.get("requested", [])
        if (len(set(requested)) != len(requested) or set(requested) != {row["node_id"] for row in rows}
                or len(rows) != len(requested)):
            raise ArtifactIntegrityError("Summary requested/run coverage differs or contains duplicates")
        summaries.append({"path": str(path), "sha256": _file_hash(path),
                          "gates_sha256": summary["gates_sha256"], "run_count": len(rows)})
        for row in rows:
            node_id, run_id = row["node_id"], row["run_id"]
            if node_id not in nodes or not isinstance(run_id, str) or not re.fullmatch(r"[0-9a-f]{64}", run_id):
                raise ArtifactIntegrityError("Unknown node or invalid run identifier")
            if node_id in sources:
                raise ArtifactIntegrityError("Ambiguous duplicate node attempts in supplied summaries")
            node = nodes[node_id]
            source_path = path.parent / run_id
            if not source_path.is_dir():
                raise ArtifactIntegrityError("Explicit summary references a missing artifact")
            source = SavedRun(source_path)
            # Timing, checksums and all final status fields must agree too.
            saved_record = {key: value for key, value in source.record.items() if key != "path"}
            if {key: value for key, value in row.items() if key not in {"node_id", "path"}} != saved_record:
                raise ArtifactIntegrityError("Summary metadata differs from verified artifact")
            expected = {"schema_version": 1, "purpose": "campaign_stage", "node_id": node_id,
                        "scientific_id": node["scientific_id"], "kind": node["kind"],
                        "spec": node["spec"], "context": node["context"],
                        "provenance_id": manifest["provenance_id"], "environment_id": manifest["environment_id"]}
            if {k: v for k, v in source.config.items() if k not in {"parent_ids", "retry"}} != expected:
                raise ArtifactIntegrityError("Artifact scientific/configuration binding differs")
            if not {"parent_ids", "retry"}.issubset(source.config):
                raise ArtifactIntegrityError("Artifact attempt identity is incomplete")
            sources[node_id] = source
    # Explicit summaries must contain dependency attempts, not just output rows.
    for node_id, source in sources.items():
        dependencies = nodes[node_id]["dependencies"]
        if any(parent not in sources for parent in dependencies):
            raise ArtifactIntegrityError("Explicit summaries omit a referenced dependency attempt")
        if source.config["parent_ids"] != [sources[parent].run_id for parent in dependencies]:
            raise ArtifactIntegrityError("Artifact parent attempt references differ")
    return sources, summaries


def _retained_numerical_failure(failure):
    diagnostics = failure.get("diagnostics", {})
    kind = diagnostics.get("failure_class")
    if kind == "numerical":
        return True
    if kind == "dependency" and failure.get("exception_type") == "research.campaign_stages.DependencyFailure":
        return _retained_numerical_failure(diagnostics.get("parent_failure", {}))
    if failure.get("exception_type") == "research.apply_policies.PolicySelectionError":
        return _retained_numerical_failure(diagnostics.get("selected_failure") or {})
    return False


def _arrays(source):
    arrays = source.arrays()
    for partition in ("validation", "test"):
        required = {f"{partition}_{field}" for field in ("sample_ids", "y_true", "groups", "labels", "scores")}
        if not required.issubset(arrays):
            raise ArtifactIntegrityError("Successful G stage lacks required prediction arrays")
        size = len(arrays[f"{partition}_sample_ids"])
        if not size or any(arrays[key].shape != (size,) for key in required):
            raise ArtifactIntegrityError("Prediction arrays are empty or misaligned")
        if len(set(arrays[f"{partition}_sample_ids"].tolist())) != size:
            raise ArtifactIntegrityError("Prediction sample IDs are not unique")
        if not isinstance(source.diagnostics.get("score_semantics", {}).get(partition), str):
            raise ArtifactIntegrityError("Prediction score semantics are missing")
        scores = arrays[f"{partition}_scores"]
        if scores.dtype.kind not in "biuf" or not np.isfinite(scores).all():
            raise ArtifactIntegrityError("Prediction scores must be finite numeric values")
    training = source.path / "training.npz"
    if training.is_file():
        with np.load(training, allow_pickle=False) as archive:
            arrays.update({f"training_{key}": archive[key] for key in archive.files})
    return arrays


def _compare_arrays(left, right):
    differences, deviations = [], {}
    if set(left) != set(right):
        differences.append("array_inventory")
    for key in sorted(set(left) & set(right)):
        a, b = left[key], right[key]
        if a.shape != b.shape:
            differences.append(f"{key}:shape")
            continue
        # Labels, row membership, groups and all non-score discrete outputs
        # require exact equality. Continuous prediction extras use the same
        # fixed absolute score tolerance; relative tolerance is never applied.
        continuous = (key.endswith("_scores") or "_extra_" in key) and not key.endswith("_labels") and a.dtype.kind == "f" and b.dtype.kind == "f"
        if continuous:
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                differences.append(f"{key}:nonfinite")
                continue
            maximum = float(np.max(np.abs(a.astype(float) - b.astype(float)), initial=0.0))
            deviations[key] = maximum
            if maximum > SCORE_ATOL:
                differences.append(f"{key}:absolute_tolerance")
        elif not np.array_equal(a, b):
            differences.append(f"{key}:exact_equality")
    return differences, deviations


def audit_repeatability(manifest_path, summary_paths, *, datasets=None, root=ROOT):
    """Audit explicit saved runs, returning passed/failed/incomplete evidence.

    Integrity/binding violations raise instead of producing usable gate evidence.
    Missing repeats return incomplete; known differences remain visible even in
    an incomplete report. No file is created by this API.
    """
    manifest_path = Path(manifest_path).resolve()
    manifest = _read(manifest_path)
    verify_manifest(manifest, root=root)
    selected_datasets = DATASETS if datasets is None else frozenset(datasets)
    if not selected_datasets or not selected_datasets <= DATASETS:
        raise ValueError("Select one or more of the four registered datasets")
    normalized = normalized_nodes(manifest)
    required = [node for node in manifest["nodes"] if "G" in node["experiments"]]
    if {node["context"]["dataset"] for node in required} != DATASETS:
        raise ArtifactIntegrityError("Reviewed G manifest does not cover all four datasets")
    groups = {}
    for node in required:
        key = normalized[node["node_id"]]["normalized_id"]
        repeat = node["context"]["repeat_id"]
        if type(repeat) is not int or repeat not in REPEATS or repeat in groups.setdefault(key, {}):
            raise ArtifactIntegrityError("G has invalid or duplicate normalized repeat identities")
        groups[key][repeat] = node
    if any(set(nodes) != set(REPEATS) for nodes in groups.values()):
        raise ArtifactIntegrityError("G configurations are not matched across repeats 0/1/2")
    sources, summary_records = _load_sources(manifest, summary_paths)
    references = {node_id: entry["normalized_id"] for node_id, entry in normalized.items()}
    references.update({source.run_id: references[node_id] for node_id, source in sources.items()})
    comparisons, run_records = [], []
    selected_nodes = {node["node_id"] for node in required if node["context"]["dataset"] in selected_datasets}
    for node_id in sorted(selected_nodes & sources.keys()):
        source = sources[node_id]
        record = {"node_id": node_id, "normalized_id": references[node_id], "run_id": source.run_id,
                            "status": source.status, "path": str(source.path), "retry": source.config["retry"],
                            "checksums": source.record["checksums"],
                            "status_sha256": _file_hash(source.path / "status.json")}
        if source.status == "failed":
            record.update({"exception_type": source.failure["exception_type"],
                           "failure_class": source.failure.get("diagnostics", {}).get("failure_class"),
                           "retained_numerical_failure": _retained_numerical_failure(source.failure),
                           "normalized_failure_sha256": canonical_hash(_normalize(source.failure, references, diagnostic=True))})
        elif source.config["kind"] == "policy":
            record["normalized_selection_sha256"] = canonical_hash(_normalize(source.diagnostics, references, diagnostic=True))
            record["selected_normalized_id"] = references.get(source.diagnostics.get("selected_run_id"))
        run_records.append(record)
    for key, nodes in sorted(groups.items()):
        representative = nodes[0]
        if representative["context"]["dataset"] not in selected_datasets:
            continue
        available = {repeat: sources[node["node_id"]] for repeat, node in nodes.items() if node["node_id"] in sources}
        result = {"normalized_id": key, "dataset": representative["context"]["dataset"],
                  "kind": representative["kind"], "configuration": normalized[representative["node_id"]]["configuration"],
                  "runs": {str(repeat): {"node_id": nodes[repeat]["node_id"], "run_id": source.run_id,
                                          "status": source.status} for repeat, source in sorted(available.items())},
                  "missing_repeats": sorted(set(REPEATS) - available.keys()), "pairs": [], "blockers": []}
        arrays = {repeat: _arrays(source) for repeat, source in available.items() if source.status == "success"}
        for repeat, source in available.items():
            if source.status == "failed" and not _retained_numerical_failure(source.failure):
                result["blockers"].append(f"repeat_{repeat}:non_numerical_failure")
        for a, b in combinations(sorted(available), 2):
            left, right = available[a], available[b]
            differences, deviations = [], {}
            if left.status != right.status:
                differences.append("raw_status")
            elif left.status == "failed":
                if _normalize(left.failure, references, diagnostic=True) != _normalize(right.failure, references, diagnostic=True):
                    differences.append("failure_diagnostics")
            else:
                differences, deviations = _compare_arrays(arrays[a], arrays[b])
                if left.diagnostics.get("score_semantics") != right.diagnostics.get("score_semantics"):
                    differences.append("score_semantics")
                if representative["kind"] == "policy":
                    for name, x, y in (("selection_metadata", left.diagnostics, right.diagnostics),
                                       ("selection_parameters", _read(left.path / "resolved_params.json"),
                                        _read(right.path / "resolved_params.json"))):
                        if _normalize(x, references, diagnostic=True) != _normalize(y, references, diagnostic=True):
                            differences.append(name)
            result["pairs"].append({"repeats": [a, b], "differences": differences,
                                    "max_absolute_deviation_by_array": deviations,
                                    "status": "failed" if differences else "passed"})
        result["status"] = ("incomplete" if result["missing_repeats"] else "failed"
                            if result["blockers"] or any(pair["differences"] for pair in result["pairs"]) else "passed")
        comparisons.append(result)
    all_required = {node["node_id"] for node in required}
    missing = sorted(all_required - sources.keys())
    subset = selected_datasets != DATASETS
    mismatches = sum(bool(row["blockers"] or any(pair["differences"] for pair in row["pairs"])) for row in comparisons)
    incomplete = bool(missing or subset)
    status = "incomplete" if incomplete else "failed" if mismatches else "passed"
    deviations = [value for row in comparisons for pair in row["pairs"] for value in pair["max_absolute_deviation_by_array"].values()]
    report = {"schema_version": 1, "kind": "same_configuration_repeatability", "status": status,
              "manifest_id": manifest["manifest_id"], "manifest_path": str(manifest_path),
              "manifest_sha256": _file_hash(manifest_path), "registry_sha256": manifest["registry_sha256"],
              "provenance_id": manifest["provenance_id"], "environment_id": manifest["environment_id"],
              "code_and_config_sha256": manifest["provenance"]["code_and_config_sha256"],
              "auditor_sha256": _file_hash(Path(__file__)), "current_binding_verified": True,
              "criteria": {"repeat_ids": list(REPEATS), "score_absolute_tolerance": SCORE_ATOL,
                           "score_relative_tolerance": 0, "decisions": "exact", "policy_selection": "exact after known run-reference normalization",
                           "failure_comparison": "exception type/message and diagnostics; traceback/warnings excluded",
                           "normalization": "scientific DAG, ignoring repeat_id only"},
              "coverage": {"required_datasets": sorted(DATASETS), "selected_datasets": sorted(selected_datasets),
                           "subset_only": subset, "required_nodes": len(required), "provided_g_nodes": len(all_required & sources.keys()),
                           "missing_node_ids": missing, "selected_required_nodes": len(selected_nodes),
                           "selected_present_nodes": len(selected_nodes & sources.keys())},
              "counts": {"groups": len(comparisons), "group_status": dict(Counter(row["status"] for row in comparisons)),
                         "groups_with_differences_or_blockers": mismatches,
                         "retained_failed_stages": sum(row["status"] == "failed" for row in run_records)},
              "max_absolute_score_or_extra_deviation": max(deviations, default=None),
              "summary_files": summary_records, "verified_runs": run_records, "comparisons": comparisons,
              "fit_calls": 0, "gate_ledger_modified": False}
    return {**report, "report_id": canonical_hash(report)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--summary", action="append", type=Path, default=[])
    parser.add_argument("--dataset", action="append", choices=sorted(DATASETS))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit_repeatability(args.manifest, args.summary, datasets=args.dataset)
    _write_immutable(args.output, report)
    print(json.dumps({"status": report["status"], "report": str(args.output), "coverage": report["coverage"],
                      "counts": report["counts"]}, indent=2))
    raise SystemExit(0 if report["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
