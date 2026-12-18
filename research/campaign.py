"""Bind the planning DAG and execute explicitly selected, protocol-gated nodes.

Default CLI action is planning. No gate is inferred from an approval of D8-D19.
Missing dependencies are never fitted implicitly. Numerical failures are terminal;
only an explicit infrastructure retry creates a new attempt and descendant IDs.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stdout, redirect_stderr
import errno
import io
import json
from pathlib import Path
import time
import warnings

from research.run import configure_cpu
configure_cpu(6)

from research.artifacts import (ArtifactStore, ArtifactIntegrityError, canonical_hash,
                                capture_provenance, _file_hash, _write_json)
from research.environment import environment_identity, check_environment_report
from research.registry import build_registry, validate_registry

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_GATES = ("full_recipes", "same_configuration_repeatability", "cross_machine",
                  "runtime_memory_storage_pilot", "statistics_fixtures", "independent_data_review",
                  "legacy_accounting", "analysis_plan")


class GateError(RuntimeError):
    pass


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_immutable(path, value):
    path = Path(path)
    if path.exists():
        if _read(path) != value:
            raise ArtifactIntegrityError(f"Immutable file differs: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(path, value, allow_nonfinite=False)


def bind_registry(registry, *, root=ROOT, split_root="data/prepared/foundation-smoke/splits"):
    """Read existing split manifests only; binding never prepares data or trains."""
    from research.data import load_dataset
    from research.splits import load_split_manifest
    from research.campaign_stages import method_spec
    validate_registry(registry)
    environment = environment_identity()
    provenance = capture_provenance(root)
    provenance_id = canonical_hash(provenance)
    nodes, by_id, datasets, splits = [], {}, {}, {}
    for planned in registry.nodes:
        node = {key: planned[key] for key in ("node_id", "kind", "spec", "dependencies", "experiments", "memberships")}
        if node["kind"] in {"legacy_task", "legacy_fit"}:
            node.update({"context": None, "scientific_id": None, "blocked_by": planned["execution_blocked_by"]})
        else:
            if node["kind"] == "fit":
                spec = node["spec"]
                method_spec(spec)
                dataset = spec["dataset"]
                if dataset not in datasets:
                    datasets[dataset] = load_dataset(dataset, root=Path(root))
                data = datasets[dataset]
                key = dataset, spec["split_seed"]
                if key not in splits:
                    relative = f"{split_root}/{dataset}/s{spec['split_seed']-2000}.json"
                    split = load_split_manifest(Path(root) / relative, data)
                    if split["split_seed"] != spec["split_seed"]:
                        raise ValueError("Split seed differs from registry")
                    splits[key] = {"dataset": dataset, "dataset_fingerprint": split["dataset_fingerprint"],
                        "raw_sha256": data.metadata["raw_sha256"], "dataset_spec_sha256": data.metadata["spec_sha256"],
                        "source_sha256": data.metadata["source_sha256"], "split_manifest_id": split["manifest_id"],
                        "split_path": relative, "split_file_sha256": _file_hash(Path(root) / relative)}
                node["context"] = {**splits[key], **{k: spec[k] for k in ("encoding", "include_protected", "training_seed", "repeat_id", "threads")}}
            else:
                contexts = [by_id[key]["context"] for key in node["dependencies"]]
                if not contexts or any(context != contexts[0] for context in contexts):
                    raise ValueError("Dependency contexts differ")
                node["context"] = contexts[0]
            scientific = {"kind": node["kind"], "spec": node["spec"], "context": node["context"],
                          "dependencies": [by_id[key]["scientific_id"] for key in node["dependencies"]],
                          "provenance_id": provenance_id, "environment_id": canonical_hash(environment)}
            node.update({"scientific_id": canonical_hash(scientific), "blocked_by": []})
        nodes.append(node)
        by_id[node["node_id"]] = node
    payload = {"schema_version": 1, "purpose": "bound_campaign_plan", "protocol_frozen": False,
               "registry_sha256": canonical_hash(registry.nodes), "provenance": provenance,
               "provenance_id": provenance_id, "environment": environment,
               "environment_id": canonical_hash(environment), "nodes": nodes}
    return {**payload, "manifest_id": canonical_hash(payload)}


def verify_manifest(manifest, *, root=ROOT):
    payload = {key: value for key, value in manifest.items() if key != "manifest_id"}
    if manifest.get("manifest_id") != canonical_hash(payload):
        raise ArtifactIntegrityError("Bound manifest checksum differs")
    if environment_identity() != manifest["environment"] or capture_provenance(root) != manifest["provenance"]:
        raise GateError("Current code/environment differs from bound manifest; bind a new plan")
    # Rebuild the reviewed graph and bind again: rejects a self-consistent but
    # edited recipe, dependency, data identity or scientific ID.
    registry = build_registry(_read(Path(root) / "research/configs/experiments/paper.yaml"))
    fresh = bind_registry(registry, root=root)
    if fresh != manifest:
        raise GateError("Registry/data/splits differ from bound manifest")


def gate_blockers(manifest, gate_path, mode="campaign"):
    if mode not in {"campaign", "pilot"}:
        raise ValueError("Execution mode must be campaign or pilot")
    if gate_path is None or not Path(gate_path).is_file():
        return ["Missing protocol gate evidence file"]
    gates, blockers = _read(gate_path), []
    base = Path(gate_path).resolve().parent
    refs = gates.get("evidence", {})
    required = ("reference_environment", "full_recipes") if mode == "pilot" else ("reference_environment", *REQUIRED_GATES)
    for name in required:
        try:
            ref = refs[name]
            path = base / ref["path"]
            if _file_hash(path) != ref["sha256"]:
                raise ValueError("evidence checksum differs")
            report = _read(path)
            if name == "reference_environment":
                if check_environment_report(path) != manifest["environment"]:
                    raise ValueError("environment differs")
            else:
                if report.get("kind") != name or report.get("status") != "passed":
                    raise ValueError("evidence is not a passed report for this gate")
                if report.get("code_and_config_sha256") != manifest["provenance"]["code_and_config_sha256"]:
                    raise ValueError("code/config binding differs")
                if report.get("environment_id") != manifest["environment_id"]:
                    raise ValueError("environment binding differs")
                if name == "full_recipes" and report.get("validator_sha256") != _file_hash(ROOT / "scripts/validate_full_recipes.py"):
                    raise ValueError("recipe validator binding differs")
                if name != "full_recipes" and report.get("registry_sha256") != manifest["registry_sha256"]:
                    raise ValueError("registry binding differs")
        except (KeyError, OSError, ValueError, RuntimeError, TypeError) as exc:
            blockers.append(f"{name}: {exc}")
    if mode == "campaign":
        freeze = gates.get("freeze", {})
        if (freeze.get("protocol_version") != "protocol-v1" or freeze.get("status") != "frozen"
                or freeze.get("manifest_id") != manifest["manifest_id"]
                or not isinstance(freeze.get("recorded_by"), str) or not freeze["recorded_by"].strip()
                or not freeze.get("recorded_at")
                or freeze.get("evidence_sha256") != canonical_hash(refs)):
            blockers.append("Protocol freeze is absent or not bound to this manifest and evidence")
    return blockers


def dependency_closure(manifest, targets):
    by_id = {node["node_id"]: node for node in manifest["nodes"]}
    wanted = set()
    def add(key):
        if key not in by_id:
            raise ValueError(f"Unknown node: {key}")
        if key not in wanted:
            wanted.add(key)
            for parent in by_id[key]["dependencies"]:
                add(parent)
    for key in targets:
        add(key)
    return [node["node_id"] for node in manifest["nodes"] if node["node_id"] in wanted]


def _failure_class(error):
    from research.campaign_stages import DependencyFailure
    from research.methods.postprocessing import PostprocessingFitError
    if isinstance(error, DependencyFailure):
        return "dependency"
    if isinstance(error, PostprocessingFitError) or isinstance(error, FloatingPointError):
        return "numerical"
    if isinstance(error, MemoryError) or (isinstance(error, OSError) and error.errno in {errno.ENOSPC, errno.EIO, errno.ETIMEDOUT}):
        return "infrastructure"
    return "implementation_or_input"


def validate_pilot_scope(manifest, targets):
    """A bounded pre-freeze allowance cannot be used to walk the whole A/B grid.

Allows primary s0/m0 G repeats and small representative timing checks only.
This is an upper bound, not a claim that those checks have been executed.
"""
    closure = set(dependency_closure(manifest, targets))
    representatives = {"ADB", "EG-LR", "EG-RF", "B-TabNet", "RW-TabNet"}
    for node in manifest["nodes"]:
        if node["node_id"] not in closure or node["kind"] != "fit":
            continue
        spec = node["spec"]
        primary = (spec.get("split_seed") == 2000 and spec.get("encoding") == "onehot"
                   and spec.get("include_protected") is True)
        main_recipe = spec.get("recipe", {}).get("num_epochs", 50) == 50 and spec.get("recipe", {}).get("adversary_loss_weight", .1) == .1
        reference = spec.get("training_seed") == 1000 and spec.get("repeat_id") in (0, 1, 2)
        representative = (spec.get("training_seed") in (1001, 1002) and spec.get("repeat_id") == 0
                          and spec.get("system") in representatives)
        long_neural = (spec.get("training_seed") == 1000 and spec.get("repeat_id") == 0
                       and spec.get("system") in {"NN", "ADB"}
                       and spec.get("recipe", {}).get("num_epochs") == 150
                       and spec.get("recipe", {}).get("adversary_loss_weight") == .1)
        if not primary or not (((reference or representative) and main_recipe) or long_neural):
            raise GateError("Node is outside the bounded reference/repeatability/pilot scope; campaign gates required")


def _attempt_identity(node, manifest, dependencies, retry=None):
    return {"schema_version": 1, "purpose": "campaign_stage", "scientific_id": node["scientific_id"],
            "node_id": node["node_id"], "kind": node["kind"], "spec": node["spec"], "context": node["context"],
            "provenance_id": manifest["provenance_id"], "environment_id": manifest["environment_id"],
            "parent_ids": [dependencies[key]["run_id"] for key in node["dependencies"]], "retry": retry}


def _validate_retry(store, base_identity, directive):
    if set(directive) != {"previous_run_id", "reason", "evidence_path", "evidence_sha256", "interrupted"}:
        raise ValueError("Retry requires a previous attempt, reason and hashed infrastructure evidence")
    previous = directive["previous_run_id"]
    if not isinstance(previous, str) or len(previous) != 64 or any(c not in "0123456789abcdef" for c in previous):
        raise ValueError("Invalid previous attempt ID")
    if not isinstance(directive["reason"], str) or not directive["reason"].strip() or type(directive["interrupted"]) is not bool:
        raise ValueError("Retry requires a nonempty reason and explicit interrupted boolean")
    if _file_hash(directive["evidence_path"]) != directive["evidence_sha256"]:
        raise ValueError("Retry evidence checksum differs")
    path = store.root / previous
    old = _read(path / "config.json")
    if canonical_hash(old) != previous:
        raise ArtifactIntegrityError("Prior attempt identity differs")
    if {k: v for k, v in old.items() if k != "retry"} != {k: v for k, v in base_identity.items() if k != "retry"}:
        raise ValueError("Retry does not reference this exact scientific request and dependency attempts")
    status = _read(path / "status.json")
    if status.get("status") == "running":
        if not directive["interrupted"]:
            raise ValueError("Incomplete attempt requires an explicit interrupted-process declaration")
        evidence = _read(directive["evidence_path"])
        if evidence.get("previous_run_id") != previous or evidence.get("process_confirmed_stopped") is not True:
            raise ValueError("Interrupted retry requires evidence that the original process is stopped")
    else:
        store.lookup(old)
        failure = _read(path / "failure.json") if status.get("status") == "failed" else {}
        if failure.get("diagnostics", {}).get("failure_class") != "infrastructure" or directive["interrupted"]:
            raise ValueError("Only recorded infrastructure failures can be retried; numerical outcomes remain terminal")
    return {**directive, "previous_snapshot_sha256": canonical_hash(
        {file.name: _file_hash(file) for file in sorted(path.iterdir()) if file.is_file()})}


@contextmanager
def _lease(store):
    path = store.root / ".executor-lease"
    try:
        path.mkdir()
    except FileExistsError as exc:
        raise RuntimeError("Executor lease exists; verify the previous process stopped before removing the stale empty lease") from exc
    try:
        yield
    finally:
        path.rmdir()


def execute(manifest, targets, *, store_root, gate_path, mode="campaign", retries=None, root=ROOT):
    from research.campaign_stages import execute_stage
    verify_manifest(manifest, root=root)
    blockers = gate_blockers(manifest, gate_path, mode)
    if blockers:
        raise GateError("Execution blocked: " + "; ".join(blockers))
    by_id = {node["node_id"]: node for node in manifest["nodes"]}
    wanted = set(targets)
    if not wanted or len(wanted) != len(targets) or wanted - set(by_id):
        raise ValueError("Select nonempty, unique known node IDs")
    selected = [node for node in manifest["nodes"] if node["node_id"] in wanted]
    if any(node["blocked_by"] for node in selected):
        raise GateError("Selected historical nodes remain unimplemented; no silent omission")
    if mode == "pilot":
        fits = [node for node in selected if node["kind"] == "fit"]
        if len(fits) > 32 or len(selected) > 256:
            raise GateError("Pilot is bounded to 32 parent fits and 256 total explicit nodes")
        validate_pilot_scope(manifest, targets)
    retries = retries or {}
    if set(retries) - set(dependency_closure(manifest, targets)):
        raise ValueError("Retry directives must target selected nodes or their saved dependencies")
    store, records = ArtifactStore(store_root), {}
    def resolve(key, allow_execute):
        if key in records:
            return records[key]
        node = by_id[key]
        dependencies = {parent: resolve(parent, parent in wanted and allow_execute) for parent in node["dependencies"]}
        identity = _attempt_identity(node, manifest, dependencies)
        if key in retries:
            identity["retry"] = _validate_retry(store, identity, retries[key])
        existing = store.lookup(identity)
        if existing is not None:
            records[key] = existing
            return existing
        if not allow_execute:
            raise GateError(f"Missing saved dependency {key}; no implicit fitting is permitted")
        path, started, logs = store.start(identity), time.perf_counter(), io.StringIO()
        caught = []
        try:
            with redirect_stdout(logs), redirect_stderr(logs), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                payload = execute_stage(node, dependencies, root)
            payload["diagnostics"]["warnings"] = [{"category": w.category.__name__, "message": str(w.message)} for w in caught]
            record = store.complete(path, **payload, elapsed_seconds=time.perf_counter()-started, logs=logs.getvalue())
        except Exception as error:
            original = dict(getattr(error, "diagnostics", {}))
            original["failure_class"] = _failure_class(error)
            error.diagnostics = original
            for warning in caught:
                logs.write(f"{warning.category.__name__}: {warning.message}\n")
            record = store.fail(path, error, time.perf_counter()-started, logs.getvalue())
        records[key] = record
        print(f"{node['kind']} {key[:12]}: {record['status']}", flush=True)
        return record
    with _lease(store):
        # Preflight all *external* dependencies before attempting any new stage.
        for node in selected:
            for parent in node["dependencies"]:
                if parent not in wanted:
                    resolve(parent, False)
        for node in selected:
            resolve(node["node_id"], True)
        summary = {"schema_version": 1, "purpose": mode, "manifest_id": manifest["manifest_id"],
                   "gates_sha256": _file_hash(gate_path), "requested": list(targets),
                   "runs": [{"node_id": node["node_id"], **records[node["node_id"]]} for node in selected]}
        summary_path = store.root / f"summary-{canonical_hash(summary)[:16]}.json"
        _write_immutable(summary_path, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", action="store_true", help="Bind the complete reviewed graph; never trains")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "data/prepared/campaign")
    parser.add_argument("--gates", type=Path, default=ROOT / "docs/phase1/campaign-gates.json")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--mode", choices=["campaign", "pilot"], default="campaign")
    parser.add_argument("--nodes", nargs="+", default=[])
    parser.add_argument("--with-dependencies", action="store_true", help="Explicitly include fitting prerequisites")
    parser.add_argument("--store", type=Path, default=ROOT / "artifacts/campaign")
    parser.add_argument("--retries", type=Path)
    args = parser.parse_args()
    from research.run import configure_cpu
    configure_cpu(6)
    if args.bind:
        if args.execute or args.manifest:
            parser.error("Binding and execution are separate actions")
        manifest = bind_registry(build_registry(_read(ROOT / "research/configs/experiments/paper.yaml")))
        path = args.output / f"manifest-{manifest['manifest_id'][:16]}.json"
        _write_immutable(path, manifest)
        print(path)
    elif args.manifest:
        manifest = _read(args.manifest)
        verify_manifest(manifest)
    else:
        parser.error("Provide --bind or --manifest")
    blockers = gate_blockers(manifest, args.gates, args.mode)
    print(json.dumps({"manifest_id": manifest["manifest_id"], "nodes": len(manifest["nodes"]),
                      "execution_blockers": blockers}, indent=2))
    if args.execute:
        if not args.nodes:
            parser.error("Execution requires explicit --nodes; full campaign launch is never a default")
        targets = dependency_closure(manifest, args.nodes) if args.with_dependencies else args.nodes
        summary = execute(manifest, targets, store_root=args.store, gate_path=args.gates, mode=args.mode,
                          retries=_read(args.retries) if args.retries else None)
        raise SystemExit(any(row["status"] != "success" for row in summary["runs"]))


if __name__ == "__main__":
    main()
