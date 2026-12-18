"""Project logical stage storage from the bound pilot; summarize observed serial memory."""

from collections import Counter, defaultdict
from statistics import median


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _stage_signature(node, nodes):
    """Track the producing model, postprocessor settings or policy dependencies."""
    kind, spec = node["kind"], node["spec"]
    if kind == "fit":
        detail = (spec["system"],)
    elif kind == "prediction":
        fitted = nodes[spec["fitted_id"]]
        detail = (fitted["kind"], *_stage_signature(fitted, nodes)[2:])
    elif kind == "postprocess_fit":
        detail = (spec["method"], nodes[spec["parent_fit_id"]]["spec"]["system"],
                  spec["parent_score_transform"], spec["parameters"].get("cost_constraint", "none"))
    elif kind == "policy":
        fallback = nodes[spec["fallback_prediction_id"]] if spec["fallback_prediction_id"] else None
        family = nodes[fallback["spec"]["fitted_id"]]["spec"]["system"] if fallback else "none"
        detail = (spec["policy"], str(spec.get("threshold", "adaptive")), family)
    else:
        raise ValueError(f"Unrecognized controlled stage {kind}")
    return (node["context"]["dataset"], kind, *detail)


def _same_method_signature(key):
    # Used only where a specific postprocessor's successful output was not seen.
    if key[1] == "postprocess_fit":
        return key[:3]
    if key[1:3] == ("prediction", "postprocess_fit"):
        return key[:4]
    return key


def _project_storage(nodes, training):
    measured, observed, success, same_method = {}, defaultdict(list), defaultdict(list), defaultdict(list)
    for stage in training["stages"]:
        node_id = stage["node_id"]
        node = nodes[node_id]
        _require(node["kind"] == stage["kind"] and node["context"]["dataset"] == stage["dataset"],
                 "Storage evidence references a different dataset or stage")
        _require(node_id not in measured and stage["status"] in ("success", "failed"),
                 "Expected one terminal pilot attempt per measured node")
        storage = stage["storage"]
        _require(all(type(storage[k]) is int and storage[k] > 0 for k in ("logical_bytes", "file_count")),
                 "Invalid measured artifact storage")
        measured[node_id] = stage
        key = _stage_signature(node, nodes)
        observed[key].append(storage)
        if stage["status"] == "success":
            success[key].append(storage)
            same_method[_same_method_signature(key)].append(storage)
    _require(len({s["run_id"] for s in measured.values()}) == len(measured), "Repeated pilot run identity")
    sizes = {key: sum(s["storage"][key] for s in measured.values()) for key in ("logical_bytes", "file_count")}
    totals = training["totals"]
    _require((len(measured), sizes["logical_bytes"], sizes["file_count"]) ==
             (totals["unique_stage_count"], totals["unique_stage_logical_bytes"], totals["unique_stage_file_count"]),
             "Reconciled stage storage differs from the measured pilot")

    remaining = Counter(_stage_signature(n, nodes) for node_id, n in nodes.items()
                        if not n["kind"].startswith("legacy_") and node_id not in measured)
    rows, coverage, projected = [], Counter(), Counter()
    for key in sorted(observed.keys() | remaining.keys()):
        saved = observed[key]
        count = remaining[key]
        peers = success.get(key, [])
        basis = "matching_payload"
        if not peers:
            peers = same_method.get(_same_method_signature(key), [])
            basis = "same_dataset_method_proxy" if peers else "unpriced"
        row = {"dataset": key[0], "kind": key[1], "payload": list(key[2:]),
               "observed_nodes": len(saved), "observed_logical_bytes": sum(s["logical_bytes"] for s in saved),
               "outstanding_nodes": count, "successful_peer_count": len(peers), "outstanding_basis": basis}
        coverage[basis] += count
        if peers and count:
            values = [s["logical_bytes"] for s in peers]
            files = {s["file_count"] for s in peers}
            _require(len(files) == 1, "Successful outputs within a storage stratum disagree on file count")
            for name, per_node in (("min", min(values)), ("median", median(values)), ("max", max(values))):
                amount = round(per_node * count)
                projected[name] += amount
                row[f"outstanding_{name}_logical_bytes"] = amount
            projected["files"] += count * next(iter(files))
        rows.append(row)
    priced = sum(remaining.values()) - coverage["unpriced"]
    legacy = Counter(n["kind"] for n in nodes.values() if n["kind"].startswith("legacy_"))
    _require(len(measured) + sum(remaining.values()) + sum(legacy.values()) == len(nodes),
             "Storage coverage does not reconcile to the graph")
    return {
        "controlled_nodes": len(measured) + sum(remaining.values()), "observed_nodes": len(measured),
        "observed_failed_nodes": sum(s["status"] == "failed" for s in measured.values()),
        "observed": sizes, "priced_outstanding_nodes": priced, "unpriced_controlled_nodes": coverage["unpriced"],
        "outstanding_by_basis": dict(sorted(coverage.items())), "unpriced_legacy_nodes": dict(sorted(legacy.items())),
        "outstanding_logical_bytes": {k: projected[k] for k in ("min", "median", "max")},
        "gross_priced_logical_bytes": {k: sizes["logical_bytes"] + projected[k] for k in ("min", "median", "max")},
        "outstanding_file_count": projected["files"], "gross_priced_file_count": sizes["file_count"] + projected["files"],
        "strata": rows,
        "assumptions": [
            "Keep one terminal artifact per observed node and budget one successful artifact per priced outstanding node. Gross includes the observed footprint once. Outstanding storage assumes all measured artifacts remain available for reuse.",
            "Within a dataset use compressed payloads from the matching parent system, postprocessor method/parent/transform/constraint, prediction producer or policy/fallback/threshold. Transfer their sizes across seeds, splits, encodings, protected-feature settings and neural epoch/weight variants. Compression and policy selections on those inputs have not been measured.",
            "If a postprocessor or its prediction has no successful exact-format exemplar, use successful records of the same method and stage kind on that dataset. Exact failed artifacts retain their measured sizes.",
            "The sensitivity applies the observed minimum, median or maximum to each outstanding stratum, rounding the stratum totals to bytes. These scenarios are not confidence intervals or capacity limits.",
            "Only logical bytes and files in scientific stage directories are included. Filesystem allocation and metadata, worker sidecars, summaries, raw/prepared inputs, environment, backups, bootstrap outputs, retries and historical L/D18 storage are additional.",
        ],
    }


def estimate_storage_memory(manifest, training_audit, bootstrap_report, *, bootstrap_cells):
    """Consume hash-verified manifest and reports; do not inspect any test scores."""
    for report in (training_audit, bootstrap_report):
        _require(all(report[k] == manifest[k] for k in ("manifest_id", "registry_sha256", "environment_id")),
                 "Resource evidence has a different manifest, registry or environment")
    nodes = {n["node_id"]: n for n in manifest["nodes"]}
    _require(len(nodes) == len(manifest["nodes"]), "Duplicate node in resource inventory")
    cells = list(bootstrap_cells)
    _require(sorted(r["dataset"] for r in cells) == sorted(r["dataset"] for r in bootstrap_report["cells"])
             and len(cells) == len({r["dataset"] for r in cells}) and cells, "Bootstrap memory coverage differs")
    worker = training_audit["cells"]
    serial = [r["resources"] for r in cells]
    _require(worker and all(r["status"] == "passed" for r in serial), "Resource measurements did not pass")
    memory = {}
    for metric in ("resident", "private_commit"):
        field = f"native_lifetime_peak_{metric}_bytes"
        training_peak = max(r[field] for r in worker)
        _require(training_peak == training_audit["totals"][f"maximum_observed_worker_peak_{metric}_bytes"],
                 "Reconciled memory peak differs from the training audit")
        memory[f"training_worker_peak_{metric}_bytes"] = training_peak
        memory[f"three_seed_bootstrap_process_peak_{metric}_bytes"] = max(r[field] for r in serial)
    memory["basis"] = ("Windows native process-lifetime peaks on a single six-thread reference worker at a time. "
                       "Bootstrap cells share one process. Imports and retained allocations count; child processes "
                       "and other host applications are outside the counters. Full-scale bootstrap, alternate recipes "
                       "and legacy memory remain unmeasured. These peaks cannot establish a machine RAM limit.")
    measurement_sizes = [r["measurement_file_storage"] for r in worker]
    return {"stage_storage": _project_storage(nodes, training_audit), "observed_memory": memory,
            "pilot_measurement_sidecars_only": {
                "worker_directories": len(worker),
                **{k: sum(s[k] for s in measurement_sizes) for k in ("logical_bytes", "file_count")},
                "scope": "Observed worker evidence directory totals; excluded from stage estimates. Future batching controls this overhead."}}
