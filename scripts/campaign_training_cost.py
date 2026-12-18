"""Project serial controlled stage time from saved durations in the bound pilot."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
import json
import math
from statistics import median


KINDS = ("fit", "postprocess_fit", "prediction", "policy")
LEVELS = ("min", "central", "max")
F_BASIS = "unmeasured_F_predictor_epoch_scenario"


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class StageClass:
    dataset: str
    kind: str
    system: str
    encoding: str
    include_protected: bool
    threads: int
    recipe: str
    operation: str


def _classifier(nodes):
    """Trace input scores to their producing method before matching durations."""
    @lru_cache(maxsize=None)
    def classify(node_id):
        node = nodes[node_id]
        spec = node["spec"]
        kind = node["kind"]
        if kind == "fit":
            return StageClass(spec["dataset"], kind, spec["system"], spec["encoding"],
                              spec["include_protected"], spec["threads"],
                              _json(spec["recipe"]), _json("fit"))
        if kind == "postprocess_fit":
            parent = classify(spec["parent_fit_id"])
            operation = {k: v for k, v in spec.items()
                         if k not in {"parent_fit_id", "parent_prediction_id", "fit_prediction_seed"}}
        elif kind == "prediction":
            parent = classify(spec["fitted_id"])
            operation = {"on": json.loads(parent.operation), "partitions": spec["partitions"]}
        elif kind == "policy":
            candidate = spec.get("candidate_prediction_id")
            if candidate is None:
                parent = classify(spec["candidates"]["weighted"])
                candidates = {key: json.loads(classify(value).operation) for key, value in spec["candidates"].items()}
            else:
                parent = classify(candidate)
                candidates = json.loads(parent.operation)
            fallback = spec["fallback_prediction_id"]
            operation = {k: v for k, v in spec.items()
                         if k not in {"candidate_prediction_id", "candidates", "fallback_prediction_id"}}
            operation.update(candidate=candidates, fallback=classify(fallback).system if fallback else None)
        else:
            raise ValueError(f"Unsupported stage {kind}")
        return replace(parent, kind=kind, operation=_json(operation))

    return classify


def _analogue(target, observations):
    if target in observations:
        return target, "matched_recipe_and_representation", 1
    standard = replace(target, encoding="onehot", include_protected=True)
    if standard in observations:
        return standard, "representation_proxy", 1

    if target.system in {"ADB", "NN"}:
        recipe = json.loads(standard.recipe)
        epochs = recipe["num_epochs"]
        if epochs in (50, 150):
            recipe.update(num_epochs=50, adversary_loss_weight=0.1)
            main = replace(standard, recipe=_json(recipe))
            if main in observations:
                if target.kind == "fit":
                    return main, F_BASIS, epochs / 50
                # Downstream stages consume saved validation/test scores.
                return main, "score_stage_on_variant_parent_proxy", 1

    if target.dataset == "german" and target.system == "B-RF" and target.kind in {"prediction", "postprocess_fit"}:
        recipe = json.loads(standard.recipe)
        recipe["arm"] = "RW"
        peer = replace(standard, system="RW-RF", recipe=_json(recipe))
        if peer in observations:
            return peer, "german_baseline_RF_success_path_from_reweighted_RF", 1
    return None, "unpriced", None


def _unit_seconds(samples):
    by_seed = defaultdict(list)
    for record in samples:
        by_seed[record["training_seed"]].append(record["saved_stage_elapsed_seconds"])
    seconds = [record["saved_stage_elapsed_seconds"] for record in samples]
    return {"min": min(seconds), "central": median(median(v) for v in by_seed.values()),
            "max": max(seconds)}


def _totals(rows):
    rows = list(rows)
    projected = {level: math.fsum(row["projected_remaining_seconds"][level] for row in rows)
                 for level in LEVELS}
    observed_seconds = math.fsum(row["observed_seconds"] for row in rows)
    return {
        "registered": sum(row["registered"] for row in rows),
        "observed": sum(row["observed"] for row in rows),
        "unpriced": sum(row["unpriced"] for row in rows),
        "observed_seconds": observed_seconds,
        "projected_remaining_seconds": projected,
        "from_scratch_seconds": {level: observed_seconds + value for level, value in projected.items()},
    }


def estimate_controlled_stages(manifest, pilot):
    """Estimate the gross single-worker workload. Remaining is relative to this pilot only."""
    if (manifest["manifest_id"] != pilot["manifest_id"] or manifest["environment_id"] != pilot["environment_id"]
            or manifest["registry_sha256"] != pilot["registry_sha256"]):
        raise ValueError("Timing pilot and campaign manifest have different bindings")
    nodes = {n["node_id"]: n for n in manifest["nodes"] if n["kind"] in KINDS}
    if len(nodes) != sum(n["kind"] in KINDS for n in manifest["nodes"]):
        raise ValueError("Duplicate controlled node")
    classify = _classifier(nodes)
    seen, samples, run_ids = {}, defaultdict(list), set()
    for record in pilot["stages"]:
        node_id = record["node_id"]
        target = classify(node_id)
        context = nodes[node_id]["context"]
        elapsed = record["saved_stage_elapsed_seconds"]
        if (node_id in seen or record["run_id"] in run_ids or record["dataset"] != target.dataset
                or record["kind"] != target.kind or record["training_seed"] != context["training_seed"]
                or record["repeat_id"] != context["repeat_id"] or record["execution"] not in {"new", "reused"}
                or record["status"] not in {"success", "failed"} or not math.isfinite(elapsed) or elapsed < 0):
            raise ValueError(f"Invalid timing observation {node_id}")
        seen[node_id] = record
        run_ids.add(record["run_id"])
        if record["status"] == "success":
            samples[target].append(record)

    work = defaultdict(list)
    for node_id in nodes:
        work[classify(node_id)].append(node_id)

    rows = []
    for target, node_ids in work.items():
        observed = [seen[i] for i in node_ids if i in seen]
        remaining = [i for i in node_ids if i not in seen]
        source, basis, factor = _analogue(target, samples)
        unit = _unit_seconds(samples[source]) if source is not None else None
        projected = {level: unit[level] * factor * len(remaining) if unit else 0 for level in LEVELS}
        recipe = json.loads(target.recipe)
        row = {
            "dataset": target.dataset, "kind": target.kind, "system": target.system,
            "encoding": target.encoding, "include_protected": target.include_protected,
            "threads": target.threads, "recipe": recipe, "operation": json.loads(target.operation),
            "basis_for_projection": basis, "factor": factor, "unit_observed_seconds": unit,
            "source_system": source.system if source is not None else None,
            "source_successes": len(samples[source]) if source is not None else 0,
            "source_training_seeds": sorted({r["training_seed"] for r in samples[source]}) if source else [],
            "registered": len(node_ids), "observed": len(observed),
            "observed_failed": sum(r["status"] == "failed" for r in observed),
            "observed_seconds": math.fsum(r["saved_stage_elapsed_seconds"] for r in observed),
            "unpriced": len(remaining) if source is None else 0,
            "projected_remaining_seconds": projected,
        }
        rows.append(row)

    totals = _totals(rows)
    direct = sorted({s["execution"] for s in seen.values()})
    return {
        "total": totals,
        "by_kind": {k: _totals(r for r in rows if r["kind"] == k) for k in KINDS},
        "by_dataset": {d: _totals(r for r in rows if r["dataset"] == d)
                       for d in sorted({r["dataset"] for r in rows})},
        "by_basis": {b: _totals(r for r in rows if r["basis_for_projection"] == b)
                     for b in sorted({r["basis_for_projection"] for r in rows})},
        "excluding_unmeasured_F_predictors": _totals(r for r in rows if r["basis_for_projection"] != F_BASIS),
        "audited_stage_records": {
            execution: {"count": sum(s["execution"] == execution for s in seen.values()),
                        "seconds": math.fsum(s["saved_stage_elapsed_seconds"] for s in seen.values()
                                             if s["execution"] == execution)}
            for execution in direct
        },
        "model": [
            f"Gross serialized stage work on the six-thread reference machine, one attempt per registered controlled node. Remaining is relative to the {len(seen)} unique pilot records only. Each observed duration, including the original duration of a reused stage and each retained failure, enters the gross estimate once.",
            "For each unobserved stage, use the successful same-dataset operation and parent system. The central unit time is the median of the within-training-seed medians. Low and high take the fastest and slowest observed successful units simultaneously, with the observed work held fixed. These scenarios carry no probability or coverage guarantee.",
            "Transfer from the reference s0 split, observed training seeds and prediction seed to other fixed-proportion splits, training seeds, prediction seeds and repeats. Host/timing variation is confounded with seed. Single-seed strata provide no direct information about variation across seeds.",
            "Representation proxy transfers the one-hot, protected-included measurement to an unmeasured encoding or protected-feature setting. Score-stage proxies transfer the same operation on the main parent to its F variant. Inputs have the same nominal row count; score distribution, representation and runtime may change.",
            "The F predictor scenario uses the 50-epoch main ADB or NN stage time. It assumes constant time across adversary loss weights and scales complete stage time by 3 for 150 epochs. Fixed setup also gets scaled, so the epoch effect is an unverified planning convention.",
            "On German, all observed strict weighted CEO stages with baseline RF scores and their downstream predictions failed. Retain their observed times. For unobserved stages assume a successful path and use the same operation from the reweighted RF parent. Future failure or retry frequencies are unknown.",
            "Stage clocks exclude some artifact finalization and omit worker startup, environment and gate checks, inter-stage delay, bootstrap work and all legacy work. Controller wall time requires a separate projection.",
        ],
        "strata": rows,
    }
