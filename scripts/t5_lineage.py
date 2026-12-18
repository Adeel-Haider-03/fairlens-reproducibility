"""Audit the linked A and B receipts for T5/F4 without reopening models or predictions.

Registry nodes identify the exact recipes, seeds and dependencies. The linked
reports supply actual run IDs and payload digests. A records estimator digests
for all C4 arms. B records paired baseline/reweighing settings and preprocessing
for all three arms. For B the EG estimator check relies on the original reader's
verified recipe and the registered m0 assignment.
"""
import json
import re

from research import registry
from research.artifacts import canonical_hash
from research.methods import classical
from scripts import c5_predictions, f1_inputs, reliability_events
from scripts.verify_analysis_snapshot import ROOT


PAIRS = {k: v for k, v in f1_inputs.PAIRS.items() if k[0] in ("C4", "C5", "C6")}
SYSTEMS = {name for pair in PAIRS.values() for name in pair}
SEEDS = {"A": tuple(range(1000, 1030)), "B": tuple(range(2000, 2010))}
STAGES = ("fit", "prediction")
PARENT_IDS = ("fit_node_id", "fit_run_id", "prediction_node_id", "prediction_run_id")
SUCCESS = ("fit_training_sha256", "fit_resolved_params_sha256", "fit_diagnostics_sha256", "predictions_sha256")
POST = ("scored_validation_sha256", "calibration_rule_sha256")
FAILURE = ("fit_failure_sha256", "failure_sha256", "fit_failure_class", "prediction_failure_class", "root_failure")


def _digests(item, *keys):
    for key in keys:
        if not re.fullmatch("[0-9a-f]{64}", item.get(key, "")):
            raise ValueError(f"Missing or invalid {key} in T5 evidence")


def _nodes(builder, ds, exp, split, seed):
    cell = builder.cell(ds, split - 2000, seed - 1000)
    nodes = {name: builder.parent(name, cell, exp) for name in (*registry.CORE, "EG-LR", "EG-RF")}
    nodes.update({f"{m}({p})": builder.post(m, nodes[p], exp) for p in registry.CORE for m in ("CEO", "TO")})
    if nodes.keys() != SYSTEMS:
        raise ValueError("C4–C6 systems differ from the registered roster")
    return nodes


def _status(name, item):
    """The only unsuccessful paths in the frozen C4–C6 inventory are strict CEO failures."""
    if item["fit_status"] == "success" and item["prediction_status"] == "completed":
        _digests(item, *SUCCESS)
        if name.startswith(("CEO(", "TO(")):
            _digests(item, *POST)
        if item.keys() & set(FAILURE):
            raise ValueError(f"{name}: conflicting failure evidence on completed prediction")
        return
    root = item.get("root_failure", {})
    _digests(item, "fit_failure_sha256", "failure_sha256")
    if (not name.startswith("CEO(") or item["fit_status"] != "failed" or item["prediction_status"] != "blocked"
            or item["fit_failure_class"] != "numerical" or item["prediction_failure_class"] != "dependency"
            or root["stage"] != "postprocess_fit" or root["run_id"] != item["fit_run_id"]
            or root["node_id"] != item["fit_node_id"] or root["failure_sha256"] != item["fit_failure_sha256"]
            or item.keys() & set(SUCCESS + POST)):
        raise ValueError(f"{name}: unexpected failure or incorrect blocked prediction lineage")


def _family(items, exp, family, seed):
    base, rw, eg = (items[f"{arm}-{family}"] for arm in ("B", "RW", "EG"))
    if (base["fit_training_sha256"] != eg["fit_training_sha256"]
            or base["preprocessing_sha256"] != rw["preprocessing_sha256"]):
        raise ValueError(f"{family}: inconsistent C4 training or preprocessing")
    if exp == "A":
        params = classical._make_estimator(family, seed, 6, {}).get_params(deep=False)
        digest = canonical_hash(params)
        if params["random_state"] != seed or any(i["estimator_sha256"] != digest for i in (base, rw, eg)):
            raise ValueError(f"{family} {seed}: C4 estimator or seed differs")
    else:
        _digests(base, "paired_settings_sha256")
        if (eg["preprocessing_sha256"] != base["preprocessing_sha256"]
                or base["paired_settings_sha256"] != rw["paired_settings_sha256"]
                or base["weight_routing"] != "none" or base["input_sample_weights"] is not None
                or rw["weight_routing"] != "estimator.fit(sample_weight)" or not rw["input_sample_weights"]):
            raise ValueError(f"{family}: C4 m0 settings, weights or preprocessing differ")


def _cell(items, nodes, exp, split, seed, by_node, by_run):
    for name, pair in nodes.items():
        item = items[name]
        if (item["system"] != name or item["training_seed"] != seed
                or exp == "B" and item["split_seed"] != split):
            raise ValueError(f"{name}: incorrect {exp} assignment at {split}/{seed}")
        _digests(item, "fit_run_id", "prediction_run_id")
        for stage, node in zip(STAGES, pair):
            run = item[stage + "_run_id"]
            if (item[stage + "_node_id"] != node or by_node.setdefault(node, run) != run
                    or by_run.setdefault(run, node) != node):
                raise ValueError(f"{name}: {stage} node or run identity differs at {split}/{seed}")
        _status(name, item)
    for family in ("LR", "RF"):
        _family(items, exp, family, seed)
    for parent in registry.CORE:
        _digests(items[parent], "preprocessing_sha256")
        ceo, to = (items[f"{method}({parent})"] for method in ("CEO", "TO"))
        for child in (ceo, to):
            if any(child["parent_" + k] != items[parent][k] for k in PARENT_IDS):
                raise ValueError(f"{child['system']}: C5 parent differs at {split}/{seed}")
        if ceo["fit_status"] == to["fit_status"] == "success" and any(
                ceo[k] != to[k] for k in ("fit_training_sha256", "scored_validation_sha256")):
            raise ValueError(f"{parent}: C6 validation evidence differs at {split}/{seed}")


def _coverage(report, exp, seeds):
    """Derive valid blocks from receipts, then check arm and paired inventories."""
    complete, excluded = {}, {}
    for name in SYSTEMS:
        rows = report["inputs"][name]
        summary = report["systems"][name]
        counts = c5_predictions._counts(list(rows.values()))
        complete[name] = {s for s in seeds if rows[str(s)]["prediction_status"] == "completed"}
        missing = sorted(set(seeds) - complete[name])
        skipped = {str(s): reliability_events.unavailable(rows[str(s)]) for s in missing}
        excluded[name] = skipped
        if exp == "A":
            if (any(summary[k] != counts[k] for k in ("completed", "blocked"))
                    or summary["fit_failure"]["positive_seeds"] != missing
                    or summary["fit_failure"]["numerator"] != counts["failed_fits"]
                    or summary["prediction_failure"]["excluded"] != skipped
                    or summary["prediction_failure"]["numerator"] != 0):
                raise ValueError(f"{name}: A marginal failures differ")
        elif (summary["accounting"] != counts or summary["excluded"] != skipped
              or summary["completed_splits"] != sorted(complete[name])):
            raise ValueError(f"{name}: B marginal coverage differs")
    pairs = {}
    for row in report["comparisons"]:
        key = row["contrast"], row["tag"]
        if key[0] not in ("C4", "C5", "C6"):
            continue
        left, right = row["left"], row["right"]
        if key in pairs or PAIRS.get(key) != (left, right):
            raise ValueError(f"{exp} {key}: duplicate or misassigned contrast")
        paired = complete[left] & complete[right]
        pairs[key] = paired
        skipped = {s: {n: excluded[n][s] for n in (left, right) if s in excluded[n]}
                   for s in excluded[left].keys() | excluded[right].keys()}
        if exp == "A":
            reasons = {s: " / ".join(v.values()) for s, v in skipped.items()}
            for event in ("joint_improvement", "recall_deterioration"):
                if (row[event]["evaluable"] != len(paired) or row[event]["excluded"] != reasons
                        or row[event]["eligible"] != len(seeds)):
                    raise ValueError(f"{key}: A matched seeds differ")
        elif (row["paired_splits"] != sorted(paired) or row["excluded"] != skipped or row["pairing"] != "matched"
              or row["valid_only_due_to_run_failures"] != bool(skipped)):
            raise ValueError(f"{key}: B matched splits differ")
    if pairs.keys() != PAIRS.keys():
        raise ValueError(f"{exp}: missing C4–C6 contrast")
    for p in registry.CORE:
        tag = p.lower()
        if pairs["C6", tag] != pairs["C5", "ceo-" + tag] & pairs["C5", "to-" + tag]:
            raise ValueError(f"{exp} {p}: C6 differs from common C5 blocks")
    matched = {c: sum(len(ids) for (contrast, _), ids in pairs.items() if contrast == c) for c in ("C4", "C5", "C6")}
    failures = sum(map(len, excluded.values()))
    requests = len(seeds) * len(SYSTEMS)
    return {"blocks": len(seeds), "fit_attempts": requests, "completed_predictions": requests - failures,
            "failed_fits": failures, "blocked_predictions": failures, "c4_rf_seed_blocks": len(seeds),
            "c5_parent_links": 2 * len(seeds) * len(registry.CORE), "c6_common_parents": len(seeds) * len(registry.CORE),
            "matched_pairs": matched}


def check(ds, a, b):
    """Return JSON counts for the two designs and their exact s0/m0 overlap.

    A and B count system requests and links within each design, including failed
    fits. c4_rf_seed_blocks counts verified seed assignments, c5_parent_links
    counts child-to-parent links and c6_common_parents counts parent blocks.
    matched_pairs totals usable contrast-block pairs by family. Top-level
    distinct_* counts each physical stage just once across A and B.
    """
    if (ds not in registry.DATASETS or a["split"] != "s0" or a["training_seeds"] != list(SEEDS["A"])
            or b["training_seed"] != 1000 or b["split_seeds"] != list(SEEDS["B"])
            or b["splits"].keys() != set(map(str, SEEDS["B"]))
            or len({v["split_manifest_id"] for v in b["splits"].values()}) != len(SEEDS["B"])
            or any(a[k] != v for k, v in b["splits"]["2000"].items())
            or any(v[k] != b[k] for v in b["splits"].values() for k in ("manifest_id", "gates_sha256"))):
        raise ValueError(f"{ds}: invalid T5 split or seed inventory")
    builder = registry._Builder(json.loads((ROOT / "research/configs/experiments/paper.yaml").read_bytes()))
    result, by_node, by_run = {}, {}, {}
    for exp, report in (("A", a), ("B", b)):
        seeds = SEEDS[exp]
        if ((report["experiment"], report["dataset"], report["prediction_seed"]) != (exp, ds, 3000)
                or any(report["inputs"][name].keys() != set(map(str, seeds)) for name in SYSTEMS)):
            raise ValueError(f"{ds}: incomplete T5 {exp} assignments")
        for block in seeds:
            split, seed = (2000, block) if exp == "A" else (block, 1000)
            items = {name: report["inputs"][name][str(block)] for name in SYSTEMS}
            _cell(items, _nodes(builder, ds, exp, split, seed), exp, split, seed, by_node, by_run)
        result[exp] = _coverage(report, exp, seeds)
    shared_failed = 0
    for name in SYSTEMS:
        x, y = a["inputs"][name]["1000"], b["inputs"][name]["2000"]
        if any(x[k] != y[k] for k in x.keys() & y.keys()):
            raise ValueError(f"{ds} {name}: shared s0/m0 evidence differs")
        shared_failed += x["fit_status"] == "failed"
    distinct = result["A"]["fit_attempts"] + result["B"]["fit_attempts"] - len(SYSTEMS)
    if len(by_node) != len(by_run) or len(by_run) != 2 * distinct:
        raise ValueError(f"{ds}: unexpected reuse outside s0/m0")
    result.update(shared_s0_m0_systems=len(SYSTEMS), shared_failed_fits=shared_failed,
                  distinct_fit_attempts=distinct, distinct_prediction_requests=distinct,
                  distinct_failed_fits=result["A"]["failed_fits"] + result["B"]["failed_fits"] - shared_failed)
    return result
