"""Experiment B split-block inference and descriptive reliability under protocol-v1."""
from collections import Counter
from functools import lru_cache
from statistics import mean, stdev

import numpy as np

from scripts import paired_statistics as stats, reliability_events as events
from scripts.bootstrap_metrics import ALL_ENDPOINTS


SPLITS = tuple(range(2000, 2010))


@lru_cache(maxsize=4096)
def _bootstrap(left, right, log_di):
    """Only identical ordered split IDs, values and log-DI rules can share a draw summary."""
    if right is None:
        return stats.bootstrap_scalar_runs(dict(left), pairing="single", log_di=log_di)
    return stats.bootstrap_split_differences(dict(left), dict(right), log_di=log_di)


def _endpoint(key, columns):
    """Columns cover completed runs, including any completed but undefined endpoint."""
    blocks = sorted(columns[0])
    values = [tuple((s, col[s][key]["value"]) for s in blocks) for col in columns]
    missing = {s: [col[s][key]["reason"] for col in columns] for s in blocks
               if any(col[s][key]["value"] is None for col in columns)}
    paired = len(columns) == 2
    cells = {s: None for s in SPLITS}
    for s in blocks:
        if s not in missing:
            cells[s] = columns[0][s][key]["value"]
            if paired:
                cells[s] -= columns[1][s][key]["value"]
    valid = [v for v in cells.values() if v is not None]
    n = len(valid)
    q = np.quantile(valid, [.025, .5, .975], method="linear").tolist() if n else [None] * 3
    desc = {"completed": len(blocks), "metric_valid": n, "completed_metric_undefined": len(missing),
            "mean": mean(valid) if n else None, "sample_sd": stdev(valid) if n >= 2 else None,
            "median": q[1], "quantile_0.025": q[0], "quantile_0.975": q[2],
            "range": [min(valid), max(valid)] if n else None}
    result = {"descriptives": desc, "block_values": cells, "undefined_reasons": missing,
              "valid_only": n < len(SPLITS)}
    if len(blocks) < 2:
        reason = "No completed blocks" if not blocks else "One completed block"
        return {**result, "estimate": desc["mean"], "interval": None, "valid_only_interval": None,
                "valid_replicates": 0, "undefined_replicates": 0, "no_interval_reason": reason}
    summary = _bootstrap(values[0], values[1] if paired else None, key == "log_di")
    if paired and summary["split_differences"] != {s: cells[s] for s in blocks}:
        raise ValueError(f"{key} differences disagree with the paired split estimator")
    if ((summary["estimate"] is None) != bool(missing)
            or (not missing and abs(summary["estimate"] - desc["mean"]) > 1e-10)):
        raise ValueError(f"{key} estimate disagrees with the evaluator")
    for field in ("estimate", "interval", "valid_only_interval", "valid_replicates", "undefined_replicates"):
        result[field] = summary[field]
    if n < 2:
        result.update(interval=None, valid_only_interval=None,
                      no_interval_reason="No metric-valid blocks" if not n else "One metric-valid block")
    elif key == "log_di" and missing:
        result["no_interval_reason"] = "Log-DI requires positive group rates in every completed block"
    return result


def endpoints(left, right=None):
    """Use all available system runs for marginals and only the shared blocks for pairs."""
    shared = set(left) if right is None else left.keys() & right.keys()
    columns = [{s: col[s] for s in sorted(shared)} for col in (left, right) if col is not None]
    return {k: _endpoint(k, columns) for k in ALL_ENDPOINTS}


def di_cases(observed):
    cases = {k: [] for k in ("missing_group", "zero_over_positive", "positive_over_zero", "zero_over_zero")}
    for seed, row in sorted(observed.items()):
        a, b = (row[f"group_{g}.selection_rate"]["value"] for g in (0, 1))
        if a is None or b is None:
            cases["missing_group"].append(seed)
        elif a == b == 0:
            cases["zero_over_zero"].append(seed)
        elif a == 0:
            cases["zero_over_positive"].append(seed)
        elif b == 0:
            cases["positive_over_zero"].append(seed)
    return {k: {"count": len(v), "splits": v} for k, v in cases.items()}


def frequency(outcomes, *, outside=()):
    """B split frequencies are descriptive. Test sets overlap."""
    skipped = set(outside)
    exclusions, hits = {}, []
    for seed, v in sorted(outcomes.items()):
        if v is True:
            hits.append(seed)
        elif v is not False:
            if not isinstance(v, str) or not v:
                raise ValueError("Missing split exclusion reason")
            exclusions[seed] = v
    if not skipped <= exclusions.keys():
        raise ValueError("Ineligible event counted as evaluable")
    n = len(outcomes) - len(exclusions)
    return {"numerator": len(hits), "evaluable": n, "eligible": len(outcomes) - len(skipped),
            "rate": len(hits) / n if n else None, "positive_splits": hits,
            "excluded": exclusions, "valid_only": n < len(outcomes) - len(skipped)}


def paired_events(left, right):
    results = {kind: frequency({s: events.compare(left[s], right[s], kind) for s in SPLITS})
               for kind in ("joint_improvement", "recall_deterioration")}
    recalls = results["recall_deterioration"]
    recalls["groups_by_split"] = {
        s: [k for k in events.RECALL if right[s][k] - left[s][k] > events.MARGIN]
        for s in recalls["positive_splits"]}
    return results


def policy_events(name, inputs, evaluated):
    """On acceptance the policy output is a verified copy of the selected candidate."""
    receipts = inputs[name]
    fallback = "RW-LR" if name.startswith("Guard-LR") else "RW-RF"
    accepted, worse, failed, components, forced = {}, {}, {}, {}, []
    for s, item in sorted(receipts.items()):
        role = item["selected_role"]
        adaptive = "selected_constraint" in item
        if role not in ("candidate", "fallback") or item["fallback_run_id"] != inputs[fallback][s]["prediction_run_id"]:
            raise ValueError(f"{name} split {s} has incompatible fallback lineage or role")
        accepted[s] = role == "candidate"
        gate = item["support_gate"] if adaptive else item["gates"]["support"]
        if gate["passed"] is False:
            forced.append(s)
            if accepted[s]:
                raise ValueError("Policy accepted a candidate despite insufficient support")
        if adaptive:
            if accepted[s] != (item["selected_constraint"] is not None):
                raise ValueError("Adaptive selection disagrees with the chosen role")
            source = item["candidates"][item["selected_constraint"]] if accepted[s] else inputs[fallback][s]
        else:
            if item["candidate_run_id"] != inputs["CEO(ADB)"][s]["prediction_run_id"]:
                raise ValueError("Guard does not use the registered raw candidate")
            source = inputs["CEO(ADB)" if accepted[s] else fallback][s]
        if item["selected_run_id"] != source["prediction_run_id"]:
            raise ValueError("Policy does not identify the selected source")
        if accepted[s]:
            a, b = evaluated[name][s], evaluated[fallback][s]
            worse[s] = events.compare(a, b, "deterioration")
            if worse[s] is True:
                components[s] = [k for k, flag in events._components(a, b, "deterioration").items() if flag]
            failed[s] = "Fallback not selected"
        else:
            worse[s] = "Candidate not accepted (" + ", ".join(item["triggers"]) + ")"
            failed[s] = item["fallback_status"] == "failed"
    takes = {s for s, value in accepted.items() if value}
    result = {"fallback_system": fallback, "support_rejection_splits": forced,
              "structural_support_rejection": len(forced) == len(SPLITS),
              "acceptance": frequency(accepted), "fallback": frequency({s: not v for s, v in accepted.items()}),
              "deterioration": {**frequency(worse, outside=set(SPLITS) - takes), "triggered_by_split": components},
              "selected_fallback_failure": frequency(failed, outside=takes),
              "trigger_counts": dict(Counter(t for item in receipts.values() for t in item["triggers"]))}
    if "candidates" in receipts[SPLITS[0]]:
        result["adaptive_costs"] = {}
        for cost in ("fnr", "fpr", "weighted"):
            rows = {s: i["candidates"][cost] for s, i in receipts.items()}
            invalid = {s for s, row in rows.items() if row.get("legacy_invalid_parameters")}
            selected = {s for s, i in receipts.items() if i["selected_constraint"] == cost}
            result["adaptive_costs"][cost] = {"completed": sum(i["prediction_status"] == "completed" for i in rows.values()),
                                               "invalid_rates": sorted(invalid), "selected": sorted(selected),
                                               "selected_with_invalid_rates": sorted(selected & invalid)}
    return result
