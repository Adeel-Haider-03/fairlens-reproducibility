"""Exploratory Track L estimates on five legacy assignment indices (protocol v1.1)."""
from functools import lru_cache
import json
import math

from research.registry import DATASETS, LADDER, LEGACY_FAMILIES
from scripts import seed_statistics
from scripts.bootstrap_metrics import ALL_ENDPOINTS
from scripts.legacy_pilot_audit import HISTORICAL


SEEDS = tuple(range(42, 47))
BA, GAP = "balanced_accuracy", "equalized_odds_gap"
CHANGES = (BA, GAP, "accuracy", "spd", "di", "aod", "eod")


def flatten(metrics):
    """Preserve the evaluator's coded positive class, counts and reasons for missing values."""
    values = dict(metrics["fairness"])
    di = values["di"]
    if di["value"] is not None and di["value"] > 0:
        values["log_di"] = {"value": math.log(di["value"]), "reason": None}
    else:
        values["log_di"] = {"value": None, "reason": di["reason"] or "Log-DI requires positive rates"}
    for prefix, block in (("", metrics["overall"]), ("group_0.", metrics["by_group"]["0"]),
                          ("group_1.", metrics["by_group"]["1"])):
        for k, v in block["counts"].items():
            values[prefix+k] = {"value": v, "reason": None}
        for k, v in {**block["rates"], **block["metrics"]}.items():
            values[prefix+k] = v
    if set(values) != set(ALL_ENDPOINTS):
        raise ValueError("Unexpected T2 test endpoint inventory")
    return values


def design():
    for dataset in DATASETS:
        for family in LEGACY_FAMILIES:
            for stage in HISTORICAL:
                for rung in LADDER:
                    yield dataset, family, rung, stage
            if dataset == "adult":
                yield dataset, family, "d18", "d18_baseline"


def index_records(records):
    indexed = {k: {} for k in design()}
    for row in records:
        key = tuple(row[k] for k in ("dataset", "family", "rung", "stage"))
        s = row["legacy_seed"]
        if key not in indexed or s not in SEEDS or s in indexed[key] or row["status"] != "success":
            raise ValueError(f"Unexpected, failed or duplicate assignment {key}, {s}")
        indexed[key][s] = row
    for key, runs in indexed.items():
        if runs.keys() != set(SEEDS):
            raise ValueError(f"Missing assignments for {key}")
    return indexed


def predecessor(key):
    dataset, family, rung, stage = key
    if rung == "d18":
        return dataset, family, "historical", "baseline"
    if rung != LADDER[0]:
        return dataset, family, LADDER[LADDER.index(rung)-1], stage
    return None


def check_pair(left, right):
    """Partition IDs also encode semantics. Compare actual ordered test identifiers."""
    for s in SEEDS:
        a, b = left[s], right[s]
        if (a["legacy_seed"] != s or b["legacy_seed"] != s
                or predecessor(tuple(a[k] for k in ("dataset", "family", "rung", "stage")))
                != tuple(b[k] for k in ("dataset", "family", "rung", "stage"))):
            raise ValueError("Mismatched T2 comparison")
        changed = a["rung"] == "joint_60_20_20_split"
        if (a["test_ids_sha256"] != b["test_ids_sha256"]) != changed:
            raise ValueError("Unexpected test ID change or reuse")
        if a["rung"] == "d18" and (a["comparator_binding_id"] != b["binding_id"]
                                   or a["partition_id"] != b["partition_id"]):
            raise ValueError("D18 matched to another baseline")
        if a["alias"] and a["run_id"] != b["run_id"]:
            raise ValueError("An alias changed the saved stage")
    return "index_only" if changed else "same_test_ids"


def _ordered(arm, key):
    return tuple((arm[s][key]["value"], arm[s][key]["reason"]) for s in SEEDS)


@lru_cache(maxsize=32768)
def _calculate(key, left, right):
    # The same five positions and exact values recur across shared fits and guard sources.
    arms = [{s: {key: {"value": v, "reason": r}} for s, (v, r) in zip(SEEDS, col, strict=True)}
            for col in (left, right) if col is not None]
    return seed_statistics._endpoint(key, SEEDS, SEEDS, arms)


def summary(key, left, right=None):
    result = _calculate(key, _ordered(left, key), None if right is None else _ordered(right, key))
    d = result["descriptives"]
    full, partial = result["interval"], result["valid_only_interval"]
    lo, hi = full or partial or (None, None)
    missing = result["undefined_reasons"]
    return {"endpoint": key, **{f"s{s-42}": v for s, v in result["block_values"].items()},
            **{k: v for k, v in d.items() if k != "range"},
            "minimum": d["range"][0] if d["range"] else None,
            "maximum": d["range"][1] if d["range"] else None,
            "left_mean_matched": result.get("left_mean_matched"),
            "right_mean_matched": result.get("right_mean_matched"),
            "valid_only": result["valid_only"], "valid_replicates": result["valid_replicates"],
            "undefined_replicates": result["undefined_replicates"],
            "interval_scope": "full" if full else "valid_only" if partial else "unavailable",
            "low_95": lo, "high_95": hi, "no_interval_reason": result.get("no_interval_reason"),
            "undefined_reasons": json.dumps(missing, sort_keys=True) if missing else None}


def _arm_counts(runs):
    # Count actual stage launches. An interrupted parent blocked its four children.
    retried = sum(r["recovered"] and r["stage"] == "adb" for r in runs.values())
    blocked = sum(r["recovered"] and r["stage"] != "adb" for r in runs.values())
    return {"planned": len(SEEDS), "attempted": len(runs) + retried,
            "infrastructure_failed": retried, "numerical_failed": 0,
            "initially_blocked": blocked, "unresolved": 0}


def _arm_info(key, runs, observed):
    dataset, family, rung, stage = key
    outcomes = {r["positive_outcome"] for r in runs.values()}
    if len(outcomes) != 1:
        raise ValueError("Mixed endpoint directions within one condition")
    cases = seed_statistics.di_rate_cases(observed)
    return {"dataset": dataset, "family": family, "rung": rung, "stage": stage,
            "positive_outcome": outcomes.pop(), "alias": runs[42]["alias"],
            **_arm_counts(runs),
            "distinct_scores": len({r["test_scores_sha256"] for r in runs.values()}),
            "distinct_decisions": len({r["test_labels_sha256"] for r in runs.values()}),
            **{k: v["count"] for k, v in cases.items()}}


def analyze(records):
    """Return system summaries, adjacent paired changes and the separate D18 branch."""
    runs = index_records(records)
    observed, info = {}, {}
    for key, arm in runs.items():
        observed[key] = {s: flatten(row["metrics"]) for s, row in arm.items()}
        info[key] = _arm_info(key, arm, observed[key])
    systems, changes, d18 = [], [], []
    for key, arm in runs.items():
        if key[1:] == ("RF", "historical", "baseline"):
            print(f"Computing {key[0]} intervals on five legacy indices", flush=True)
        left = observed[key]
        for endpoint in ALL_ENDPOINTS:
            systems.append({**info[key], **summary(endpoint, left)})
        prior = predecessor(key)
        if prior is None:
            continue
        alignment = check_pair(arm, runs[prior])
        pair = {**info[key], "right_rung": prior[2], "right_stage": prior[3],
                "right_positive_outcome": info[prior]["positive_outcome"], "alignment": alignment,
                **{"right_"+k: v for k, v in _arm_counts(runs[prior]).items()},
                "right_completed": len(runs[prior])}
        side = key[2] == "d18"
        for endpoint in ALL_ENDPOINTS if side else CHANGES:
            (d18 if side else changes).append({**pair, **summary(endpoint, left, observed[prior])})
    return systems, changes, d18
