"""Fixed-test summaries for registered seed experiments, with explicit metric and run exclusions."""
from functools import lru_cache
from math import isclose
from statistics import mean, stdev

import numpy as np

from scripts import paired_statistics as stats
from scripts.bootstrap_metrics import ALL_ENDPOINTS


@lru_cache(maxsize=2048)
def _bootstrap(left, right, log_di):
    # Draws depend on the exact ordered seed IDs, values, pairing and DI rule.
    if right is None:
        return stats.bootstrap_scalar_runs(dict(left), pairing="single", log_di=log_di)
    return stats.bootstrap_scalar_runs(dict(left), dict(right), pairing="matched", log_di=log_di)


def _endpoint(key, seeds, shared, arms):
    values = dict.fromkeys(seeds)
    reasons = {}
    columns = [[] for _ in arms]
    for seed in shared:
        records = [arm[seed][key] for arm in arms]
        row = [record["value"] for record in records]
        for col, v in zip(columns, row):
            col.append((seed, v))
        if None in row:
            reasons[seed] = [record["reason"] for record in records]
        else:
            values[seed] = row[0] if len(arms) == 1 else row[0] - row[1]
    valid = [v for v in values.values() if v is not None]
    n = len(valid)
    low, median, high = np.quantile(valid, [.025, .5, .975], method="linear").tolist() if n else [None] * 3
    desc = {"completed": len(shared), "metric_valid": n, "completed_metric_undefined": len(reasons),
            "mean": mean(valid) if n else None, "sample_sd": stdev(valid) if n > 1 else None,
            "median": median, "quantile_0.025": low, "quantile_0.975": high,
            "range": [min(valid), max(valid)] if n else None}
    result = {"descriptives": desc, "block_values": values, "undefined_reasons": reasons,
              "valid_only": n < len(seeds)}
    if len(arms) == 2:
        for field, col in zip(("left_mean_matched", "right_mean_matched"), columns):
            result[field] = mean(v for s, v in col if s not in reasons) if n else None
    if len(shared) < 2:
        reason = "No completed seeds" if not shared else "One completed seed"
        return {**result, "estimate": desc["mean"], "interval": None, "valid_only_interval": None,
                "valid_replicates": 0, "undefined_replicates": 0, "no_interval_reason": reason}
    summary = _bootstrap(tuple(columns[0]), tuple(columns[1]) if len(arms) == 2 else None, key == "log_di")
    if ((summary["estimate"] is None) != bool(reasons) or
            (not reasons and not isclose(summary["estimate"], desc["mean"], abs_tol=1e-12, rel_tol=1e-14))):
        raise ValueError(f"Seed bootstrap differs from observed {key} mean")
    for k in ("estimate", "interval", "valid_only_interval", "valid_replicates", "undefined_replicates"):
        result[k] = summary[k]
    if n < 2:
        result.update(interval=None, valid_only_interval=None,
                      no_interval_reason="No metric-valid seeds" if not n else "One metric-valid seed")
    elif key == "log_di" and reasons:
        result["no_interval_reason"] = "Log-DI requires positive group rates on all completed seeds"
    elif not result["valid_replicates"]:
        result["no_interval_reason"] = "No metric-valid draws"
    return result


def endpoints(seeds, left, right=None):
    """Keep every planned position. Bootstrap completed seeds, including any undefined metrics."""
    arms = [left] if right is None else [left, right]
    if (not seeds or tuple(sorted(set(seeds))) != tuple(seeds)
            or any(not arm.keys() <= set(seeds) for arm in arms)):
        raise ValueError("Expect distinct ordered seed assignments from the planned design")
    shared = sorted(set.intersection(*(set(arm) for arm in arms)))
    return {key: _endpoint(key, seeds, shared, arms) for key in ALL_ENDPOINTS}


def di_rate_cases(values):
    cases = {k: [] for k in ("missing_group", "zero_over_positive", "positive_over_zero", "zero_over_zero")}
    for seed, endpoints in sorted(values.items()):
        a, b = (endpoints[f"group_{g}.selection_rate"]["value"] for g in (0, 1))
        if a is None or b is None:
            cases["missing_group"].append(seed)
        elif a == b == 0:
            cases["zero_over_zero"].append(seed)
        elif a == 0:
            cases["zero_over_positive"].append(seed)
        elif b == 0:
            cases["positive_over_zero"].append(seed)
    return {k: {"count": len(v), "seeds": v} for k, v in cases.items()}
