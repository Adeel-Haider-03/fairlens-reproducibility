"""Account for verified Track L and D18 attempts without reading comparative outcomes."""
from collections import defaultdict
import math


def _requests(tasks):
    # Count bound nodes once. The non-German age aliases are memberships only.
    main = [t for t in tasks if t["rung"] != "d18"]
    d18 = len(tasks) - len(main)
    return {
        "tasks": len(tasks),
        "predictor_requests": 3 * len(main) + d18,
        "raw_ceo_requests": 3 * len(main),
        "raw_only_below_support": 3 * sum(not t["guard_support_eligible"] for t in main),
    }


def _observations(measurements, nodes):
    seen = {}
    for record in measurements:
        node = record["node_id"]
        if node not in nodes or node in seen:
            raise ValueError(f"Unknown or duplicate historical measurement: {node}")
        seconds, size = record["wall_seconds"], record["payload_bytes"]
        peak = record.get("peak_bytes")
        if (type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds <= 0
                or type(size) is not int or size <= 0
                or peak is not None and (type(peak) is not int or peak <= 0)
                or type(record.get("success", True)) is not bool):
            raise ValueError(f"Invalid historical measurement: {node}")
        seen[node] = record
    return seen


def cost_report(tasks, measurements):
    """Use one original execution record per terminal task, including retained failures.

    The caller verifies task bindings and the attempts. Omit success only for
    complete paths. A resume must pass original costs, never replay durations.
    """
    nodes, groups = {}, defaultdict(list)
    for task in tasks:
        node = task["node_id"]
        if node in nodes:
            raise ValueError(f"Duplicate historical task: {node}")
        nodes[node] = task
        groups[task["dataset"], task["family"], task["rung"]].append(task)
    observed = _observations(measurements, nodes)
    peaks = [r["peak_bytes"] for r in observed.values() if r.get("peak_bytes") is not None]
    measured = {
        **_requests([nodes[n] for n in observed]),
        "unsuccessful_tasks": sum(not r.get("success", True) for r in observed.values()),
        "wall_seconds": math.fsum(r["wall_seconds"] for r in observed.values()),
        "payload_bytes": sum(r["payload_bytes"] for r in observed.values()),
        "peak_samples": len(peaks),
        "max_peak_bytes": max(peaks, default=None),
    }

    priced, unpriced, strata = [], [], []
    for (dataset, family, rung), group in sorted(groups.items()):
        remaining = [t for t in group if t["node_id"] not in observed]
        seen = [t for t in group if t["node_id"] in observed]
        good = [t for t in seen if observed[t["node_id"]].get("success", True)]
        if not good:
            unpriced.extend(remaining)
            continue
        priced.extend(remaining)
        strata.append({
            "dataset": dataset, "family": family, "rung": rung,
            "successful_seeds": sorted(t["legacy_seed"] for t in good),
            "projected_tasks": len(remaining),
            "unit_wall_seconds": max(observed[t["node_id"]]["wall_seconds"] for t in good),
            "unit_payload_bytes": max(observed[t["node_id"]]["payload_bytes"] for t in good),
        })
    projected = _requests(priced)
    projected["wall_seconds"] = math.fsum(s["unit_wall_seconds"] * s["projected_tasks"] for s in strata)
    projected["payload_bytes"] = sum(s["unit_payload_bytes"] * s["projected_tasks"] for s in strata)
    return {
        "registered": _requests(nodes.values()),
        "measured": measured,
        "projected_remaining": projected,
        "unpriced_remaining": _requests(unpriced),
        "strata": strata,
        "assumptions": [
            "Request counts describe the bound graph. Raw CEO execution requires a usable ADB parent.",
            "Each remaining priced task uses the largest successful wall time and payload size separately "
            "across measured seeds of its dataset, family and rung. Future costs can exceed either maximum.",
            "The projection covers priced tasks only. Groups without a successful observation stay unpriced. "
            "Earlier pilots with different timing and payload scopes are excluded.",
            "Serial task times and logical payload bytes exclude shared launch checks, replay, interruptions, "
            "retries, filesystem overhead and later analysis. Memory peaks describe measured runs only.",
        ],
    }
