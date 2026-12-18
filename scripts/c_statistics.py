"""Crossed Experiment C descriptives, exact balanced ANOVA and descriptive event counts."""
from fractions import Fraction
from statistics import mean, median, stdev

from scripts import reliability_events as events


SPLITS = tuple(range(2000, 2010))
SEEDS = tuple(range(1000, 1010))
RESIDUAL = "interaction plus remaining implementation variation"


def describe(values):
    """Observed spread only. A single valid observation has no sample SD."""
    valid = sorted(v for v in values if v is not None)
    n = len(valid)
    return {"count": n, "mean": float(mean(valid)) if n else None, "sample_sd": stdev(valid) if n > 1 else None,
            "median": float(median(valid)) if n else None,
            "min": float(valid[0]) if n else None, "max": float(valid[-1]) if n else None}


def components(grid):
    """Unreplicated two-way random intercepts using exact rational cell values.

    Subtract the residual mean square before dividing by the opposite factor's size.
    Keep negative method-of-moments estimates. Truncation is a separate display.
    """
    a, b = len(grid), len(grid[0]) if grid else 0
    if a < 2 or b < 2 or any(len(row) != b for row in grid):
        raise ValueError("Expected a complete rectangular design with at least two levels per factor")
    if any(not isinstance(v, Fraction) for row in grid for v in row):
        raise ValueError("Balanced components require every exact cell value")
    rows, columns = list(map(mean, grid)), list(map(mean, zip(*grid)))
    center = mean(rows)
    ss = {"split": b * sum((v - center) ** 2 for v in rows),
          "seed": a * sum((v - center) ** 2 for v in columns),
          "residual": sum((v - rows[i] - columns[j] + center) ** 2
                          for i, row in enumerate(grid) for j, v in enumerate(row))}
    if sum(ss.values()) != sum((v - center) ** 2 for row in grid for v in row):
        raise ValueError("Experiment C sums of squares do not reconcile")
    df = {"split": a - 1, "seed": b - 1, "residual": (a - 1) * (b - 1)}
    ms = {k: s / df[k] for k, s in ss.items()}
    residual = ms["residual"]
    raw = {"split": float((ms["split"] - residual) / b), "seed": float((ms["seed"] - residual) / a),
           "residual": float(residual)}
    return {"exploratory": True, "residual_label": RESIDUAL, "degrees_of_freedom": df,
            "sums_of_squares": {k: float(v) for k, v in ss.items()},
            "mean_squares": {k: float(v) for k, v in ms.items()},
            "raw": raw, "truncated": {k: max(0., v) for k, v in raw.items()}}


def endpoint(key, left, right=None):
    """Keep each unavailable cell at its planned coordinates and explain its absence."""
    grid, excluded = [], {}
    for split in SPLITS:
        row = []
        for seed in SEEDS:
            values, reasons = [], {}
            for side, arm in (("left", left), ("right", right)):
                if arm is None:
                    continue
                record = arm[split][seed]
                value = record if isinstance(record, str) else record[key]
                if isinstance(value, str) and value:
                    reasons[side] = value
                elif isinstance(value, Fraction):
                    values.append(value)
                else:
                    raise ValueError(f"Expected an exact {key} value or a reason at {split}/{seed}")
            if reasons:
                excluded.setdefault(split, {})[seed] = reasons
                row.append(None)
            else:
                row.append(values[0] if right is None else values[0] - values[1])
        grid.append(row)
    columns = list(zip(*grid))
    by_split, by_seed = list(map(describe, grid)), list(map(describe, columns))
    valid = sum(r["count"] for r in by_split)

    def mean_spread(lines):
        return describe(mean(v for v in line if v is not None) for line in lines if any(v is not None for v in line))

    return {"valid_cells": valid, "valid_only": bool(excluded), "excluded": excluded,
            "matrix": [[None if v is None else float(v) for v in line] for line in grid],
            "by_split": by_split, "by_seed": by_seed, "split_mean_spread": mean_spread(grid),
            "seed_mean_spread": mean_spread(columns),
            "within_split_sd_spread": describe(r["sample_sd"] for r in by_split),
            "cell_mean": float(mean(v for row in grid for v in row if v is not None)) if valid else None,
            "components": None if excluded else components(grid),
            "no_components_reason": "Incomplete split by seed matrix" if excluded else None}


def frequency(outcome):
    """Keep the whole crossed design descriptive, with event-specific exclusion reasons."""
    by_split = []
    for split in SPLITS:
        hits, excluded, eligible = [], {}, 0
        for seed in SEEDS:
            value, in_scope = outcome(split, seed)
            eligible += int(in_scope)
            if isinstance(value, str) and value:
                excluded[seed] = value
            elif type(value) is not bool or not in_scope:
                raise ValueError(f"Inconsistent event at {split}/{seed}")
            elif value:
                hits.append(seed)
        by_split.append({"split_seed": split, "numerator": len(hits), "eligible": eligible,
                         "evaluable": len(SEEDS) - len(excluded), "positive_seeds": hits, "excluded": excluded})
    counts = {k: sum(x[k] for x in by_split) for k in ("numerator", "eligible", "evaluable")}
    return {**counts, "valid_only": counts["evaluable"] < counts["eligible"], "by_split": by_split,
            "rate": counts["numerator"] / counts["evaluable"] if counts["evaluable"] else None}


def system_events(values):
    return {k: frequency(lambda s, m: (values[s][m] if isinstance(values[s][m], str) else values[s][m][k], True))
            for k in events.FLAGS}


def paired_events(left, right):
    return {k: frequency(lambda s, m: (events.compare(left[s][m], right[s][m], k), True))
            for k in ("joint_improvement", "recall_deterioration")}


def policy_events(choices, raw, fallback):
    def accepted(s, m):
        return choices[s][m]["selected_role"] == "candidate"

    def deterioration(s, m):
        if not accepted(s, m):
            return "Candidate not accepted (" + ", ".join(choices[s][m]["triggers"]) + ")", False
        return events.compare(raw[s][m], fallback[s][m], "deterioration"), True

    def failure(s, m):
        if accepted(s, m):
            return "Fallback not selected", False
        return choices[s][m]["fallback_status"] == "failed", True

    return {"acceptance": frequency(lambda s, m: (accepted(s, m), True)),
            "fallback": frequency(lambda s, m: (not accepted(s, m), True)),
            "deterioration": frequency(deterioration), "selected_fallback_failure": frequency(failure),
            "structural_support_rejection": all(i["gates"]["support"]["passed"] is False
                                                for group in choices.values() for i in group.values())}
