"""Prediction-seed reliability with conservative bounds from the frozen decision rules."""
from fractions import Fraction

import numpy as np

from scripts import reliability_events as events


BA, GAP = events.PERFORMANCE
JOINT, LOSS = "joint_improvement", "recall_deterioration"


def _distance(x, y):
    """Bounds on |x-y| when each rate is in a closed interval."""
    return max(0, x[0] - y[1], y[0] - x[1]), max(x[1] - y[0], y[1] - x[0])


def bounds(run, low, high):
    """Enclose all attainable rates. No independence across rows or between arms is assumed."""
    y, a = np.asarray(run.y_true), np.asarray(run.groups)
    low, high = np.asarray(low), np.asarray(high)
    if (not len(y) or not y.shape == low.shape == high.shape == a.shape or np.any(low > high)
            or not np.isin(low, [0, 1]).all() or not np.isin(high, [0, 1]).all()):
        raise ValueError("Invalid decision bounds")

    def rate(mask):
        n = int(mask.sum())
        if not n:
            return None
        return tuple(Fraction(int(labels[mask].sum()), n) for labels in (low, high))

    tpr, fpr = rate(y == 1), rate(y == 0)
    recall = [rate((y == 1) & (a == g)) for g in (0, 1)]
    false_positive = [rate((y == 0) & (a == g)) for g in (0, 1)]
    result = {"n": len(y), "favorable_counts": (int(low.sum()), int(high.sum())),
              "rows_with_uncertain_label": int(np.count_nonzero(low != high)),
              **dict(zip(events.RECALL, recall)), BA: None, GAP: None}
    if tpr and fpr:
        result[BA] = ((1 + tpr[0] - fpr[1]) / 2, (1 + tpr[1] - fpr[0]) / 2)
    if all(recall + false_positive):
        result[GAP] = tuple(map(max, zip(_distance(*recall), _distance(*false_positive))))
    return result


def evidence(b):
    """Retain exact bounds for checking structural decisions from the report."""
    if b is None:
        return None
    return {k: [str(v) for v in value] if value is not None and k in (*events.RECALL, BA, GAP) else value
            for k, value in b.items()}


def _flag(b, kind):
    if b is None:
        return None
    lo, hi = b["favorable_counts"]
    n = b["n"]
    if kind == "constant_predictions":
        if hi == 0 or lo == n:
            return True
        if lo > 0 and hi < n:
            return False
    elif kind == "near_constant_predictions":
        if hi * 50 < n or (n - lo) * 50 < n:
            return True
        if lo * 50 >= n and (n - hi) * 50 >= n:
            return False
    return None


def _comparison(x, y, kind):
    """Return True or False for proven outcomes, None when the bounds are inconclusive."""
    keys = events.RECALL if kind == LOSS else events.PERFORMANCE
    if x is None or y is None or any(x[k] is None or y[k] is None for k in keys):
        return None
    if kind == LOSS:
        if any(y[k][0] - x[k][1] > events.MARGIN for k in keys):
            return True
        if all(y[k][1] - x[k][0] <= events.MARGIN for k in keys):
            return False
    elif kind == JOINT:
        if x[GAP][0] >= y[GAP][1] or y[BA][0] - x[BA][1] > events.MARGIN:
            return False
        if x[GAP][1] < y[GAP][0] and y[BA][1] - x[BA][0] <= events.MARGIN:
            return True
    return None


def _event(values, proof, rule):
    if proof is None or all(isinstance(v, str) for v in values.values()):
        return events.event(values)
    if any(v is not proof for v in values.values() if not isinstance(v, str)):
        raise ValueError("Observed event contradicts frozen decision bounds")
    return events.event(values, f"Frozen {rule} bounds force {proof} for every prediction seed")


def system(items, evaluated, b):
    flags = {k: _event({s: v if isinstance(v, str) else v[k] for s, v in evaluated.items()},
                       _flag(b, k), "favorable count") for k in events.FLAGS}
    outcomes = {s: events.unavailable(i) if i["prediction_status"] == "blocked"
                else i["prediction_status"] == "failed" for s, i in items.items()}
    return {**flags, "prediction_failure": events.event(outcomes)}


def paired(left, right, x, y):
    if left.keys() != right.keys():
        raise ValueError("Mismatched prediction-seed assignments")
    results = {kind: _event({s: events.compare(left[s], right[s], kind) for s in left},
                            _comparison(x, y, kind), "group recall" if kind == LOSS else "BA and EO gap")
               for kind in (JOINT, LOSS)}
    events._explain_hits(results[LOSS], left, right, LOSS)
    return results
