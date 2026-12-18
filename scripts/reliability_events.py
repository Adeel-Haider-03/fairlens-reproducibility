"""Seed-level reliability events from the protocol-v1 evaluator (§§7–8)."""
from fractions import Fraction

from research.evaluation import evaluate_predictions
from scripts.paired_statistics import wilson_interval


MARGIN = Fraction(2, 100)
PERFORMANCE = ("balanced_accuracy", "equalized_odds_gap")
RECALL = ("group_0_recall", "group_1_recall")
FLAGS = ("constant_predictions", "near_constant_predictions")


def event(outcomes, structural_reason=None, *, outside_population=()):
    """One boolean or explicit exclusion reason per planned seed, including skipped trials."""
    hits, excluded = [], {}
    for seed, value in sorted(outcomes.items()):
        if value is True:
            hits.append(seed)
        elif value is not False:
            if not isinstance(value, str) or not value:
                raise ValueError(f"Missing exclusion reason at seed {seed}")
            excluded[seed] = value
    skipped = set(outside_population)
    if not skipped <= excluded.keys():
        raise ValueError("An out-of-population seed was included in the event count")
    n = len(outcomes) - len(excluded)
    k = len(hits)
    if structural_reason and k not in (0, n):
        raise ValueError("A structurally fixed event varied across seeds")
    return {"numerator": k, "evaluable": n, "positive_seeds": hits, "excluded": excluded,
            "rate": k / n if n else None, "eligible": len(outcomes) - len(skipped),
            "valid_only": n < len(outcomes) - len(skipped),
            "structural_reason": structural_reason,
            "single_value": bool(k) if n and structural_reason else None,
            "independent_seed_trials": None if structural_reason else n,
            "wilson95": wilson_interval(k, n) if n and not structural_reason else None}


def _ratio(block, numerator, denominator):
    counts = block["counts"]
    return Fraction(counts[numerator], counts[denominator]) if counts[denominator] else None


def evaluate_run(run):
    """Use the registered definitions and counts. Compare exact ratios at strict ties and 2 pp."""
    result = evaluate_predictions(run.y_true, run.decisions, run.groups)
    overall = result["overall"]
    groups = [result["by_group"][g] for g in ("0", "1")]
    recall = [_ratio(g, "true_positive", "actual_favorable") for g in groups]
    fpr = [_ratio(g, "false_positive", "actual_adverse") for g in groups]
    tpr = _ratio(overall, "true_positive", "actual_favorable")
    tnr = _ratio(overall, "true_negative", "actual_adverse")
    ba = (tpr + tnr) / 2 if None not in (tpr, tnr) else None
    gap = max(abs(a - b) for a, b in (recall, fpr)) if None not in recall + fpr else None
    outputs = (*PERFORMANCE, *RECALL)
    registered = [overall["metrics"]["balanced_accuracy"], result["fairness"]["equalized_odds_gap"],
                  *(g["metrics"]["recall"] for g in groups)]
    values = {flag: result["diagnostics"][flag] for flag in FLAGS}
    for name, exact, record in zip(outputs, (ba, gap, *recall), registered, strict=True):
        observed = record["value"]
        if (exact is None) != (observed is None) or (exact is not None and abs(float(exact) - observed) > 1e-15):
            raise ValueError(f"Confusion counts disagree with registered {name}")
        values[name] = exact if exact is not None else record["reason"]
    return values


def unavailable(item):
    """Identify a failed attempt without treating a blocked request as an independent failure."""
    root = item.get("root_failure", {})
    status = item["prediction_status"]
    cause = root.get("run_id", item["prediction_run_id"])
    return f"{item['system']} prediction {status} ({root.get('stage', 'attempt')} {cause})"


def _components(left, right, kind):
    """Retain which part of an either/or event fired. Components can overlap."""
    if kind == "recall_deterioration":
        return {key: right[key] - left[key] > MARGIN for key in RECALL}
    ba, gap = PERFORMANCE
    return {"lower_balanced_accuracy": left[ba] < right[ba], "higher_equalized_odds_gap": left[gap] > right[gap]}


def compare(left, right, kind):
    """Each argument is an evaluated run or the reason the prediction is absent."""
    if kind not in ("joint_improvement", "recall_deterioration", "deterioration"):
        raise ValueError(f"Unknown event {kind}")
    required = RECALL if kind == "recall_deterioration" else PERFORMANCE
    missing = []
    for side, run in (("left", left), ("right", right)):
        if isinstance(run, str):
            missing.append(run)
        else:
            missing.extend(f"{side} {key} ({run[key]})" for key in required if isinstance(run[key], str))
    if missing:
        return " / ".join(missing)
    if kind == "joint_improvement":
        ba, gap = PERFORMANCE
        return left[gap] < right[gap] and right[ba] - left[ba] <= MARGIN
    return any(_components(left, right, kind).values())


def _explain_hits(result, left, right, kind):
    result["triggered_by_seed"] = {
        s: [k for k, v in _components(left[s], right[s], kind).items() if v] for s in result["positive_seeds"]}


def system_events(receipts, values, stability, *, policy=False):
    """Marginal events use the arm's own completed runs, even when a comparator failed."""
    fixed = "Verified training-seed-invariant path at p0" if stability["training_seed_insensitivity_verified"] else None
    flags = {key: event({s: row if isinstance(row, str) else row[key] for s, row in values.items()}, fixed)
             for key in FLAGS}
    fit, prediction = None, None
    if not policy:
        fit = event({s: unavailable(i) if i.get("fit_failure_class") == "dependency" else i["fit_status"] == "failed"
                     for s, i in receipts.items()}, fixed)
        prediction = event({s: unavailable(i) if i["prediction_status"] == "blocked" else i["prediction_status"] == "failed"
                            for s, i in receipts.items()}, fixed)
    return {"seed_stability": stability, "completed": sum(i["prediction_status"] == "completed" for i in receipts.values()),
            "blocked": sum(i["prediction_status"] == "blocked" for i in receipts.values()),
            "fit_failure": fit, "prediction_failure": prediction, **flags}


def paired_events(left, right, structural_reason=None):
    if left.keys() != right.keys():
        raise ValueError("Expected both arms to account for every planned seed")
    results = {kind: event({s: compare(left[s], right[s], kind) for s in left}, structural_reason)
               for kind in ("joint_improvement", "recall_deterioration")}
    _explain_hits(results["recall_deterioration"], left, right, "recall_deterioration")
    return results


def guard_events(policy, receipts, candidate, fallback):
    """Selection is over decisions. Test deterioration conditions on acceptance and both outcomes."""
    forced = policy["structural_support_rejection"]
    reason = "Support below the validation minimum on this split" if forced else None
    accepted, deterioration, failures = {}, {}, {}
    for s, item in receipts.items():
        take = item["selected_role"] == "candidate"
        if item["selected_role"] not in ("candidate", "fallback") or (take and forced):
            raise ValueError(f"Inconsistent guard selection at seed {s}")
        accepted[s] = take
        if take:
            deterioration[s] = compare(candidate[s], fallback[s], "deterioration")
            failures[s] = "Fallback not selected"
        else:
            deterioration[s] = "Candidate not accepted (" + ", ".join(item["triggers"]) + ")"
            failures[s] = item["fallback_status"] == "failed"
    result = {"threshold": policy["threshold"], "structural_support_rejection": forced,
              "acceptance": event(accepted, reason), "fallback": event({s: not v for s, v in accepted.items()}, reason),
              "deterioration": event(deterioration, outside_population=[s for s in accepted if not accepted[s]]),
              "selected_fallback_failure": event(failures, outside_population=[s for s in accepted if accepted[s]])}
    _explain_hits(result["deterioration"], candidate, fallback, "deterioration")
    if (len(receipts) != policy["decisions"] or result["acceptance"]["numerator"] != policy["candidate_selected"]
            or result["fallback"]["numerator"] != policy["fallback_selected"]
            or result["selected_fallback_failure"]["numerator"] != policy["selected_failures"]):
        raise ValueError("Guard events disagree with replayed policy accounting")
    return result
