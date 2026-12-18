"""Numerical checks for the claim register using only released aggregate tables."""
import csv
import json
from collections import Counter, defaultdict
from hashlib import sha256
from statistics import mean


DATASETS = ("adult", "compas", "german", "taiwan")
BA, GAP = "balanced_accuracy", "equalized_odds_gap"


def _rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def _report(tables, dataset, name):
    path, = tables.glob(f"{dataset}-a-{name}-*.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _comparisons(tables, dataset):
    items = _report(tables, dataset, "f1")["comparisons"]
    pairs = {(x["left"], x["right"]): x for x in items}
    if len(pairs) != len(items) or len(pairs) != 39:
        raise ValueError(f"{dataset}: expected 39 distinct F1 comparisons")
    return pairs


def _source(tables, comparison):
    # Follow the F1 index, not a wildcard that also finds the superseded German RF report.
    ref = comparison["source"]
    data = (tables / ref["file"]).read_bytes()
    if sha256(data).hexdigest() != ref["sha256"]:
        raise ValueError(f"{ref['file']}: checksum differs from F1")
    report = json.loads(data)
    if any(report[k] != comparison[k] for k in ("left", "right", "contrast")):
        raise ValueError(f"{ref['file']}: comparison differs from F1")
    return report


def _splits(row):
    return [float(row[f"s{i}"]) for i in range(10)]


def _percent(x):
    return round(x * 100, 2)


def reconstruction(tables):
    """Recover means from the five released values under both rounding conventions."""
    keys = ("dataset", "family", "stage", "endpoint")
    historical = {tuple(r[k] for k in keys): r for r in _rows(tables / "experiment-t2.tsv")
                  if r["rung"] == "historical"}
    counts = Counter()
    for r in _rows(tables / "experiment-t2-sources.tsv"):
        source = r["source"]
        if source == "paper" and r["stage"] == "smote" and r["status"] == "unavailable":
            counts["unmapped"] += 1
            continue
        cell = historical[tuple(r[k] for k in keys)]
        values = [float(cell[f"s{i}"]) for i in range(5)]
        estimate = round(mean(values), 4)
        if source == "fyp":
            rounded = round(sum(round(v, 4) for v in values) / 5, 4)
            counts["rounding_changes"] += rounded != estimate
            estimate = rounded
        match = estimate == float(r["source_value"])
        if estimate != float(r["reconstructed_at_precision"]) or (r["status"] == "match") != match:
            raise ValueError(f"Incorrect historical comparison for {source} {r['stage']} {r['endpoint']}")
        counts[source] += 1
        counts[source + "_matches"] += match
        if source == "fyp" and match:
            if r["stage"] in ("baseline", "reweighing"):
                counts["base_or_rw"] += 1
            elif r["dataset"] == "german":
                counts["german_adb_or_guard"] += 1
    return counts


def historical_accuracy(tables):
    rows = [r for r in _rows(tables / "experiment-t2-sources.tsv")
            if r["source"] == "paper" and r["dataset"] == "adult" and r["endpoint"] == "accuracy"]
    result = {}
    for stage in ("baseline", "adb", "historical_guard"):
        selected = [r for r in rows if r["stage"] == stage]
        if len(selected) != 4 or len({r["family"] for r in selected}) != 4:
            raise ValueError(f"Expected four historical {stage} families")
        rebuilt = [float(r["reconstructed_at_precision"]) for r in selected]
        target = [float(r["source_value"]) for r in selected]
        if stage == "baseline":
            diff = [x - y for x, y in zip(rebuilt, target)]
            result.update(min_delta=_percent(min(diff)), max_delta=_percent(max(diff)))
        else:
            value, = set(rebuilt)
            result[stage] = _percent(value)
            if stage == "adb":
                result.update(paper_min=_percent(min(target)), paper_max=_percent(max(target)))
    return result


def adult_accuracy(tables):
    pair = _comparisons(tables, "adult")["CEO(ADB)", "ADB"]
    systems = _source(tables, pair)["systems"]
    result = {}
    for name, label in (("ADB", "adb"), ("CEO(ADB)", "ceo_adb")):
        a = systems[name]["descriptives"]["accuracy"]
        if a["metric_valid"] != 30:
            raise ValueError(f"{name}: expected 30 valid Adult A accuracies")
        b, = (r for r in _rows(tables / "adult-b-endpoints.tsv")
              if r["contrast"] == "system" and r["left"] == name and r["endpoint"] == "accuracy")
        result["A_" + label] = _percent(a["mean_on_valid_runs"])
        result["B_" + label] = _percent(mean(_splits(b)))
    return result


def compas_recall(tables):
    rows = _report(tables, "compas", "reliability")["comparisons"]
    pair, = (r for r in rows if (r["left"], r["right"]) == ("RW-RF", "B-RF"))
    joint = pair["joint_improvement"]
    recall = pair["recall_deterioration"]
    triggers = recall["triggered_by_seed"]
    if set(map(int, triggers)) != set(recall["positive_seeds"]) or len(triggers) != recall["numerator"]:
        raise ValueError("COMPAS RF recall triggers disagree with seed counts")
    return dict(pairs=joint["evaluable"], joint=joint["numerator"], losses=len(triggers),
                reference_only=sum(v == ["group_1_recall"] for v in triggers.values()))


def reweighing_b(tables):
    counts = Counter()
    for ds in DATASETS:
        for row in _rows(tables / f"{ds}-b-endpoints.tsv"):
            if row["contrast"] == "C1" and row["endpoint"] in (BA, GAP):
                if row["endpoint"] == BA:
                    counts["ba_pairs"] += 1
                    counts["lower_ba"] += mean(_splits(row)) < 0
                else:
                    counts["gap_pairs"] += 1
                    counts["narrower"] += mean(_splits(row)) < 0
    return counts


def prediction_events(tables):
    events = defaultdict(dict)
    for r in _rows(tables / "experiment-p-differences.tsv"):
        key = r["dataset"], r["tag"]
        if r["prediction_seed"] in events[key]:
            raise ValueError(f"Duplicate prediction seed in {key}")
        events[key][r["prediction_seed"]] = r["joint_improvement"]
    outcomes = [set(v.values()) - {""} for v in events.values()]
    if any(len(v) != 30 for v in events.values()) or any(v - {"True", "False"} for v in outcomes):
        raise ValueError("Invalid prediction seed inventory or outcome")
    return dict(planned=len(events), evaluable=sum(bool(v) for v in outcomes),
                varied=sum(len(v) == 2 for v in outcomes))


def boosting(tables):
    counts = Counter()
    for ds in DATASETS:
        pairs = _comparisons(tables, ds)
        for family in ("XGBoost", "LightGBM"):
            comparison = pairs["RW-" + family, "B-" + family]
            for arm in _source(tables, comparison)["systems"].values():
                stability = arm["seed_stability"]
                counts["arms"] += 1
                counts["observed_constant"] += (stability["training_seeds_observed"] == 30 and
                                                stability["distinct_score_vectors"] == 1 and
                                                stability["distinct_decision_vectors"] == 1)
                counts["verified_invariant"] += stability["training_seed_insensitivity_verified"]
    return counts


def neural_a(tables):
    counts = Counter()
    for ds in DATASETS:
        values = _comparisons(tables, ds)["ADB", "NN"]["endpoints"]
        ba, gap = (values[k]["block_values"] for k in (BA, GAP))
        if len(ba) != 30 or ba.keys() != gap.keys():
            raise ValueError(f"{ds}: expected 30 paired ADB and NN blocks")
        lower, upper = values[GAP]["combined"]["interval"]
        counts["lower_ba"] += mean(ba.values()) < 0
        counts["gap_interval_below_zero"] += upper < 0
        if ds == "german":
            counts.update(german_gap=_percent(mean(gap.values())), low=_percent(lower), high=_percent(upper))
    return counts


def neural_b(tables):
    result = {}
    for ds in ("adult", "german"):
        rows = {r["endpoint"]: r for r in _rows(tables / f"{ds}-b-endpoints.tsv")
                if (r["contrast"], r["left"], r["right"]) == ("C2", "ADB", "NN")}
        ba, gap = _splits(rows[BA]), _splits(rows[GAP])
        result[ds + "_ba"] = _percent(mean(ba))
        result[ds + "_gap"] = _percent(mean(gap))
        if ds == "german":
            result["worse_both"] = sum(b < 0 and g > 0 for b, g in zip(ba, gap))
        else:
            result["gap_low"] = _percent(float(rows[GAP]["lower_95"]))
            result["gap_high"] = _percent(float(rows[GAP]["upper_95"]))
    return result


def postprocessors(tables):
    """Use matched C6 blocks for CEO vs TO. Their C5 denominators differ."""
    groups = defaultdict(dict)
    for r in _rows(tables / "experiment-t5-blocks.tsv"):
        if r["contrast"] not in ("C5", "C6") or not r["left"].startswith("CEO("):
            continue
        parent = r["left"][4:-1]
        expected = parent if r["contrast"] == "C5" else f"TO({parent})"
        if r["right"] != expected:
            raise ValueError(f"Unexpected {r['contrast']} comparator for {r['left']}")
        key = r["experiment"], r["contrast"], r["dataset"], r["left"]
        seed = r["training_seed"], r["split_seed"]
        if seed in groups[key]:
            raise ValueError(f"Duplicate T5 block {key} {seed}")
        groups[key][seed] = r

    counts = Counter()
    for (design, contrast, dataset, arm), blocks in groups.items():
        if len(blocks) != {"A": 30, "B": 10}[design]:
            raise ValueError(f"Incomplete {design} {contrast} block inventory for {dataset} {arm}")
        valid = [r for r in blocks.values() if r["matched"] == "True"]
        gap = mean(float(r[GAP]) for r in valid)
        counts[design + "_" + contrast] += 1
        if contrast == "C5":
            counts[design + "_lower_ba"] += mean(float(r[BA]) for r in valid) < 0
            counts[design + "_narrower"] += gap < 0
        else:
            counts[design + "_to_smaller"] += gap > 0
    return counts


def joint_events(tables):
    # The flags use exact confusion ratios. Rounded differences can cross the 2-point margin.
    fixed = {(r["dataset"], r["left"]) for r in _rows(tables / "experiment-t5.tsv")
             if r["experiment"] == "A" and r["contrast"] == "C5" and r["verified_fixed"] == "True"}
    counts = Counter()
    for r in _rows(tables / "experiment-t5-blocks.tsv"):
        if r["experiment"] != "A" or r["contrast"] != "C5" or r["matched"] != "True":
            continue
        method = r["left"].split("(")[0]
        suffix = "_fixed" if (r["dataset"], r["left"]) in fixed else "_variable"
        counts[method + suffix] += 1
        counts[method + suffix + "_joint"] += {"True": 1, "False": 0}[r["joint_improvement"]]
    return counts


def _guard_counts(pairs, selections, threshold):
    """For a rejection, guard minus candidate equals fallback minus candidate."""
    name = f"Guard[{threshold}]"
    counts = Counter()
    for seed, choice in selections[name].items():
        accepted = {"candidate": True, "fallback": False}[choice["selected_role"]]
        comparator = "RW-RF" if accepted else "CEO(ADB)"
        metrics = pairs[name, comparator]["endpoints"]
        ba, gap = (metrics[k]["direction"][seed] for k in (BA, GAP))
        if ba is None or gap is None:
            if accepted or choice["candidate_status"] != "failed":
                raise ValueError(f"Unexpected missing guard comparison at {seed}")
            counts["missing"] += 1
            continue
        counts["evaluated"] += 1
        if accepted:
            counts["accepted"] += 1
            counts["wider"] += gap > 0
            counts["both"] += ba < 0 and gap > 0
            counts["worse"] += ba < 0 or gap > 0
        else:
            counts["rejected_worse"] += ba > 0 or gap < 0
            counts["worse"] += ba > 0 or gap < 0
    return counts


def guards(tables):
    result = Counter()
    for ds in DATASETS:
        pairs = _comparisons(tables, ds)
        selections = _report(tables, ds, "reliability")["inputs"]
        for a, b in ((0, 25), (50, 100)):
            roles = [{seed: item["selected_role"] for seed, item in selections[f"Guard[{t}]"].items()}
                     for t in (a, b)]
            counts = _guard_counts(pairs, selections, a)
            if len(roles[0]) != 30 or roles[0] != roles[1] or counts != _guard_counts(pairs, selections, b):
                raise ValueError(f"{ds}: threshold {a} and {b} decisions differ")
            result.update({f"t{a}_{k}": v for k, v in counts.items()})
    return result


def _endpoint_groups(path, dataset):
    groups = defaultdict(set)
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t")
        # Every column before 'endpoint' identifies the system or contrast.
        end = next(rows, []).index("endpoint")
        for row in rows:
            key = tuple(row[:end])
            if len(row) <= end or row[0] != dataset or row[end] in groups[key]:
                raise ValueError(f"{path.name}: wrong dataset, malformed row or duplicate endpoint for {key}")
            groups[key].add(row[end])
    return groups


def endpoint_coverage(tables):
    """Check every endpoint name per group, including the registered D exception."""
    counts = Counter()
    full = None
    for ds in DATASETS:
        for comparison in _comparisons(tables, ds).values():
            fields = set(_source(tables, comparison)["matched_endpoints"])
            if full is None:
                full = fields
            if len(fields) != 80 or fields != full or "log_di" not in fields:
                raise ValueError(f"{ds}: inconsistent A endpoints for {comparison['tag']}")
            counts["A"] += 1
        for experiment in ("b", "d", "f", "p"):
            path = tables / f"{ds}-{experiment}-endpoints.tsv"
            groups = _endpoint_groups(path, ds)
            if experiment == "f":
                observed = {(k[3], k[4]) for k in groups if k[1] == "system" and k[4]}
                expected = {(e, w) for e in ("50", "150") for w in ("0.01", "0.1", "0.5", "1.0")}
                if observed != expected:
                    raise ValueError(f"{path.name}: unexpected F grid")
            for key, fields in groups.items():
                did = experiment == "d" and key[1] == "did"
                if fields != ({BA, GAP} if did else full):
                    raise ValueError(f"{path.name}: incorrect endpoint set for {key}")
                counts["D_did" if did else experiment.upper()] += 1
    return counts


CHECKS = {fn.__name__: fn for fn in (
    reconstruction, historical_accuracy, adult_accuracy, reweighing_b, compas_recall, prediction_events,
    boosting, neural_a, neural_b, postprocessors, joint_events, guards, endpoint_coverage,
)}
