"""Recalculate A and B test summaries from released per-run scores without fitting models."""
import argparse
import csv
from hashlib import sha256
import json
from math import isclose
from statistics import mean

from research.registry import CORE, DATASETS, PARENTS
from scripts import claim_evidence, run_results
from scripts.run_results import METRICS, ROOT, require

TABLES = ROOT / "paper/tables"
SEEDS = tuple(range(1000, 1030))
SPLITS = tuple(range(2000, 2010))
SYSTEMS = set(PARENTS) | {f"{method}({parent})" for parent in CORE for method in ("CEO", "TO")}
CONTRASTS = {"C1", "C2", "C3", "C4", "C5", "C6"}


def _close(actual, expected, label):
    if expected is None:
        require(actual is None, f"{label}: expected a missing value")
    else:
        require(type(actual) in (int, float) and isclose(actual, expected, abs_tol=1e-12, rel_tol=0),
                f"{label}: {actual} differs from {expected}")


def _report(stem):
    path, = TABLES.glob(f"{stem}-*.json")
    data = path.read_bytes()
    require(path.stem == f"{stem}-{sha256(data).hexdigest()[:16]}", f"Report changed: {path.name}")
    return json.loads(data)


def _pairs(report):
    pairs = {}
    for item in report["comparisons"]:
        if item["contrast"] in CONTRASTS:
            pair = item["left"], item["right"]
            require(pair not in pairs, f"Duplicate comparison {pair}")
            pairs[pair] = item
    require(len(pairs) == 31 and {arm for pair in pairs for arm in pair} == SYSTEMS,
            "Expected all 31 non-policy comparisons across 28 systems")
    return pairs


class Scores:
    """Join on recorded IDs. Several different CEO rules share the same display label."""

    def __init__(self, rows):
        self.runs = {}
        for row in rows:
            require(row["run_id"] not in self.runs, "Duplicate run ID")
            self.runs[row["run_id"]] = row
        self.assignments = {}

    def match(self, receipt, experiment, dataset, system, split, seed):
        key = dataset, system, split, seed
        require((receipt["system"], receipt["training_seed"], receipt.get("split_seed", 2000)) ==
                (system, seed, split), f"Wrong report assignment for {key}")
        fit = self.runs[receipt["fit_run_id"]]
        pred = self.runs[receipt["prediction_run_id"]]
        kind = "postprocess_fit" if system.startswith(("CEO(", "TO(")) else "fit"
        for row, prefix, stage in ((fit, "fit", kind), (pred, "prediction", "prediction")):
            require(row["node_id"] == receipt[f"{prefix}_node_id"] and row["stage"] == stage
                    and experiment in row["experiments"].split(",") and row["repeat_id"] == "0"
                    and (row["dataset"], row["system"], int(row["split_seed"]), int(row["training_seed"])) == key,
                    f"Wrong run identity for {experiment} {key}")
        require(pred["prediction_seed"] == "3000", f"Wrong prediction seed for {key}")
        ids = fit["run_id"], pred["run_id"]
        require(self.assignments.setdefault(key, ids) == ids, f"Conflicting runs for {key}")
        status = receipt["fit_status"], receipt["prediction_status"]
        if status == ("failed", "blocked"):
            require(fit["status"] == "numerical" and pred["status"] == "blocked"
                    and pred["failed_parent_id"] == fit["run_id"]
                    and fit["evidence_sha256"] == receipt["fit_failure_sha256"]
                    and pred["evidence_sha256"] == receipt["failure_sha256"]
                    and not any(pred["test_" + metric] for metric in METRICS),
                    f"Invalid blocked prediction for {key}")
            return None
        require(status == ("success", "completed") and fit["status"] == pred["status"] == "success",
                f"Unexpected outcome for {key}")
        return {metric: float(pred["test_" + metric]) for metric in METRICS}


def _differences(left, right):
    return {seed: {m: values[m] - right[seed][m] for m in METRICS}
            for seed, values in left.items() if values is not None and right[seed] is not None}


def _averages(rows):
    return {m: mean(r[m] for r in rows.values()) for m in METRICS}


def _experiment_a(scores, dataset, pairs):
    means = {}
    for pair, item in pairs.items():
        ref = item["source"]
        report = run_results.read(TABLES / ref["file"], ref["sha256"])
        require((report["left"], report["right"]) == pair and report["dataset"] == dataset
                and report["experiment"] == "A" and report["contrast"] == item["contrast"]
                and report["prediction_seed"] == 3000, f"Unexpected A source for {dataset} {pair}")
        account = report["accounting"]
        cells = {name: {} for name in pair}
        for receipt in account["inputs"]:
            name, seed = receipt["system"], receipt["training_seed"]
            require(name in cells and seed not in cells[name], f"Duplicate or unexpected A input {name} {seed}")
            cells[name][seed] = scores.match(receipt, "A", dataset, name, 2000, seed)
        for name, runs in cells.items():
            require(runs.keys() == set(SEEDS), f"Incomplete A series for {dataset} {name}")
            valid = {seed: r for seed, r in runs.items() if r is not None}
            current = _averages(valid)
            require(means.setdefault(name, current) == current, f"Inconsistent A means for {name}")
            for metric, value in current.items():
                desc = report["systems"][name]["descriptives"][metric]
                require(desc["metric_valid"] == desc["completed"] == len(valid), f"Wrong A count for {name}")
                _close(desc["mean_on_valid_runs"], value, f"A {dataset} {name} {metric}")
        effects = _differences(cells[pair[0]], cells[pair[1]])
        require(sorted(effects) == account["paired_seeds"] == item["paired_seeds"]
                and sorted(set(SEEDS) - effects.keys()) == account["excluded_seeds"],
                f"Wrong A pairing for {dataset} {pair}")
        for metric, value in _averages(effects).items():
            endpoint = report["matched_endpoints"][metric]
            require(endpoint["metric_valid_pairs"] == endpoint["matched_pairs"] == len(effects),
                    f"Wrong A matched count for {pair}")
            _close(endpoint["estimate"], value, f"A {dataset} {pair} {metric}")
    return means


def _split_summary(report, rows, label):
    completed = report.get("completed_splits", report.get("paired_splits"))
    require(completed == sorted(rows) and set(map(int, report["excluded"])) == set(SPLITS) - rows.keys(),
            f"Wrong B splits for {label}")
    means = _averages(rows)
    for metric, value in means.items():
        endpoint = report["endpoints"][metric]
        desc = endpoint["descriptives"]
        require(desc["metric_valid"] == desc["completed"] == len(rows), f"Wrong B count for {label}")
        _close(endpoint["estimate"], value, f"B {label} {metric} estimate")
        _close(desc["mean"], value, f"B {label} {metric} mean")
        blocks = endpoint["block_values"]
        require(blocks.keys() == set(map(str, SPLITS)), f"Wrong B split inventory for {label}")
        for seed in SPLITS:
            expected = rows[seed][metric] if seed in rows else None
            _close(blocks[str(seed)], expected, f"B {label} {metric} split {seed}")
    return means


def _experiment_b(scores, dataset, report, pairs):
    cells, means = {}, {}
    for name in sorted(SYSTEMS):
        receipts = report["inputs"][name]
        require(receipts.keys() == set(map(str, SPLITS)), f"Incomplete B series for {dataset} {name}")
        runs = {s: scores.match(receipts[str(s)], "B", dataset, name, s, 1000) for s in SPLITS}
        cells[name] = runs
        valid = {s: row for s, row in runs.items() if row is not None}
        means[name] = _split_summary(report["systems"][name], valid, f"{dataset} {name}")
    for (left, right), item in pairs.items():
        effects = _differences(cells[left], cells[right])
        _split_summary(item, effects, f"{dataset} {left} vs {right}")
    return means


def _adult_claims(adult):
    """Compare the two controlled means separately with the cited paper's Adult ADB range."""
    source = _report("t2-evidence")["files"]["sources"]
    path = TABLES / "experiment-t2-sources.tsv"
    require(sha256(path.read_bytes()).hexdigest() == source["sha256"], "Table II source file changed")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream, delimiter="\t") if r["dataset"] == "adult"
                and r["source"] == "paper" and r["endpoint"] == "accuracy" and r["stage"] == "adb"]
    require(len(rows) == len({r["family"] for r in rows}) == 4, "Missing Adult paper comparator")
    paper = [float(row["source_value"]) for row in rows]
    values = {f"{label}_{key}": round(means[name]["accuracy"] * 100, 2)
              for label, means in adult.items() for name, key in (("ADB", "adb"), ("CEO(ADB)", "ceo_adb"))}
    bounds = {"paper_min": round(min(paper) * 100, 2), "paper_max": round(max(paper) * 100, 2)}
    claims = {r["claim_id"]: r["evidence"] for r in claim_evidence.load()}
    for claim, expected in (("RQ1-09", values), ("RQ1-03", bounds)):
        registered = dict(term.split("=") for term in claims[claim].split(" ", 1)[1].split(";"))
        require(all(float(registered[k]) == x for k, x in expected.items()), f"Adult claim {claim} changed")
    require(all(means["ADB"]["accuracy"] < min(paper) for means in adult.values()),
            "Controlled Adult ADB means no longer fall below the reported range")
    return {**values, **bounds}


def verify():
    scores = Scores(run_results.verified_rows("controlled"))
    adult = {}
    for dataset in DATASETS:
        index, report = _report(dataset + "-a-f1"), _report(dataset + "-b")
        a, b = _pairs(index), _pairs(report)
        require(index["dataset"] == report["dataset"] == dataset and index["experiment"] == "A"
                and report["experiment"] == "B" and index["manifest_id"] == report["manifest_id"]
                and a.keys() == b.keys() and all(a[k]["contrast"] == b[k]["contrast"] for k in a),
                f"A/B comparison mismatch for {dataset}")
        results = {"A": _experiment_a(scores, dataset, a), "B": _experiment_b(scores, dataset, report, b)}
        if dataset == "adult":
            adult = results
    unique = {pred for fit, pred in scores.assignments.values()}
    require(len(unique) == len(scores.assignments) == len(SYSTEMS) * len(DATASETS) * (len(SEEDS) + len(SPLITS) - 1),
            "Missing or reused prediction outside the shared A/B cell")
    return {"predictions": len(unique), "blocked": sum(scores.runs[k]["status"] == "blocked" for k in unique),
            "adult_percent": _adult_claims(adult)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    try:
        result = verify()
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"Run calculation check failed: {exc}\n")
    print("Checked five test metrics for 28 systems and 31 paired comparisons in A and B on four datasets.")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
