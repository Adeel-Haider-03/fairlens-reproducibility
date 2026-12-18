"""Experiment A. Group Brier scores and reference reliability diagrams for CEO's six input models."""
import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import re
from statistics import mean, stdev

from research.run import configure_cpu

if __name__ == "__main__":
    configure_cpu(1)

import numpy as np

from research.evaluation import evaluate_predictions
from research.registry import CORE
from scripts import c_inputs, c5_predictions, calibration_inputs, experiment_b, reproduce
from scripts.paired_statistics import bootstrap_scalar_runs
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


DATASETS = tuple(reproduce.DATASET_NAMES)
PARTS, SEEDS = calibration_inputs.PARTS, calibration_inputs.SEEDS
GROUPS = ("0", "1")
EDGES = tuple(j / 10 for j in range(11))


def _content(data):
    return (json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()


def _registration():
    ledger, reg = verified_ledger(FROZEN, require_frozen=True)
    paths = ["scripts/" + m + ".py" for m in ("calibration_a", "calibration_inputs", "p_predictions",
                                             "f_predictions", "d_predictions", "c_inputs", "c_statistics")]
    paths += ["research/preprocessing.py", "research/methods/neural.py", "research/methods/base.py",
              "research/artifacts.py", "research/campaign_stages.py"]
    code = {**experiment_b._code(), **{p: sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}}
    return {"experiment": "A", "analysis": "CEO parent calibration", "report_version": 1,
            "analysis_version": reg["plan"]["version"], "analysis_snapshot": reg["snapshot"],
            "manifest_id": reg["manifest_id"], "gates_sha256": sha256(_content(ledger)).hexdigest(),
            "report_code_sha256": code, "split": "s0", "split_seed": 2000, "training_seeds": list(SEEDS),
            "prediction_seed": 3000, "encoding": "onehot", "include_protected": True,
            "score_semantics": "outcome_probability", "favorable_label": 1, "reference_group": 1,
            "binning": {"training_seed": 1000, "edges": list(EDGES), "closed": "left, final bin includes one",
                        "empty": "Zero rows and favorable count, undefined means, no plotted point",
                        "choice": "Ten bins registered. Equal widths and edge convention chosen for reporting."},
            "bootstrap": {"pairing": "single", "replicates": 10000, "seed": 4000, "rng": "NumPy PCG64",
                          "confidence_level": .95, "interval_method": "pointwise percentile, linear interpolation",
                          "resampling_unit": "parent run ordered by prediction run ID, as in A C5",
                          "conditioning": "Fixed validation or test rows at s0 and prediction seed 3000",
                          "fixed": "Report one conditional value for verified invariant paths. Retain raw draw checks."}}


def _linked(folder, stem):
    text = (folder / f"{stem}.md").read_text("utf-8")
    names = set(re.findall(r"\]\((" + re.escape(stem) + r"-[a-f0-9]{16}\.json)\)", text))
    if len(names) != 1:
        raise ValueError(f"Expected one linked evidence file for {stem}")
    name, = names
    data = (folder / name).read_bytes()
    digest = sha256(data).hexdigest()
    if name != f"{stem}-{digest[:16]}.json":
        raise ValueError(f"Evidence checksum differs for {stem}")
    return json.loads(data), {"file": name, "sha256": digest}


def _priors(folder, ds, registration):
    a, a_id = c_inputs.linked(folder, ds, "A", registration)
    b, b_id = c_inputs.linked(folder, ds, "B", registration)
    p, p_id = _linked(folder, f"{ds}-p")
    binding = b["splits"]["2000"]
    if (a["training_seeds"] != list(SEEDS) or any(a[k] != v or p[k] != v for k, v in binding.items())
            or p["dataset"] != ds or p["experiment"] != "P" or p["analysis_snapshot"] != registration["analysis_snapshot"]
            or p["overlap"] != {"A": a_id, "B": b_id}
            or (p["split_seed"], p["training_seed"], p["fixed_comparator_seed"]) != (2000, 1000, 3000)):
        raise ValueError(f"{ds}: calibration reference cell differs across A, B and P")
    sources = {"A": a_id, "B": b_id, "P": p_id, "C5": {}}
    prior = {}
    for parent in CORE:
        tag = f"ceo-{parent.lower()}"
        r, sources["C5"][parent] = _linked(folder, f"{ds}-a-c5-{tag}")
        if (r["dataset"] != ds or r["experiment"] != "A" or r["contrast"] != "C5" or r["family"] != tag
                or r["split"] != "s0" or r["prediction_seed"] != 3000 or r["analysis_snapshot"] != a["analysis_snapshot"]
                or r["left"] != f"CEO({parent})" or r["right"] != parent
                or any(r["accounting"][k] != v for k, v in binding.items())):
            raise ValueError(f"{ds}: incompatible C5 report for {parent}")
        prior[parent] = r
    return a, b, p, prior, sources


def _rates(scores, y):
    n, positive = len(y), int(y.sum())
    avg, rate = (float(scores.mean()), positive / n) if n else (None, None)
    return {"n": n, "favorable": positive, "mean_score": avg, "observed_rate": rate,
            "score_minus_rate": avg - rate if n else None}


def bins(scores, y):
    """Compare with the actual decimal tenths. Multiplication and rounding can move edge values."""
    scores, y = np.asarray(scores, dtype=float), np.asarray(y)
    if (scores.shape != y.shape or scores.ndim != 1 or not np.all((scores >= 0) & (scores <= 1))
            or not np.isin(y, [0, 1]).all()):
        raise ValueError("Expected aligned binary outcomes and probabilities in [0, 1]")
    assignment = np.searchsorted(EDGES[1:-1], scores, side="right")
    return [{"index": j, "lower": lo, "upper": hi, **_rates(scores[assignment == j], y[assignment == j])}
            for j, (lo, hi) in enumerate(zip(EDGES, EDGES[1:]))]


def evaluate(run):
    if run.score_semantics != "outcome_probability" or run.scores is None:
        raise ValueError("Calibration requires favorable-outcome probabilities supplied by the parent")
    result = evaluate_predictions(run.y_true, run.decisions, run.groups, run.scores,
                                  score_semantics=run.score_semantics)
    groups = {}
    for g in GROUPS:
        mask = np.asarray(run.groups) == int(g)
        scores, y = np.asarray(run.scores, dtype=float)[mask], np.asarray(run.y_true)[mask]
        row = _rates(scores, y)
        checked = result["by_group"][g]
        brier = checked["metrics"]["brier_score"]
        if (not row["n"] or brier["value"] is None or row["n"] != checked["counts"]["n"]
                or row["favorable"] != checked["counts"]["actual_favorable"]):
            raise ValueError(f"Missing or inconsistent calibration population for group {g}")
        row["brier_score"] = brier["value"]
        if run.block_id == SEEDS[0]:
            row["bins"] = bins(scores, y)
        groups[g] = row
    return groups


def summarize(records, items, part, group, fixed):
    """Retain the same run-ID ordering as C5. The validation and test rows are held fixed separately."""
    rows = {s: records[s]["partitions"][part][group] for s in SEEDS}
    if len({(v["n"], v["favorable"]) for v in rows.values()}) != 1:
        raise ValueError("Calibration support changed across seeds")
    by_id = {items[s]["prediction_run_id"]: v["brier_score"] for s, v in rows.items()}
    if len(by_id) != len(SEEDS):
        raise ValueError("Duplicate parent prediction run")
    values = list(by_id.values())
    if fixed and len(set(values)) != 1:
        raise ValueError("Brier score changed along a verified fixed path")
    boot = bootstrap_scalar_runs(by_id, pairing="single")
    lo, middle, hi = np.quantile(values, [.025, .5, .975], method="linear").tolist()
    d = {"completed": len(values), "metric_valid": len(values), "mean_on_valid_runs": mean(values),
         "sample_sd": stdev(values), "median": middle, "quantile_0.025": lo, "quantile_0.975": hi,
         "range": [min(values), max(values)], "undefined_reasons": {}}
    if (boot["valid_replicates"] != 10000 or boot["undefined_replicates"] or
            not isclose(boot["estimate"], d["mean_on_valid_runs"], abs_tol=1e-14, rel_tol=0)):
        raise ValueError("Calibration bootstrap disagrees with the raw Brier scores")
    first = rows[SEEDS[0]]
    return {"n": first["n"], "favorable": first["favorable"], "observed_rate": first["observed_rate"],
            "mean_score": mean(v["mean_score"] for v in rows.values()), "verified_fixed": fixed,
            "score_minus_rate": mean(v["score_minus_rate"] for v in rows.values()),
            "descriptives": d, "bootstrap": boot, "interval": None if fixed else boot["interval"]}


def _check_trial(parent, seed, item, child, parts, anchor, attempts):
    if item["prediction_status"] != "completed" or set(parts) != set(PARTS):
        raise ValueError("Missing parent predictions for calibration")
    for name, i in ((parent, item), (f"CEO({parent})", child)):
        if (i["system"], i["training_seed"], i["split_seed"], i["prediction_seed"]) != (name, seed, 2000, 3000):
            raise ValueError(f"{parent}: wrong assignment at {seed}")
        for k in ("fit_run_id", "prediction_run_id"):
            if i[k] in attempts:
                raise ValueError(f"{parent}: duplicate campaign attempt")
            attempts.add(i[k])
    if any(child["parent_" + k] != item[k] for k in
           ("fit_run_id", "prediction_run_id", "fit_node_id", "prediction_node_id")):
        raise ValueError("Wrong parent for CEO")
    if child["fit_status"] == "success":
        if child["scored_validation_sha256"] != item["scored_validation_sha256"]:
            raise ValueError("CEO used a different validation set")
    elif child["prediction_status"] != "blocked" or child["root_failure"]["run_id"] != child["fit_run_id"]:
        raise ValueError("Failed CEO fit and blocked prediction disagree")
    for part, r in parts.items():
        if (r.run_id != item["prediction_run_id"] or r.block_id != seed or
                any(not np.array_equal(getattr(r, k), getattr(anchor[part], k))
                    for k in ("observation_ids", "entity_ids", "y_true", "groups"))):
            raise ValueError(f"{parent}: misaligned {part} rows or scores at {seed}")
        if c5_predictions._scored_validation_hash(r.scores, r.y_true, r.groups) != item[f"scored_{part}_sha256"]:
            raise ValueError(f"{parent}: {part} score digest differs at {seed}")


def _check_overlap(result, a, b, p, prior):
    """C5 supplies all marginal test summaries. B and P supply the m0 values."""
    for parent in CORE:
        original = prior[parent]
        counts = original["accounting"]
        if len(counts["inputs"]) != 2 * len(SEEDS):
            raise ValueError("Incomplete C5 calibration evidence")
        receipts = {(i["system"], i["training_seed"]): i for i in counts["inputs"]}
        for n in (parent, f"CEO({parent})"):
            if result["accounting"][n] != counts["arms"][n]:
                raise ValueError(f"{n}: calibration stage counts differ from C5")
            for seed in SEEDS:
                item = result["inputs"][n][str(seed)]
                c_inputs._shared_receipt(item, a["inputs"][n][str(seed)])
                c_inputs._shared_receipt(item, receipts[n, seed])
                if seed == SEEDS[0]:
                    c_inputs._shared_receipt(item, b["inputs"][n]["2000"])
                    c_inputs._shared_receipt(item, p["fixed_inputs"][n] if n == parent else p["inputs"][n]["3000"])
        expected = original["systems"][parent]
        view = expected["views"]["fixed_test"]
        ids = sorted(i["prediction_run_id"] for i in result["inputs"][parent].values())
        if (expected["score_semantics"] != "outcome_probability" or view["left_run_ids"] != ids
                or (view["pairing"], view["replicates"], view["seed"]) != ("single", 10000, 4000)
                or result["stability"][parent]["test"] != expected["seed_stability"]):
            raise ValueError(f"{parent}: C5 marginal run inventory or stability differs")
        for g in GROUPS:
            key = f"group_{g}.brier_score"
            summary = result["summaries"][parent]["test"][g]
            old = view["endpoints"][key]
            now = summary["bootstrap"]
            if (summary["descriptives"] != expected["descriptives"][key] or
                    any(now[k] != old[k] for k in ("valid_replicates", "undefined_replicates")) or
                    not np.allclose([now["estimate"], *now["interval"]], [old["estimate"], *old["interval"]],
                                    rtol=0, atol=1e-14)):
                raise ValueError(f"{parent}: marginal test {key} differs from C5")
            reference = result["runs"][parent]["1000"]["partitions"]["test"][g]
            for field, endpoint in (("brier_score", "brier_score"), ("n", "n"), ("favorable", "actual_favorable")):
                k = f"group_{g}.{endpoint}"
                if (reference[field] != b["systems"][parent]["endpoints"][k]["block_values"]["2000"] or
                        reference[field] != p["fixed_comparators"][parent]["endpoints"][k]["value"]):
                    raise ValueError(f"{parent}: reference {k} differs from B or P")


def _dataset(ds, blocks, common, prior_dir, attempts):
    a, b, p, prior, sources = _priors(prior_dir, ds, common)
    binding = b["splits"]["2000"]
    inputs, records, stability, summaries = {}, {}, {}, {}
    anchor = None
    for parent in CORE:
        child_name = f"CEO({parent})"
        items, children, runs = {}, {}, {}
        by_part = {part: [] for part in PARTS}
        for s in SEEDS:
            block = next(blocks, None)
            if block is None or block[:3] != (ds, parent, s) or block[-1] != binding:
                raise ValueError(f"Expected one ordered, registered {ds} {parent} run at {s}")
            _, _, _, item, child, parts, _ = block
            if anchor is None:
                anchor = parts
                if (len(parts["test"].y_true) != binding["test_rows"] or
                        any(len(set(run.observation_ids)) != len(run.y_true) for run in parts.values())
                        or set(parts["test"].observation_ids).intersection(parts["validation"].observation_ids)):
                    raise ValueError(f"{ds}: incorrect, duplicated or overlapping partitions")
            _check_trial(parent, s, item, child, parts, anchor, attempts)
            items[s], children[s] = item, child
            runs[s] = {"partitions": {part: evaluate(r) for part, r in parts.items()}}
            for part in PARTS:
                by_part[part].append(parts[part])
        inputs[parent], inputs[child_name] = items, children
        records[parent] = runs
        stability[parent], summaries[parent] = {}, {}
        for part in PARTS:
            check = c5_predictions._stability(parent, None, by_part[part], list(items.values()))
            stability[parent][part] = check
            fixed = check["training_seed_insensitivity_verified"]
            summaries[parent][part] = {g: summarize(runs, items, part, g, fixed) for g in GROUPS}
    accounting = {n: c5_predictions._counts(list(items.values())) for n, items in inputs.items()}
    result = {**common, **binding, "dataset": ds, "overlap": sources, "inputs": inputs, "runs": records,
              "validation_rows": len(anchor["validation"].y_true),
              "validation_entities": len(set(anchor["validation"].entity_ids)),
              "accounting": accounting, "stability": stability, "summaries": summaries}
    report = json.loads(_content(result))
    _check_overlap(report, a, b, p, prior)
    return report


def generate(store, output_dir, prior_dir, *, workers=4):
    common = _registration()
    print("Verifying the Experiment A parent and CEO attempts", flush=True)
    blocks = calibration_inputs.iter_calibration(store, DATASETS, workers=workers)
    attempts, reports = set(), {}
    for ds in DATASETS:
        result = _dataset(ds, blocks, common, prior_dir, attempts)
        filename = f"{ds}-a-calibration-{sha256(_content(result)).hexdigest()[:16]}.json"
        reports[ds] = result, filename
        print(ds, "180 parent runs, validation and test scores, A C5, B and P checks complete", flush=True)
    if next(blocks, None) is not None or len(attempts) != 2880:
        raise ValueError("Unexpected calibration attempt inventory")
    if common != _registration() or (store / ".executor-lease").exists():
        raise ValueError("Analysis sources changed or campaign execution resumed")
    output_dir.mkdir(parents=True, exist_ok=True)
    for result, name in reports.values():
        reproduce.atomic_write(output_dir / name, _content(result))
    return reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-results", type=Path, default=ROOT / "artifacts/campaign")
    parser.add_argument("--prior-dir", type=Path, default=ROOT / "paper/tables")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/tables")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    try:
        reports = generate(args.from_results, args.output_dir, args.prior_dir, workers=args.workers)
        from scripts.calibration_tables import publish
        print(publish(reports, args.output_dir).resolve())
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Calibration analysis failed: {exc}\n")


if __name__ == "__main__":
    main()
