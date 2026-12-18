"""Recompute the registered 10 × 10 Experiment C design using only saved campaign attempts."""
import argparse
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path

from research.run import configure_cpu

if __name__ == "__main__":
    configure_cpu(1)

from research.registry import C_SYSTEMS, CORE
from scripts import c_inputs, c_predictions, c_statistics as stats, c5_predictions, c7_predictions
from scripts import reliability_events as events, reproduce
from scripts.c_statistics import SEEDS, SPLITS
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


PARENTS = tuple(n for n in CORE if n in C_SYSTEMS)
GUARDS = tuple(f"Guard[{t}]" for t in c7_predictions.THRESHOLDS)
CHILDREN = tuple(f"{method}({parent})" for parent in PARENTS for method in ("CEO", "TO"))
SYSTEMS = (*C_SYSTEMS, *CHILDREN, *GUARDS)
PAIRS = {("C1", "RF"): ("RW-RF", "B-RF"), ("C2", "NN"): ("ADB", "NN")}
PAIRS.update({(c, tag): arms for c in ("C5", "C6") for tag, arms in reproduce.COMPARISON_ARMS[c].items()
              if set(arms) <= set(SYSTEMS)})
DATASETS = tuple(reproduce.DATASET_NAMES)


def _code():
    modules = ("experiment_c", "c_inputs", "c_statistics", "c_predictions", "campaign_predictions",
               "c3_predictions", "c4_predictions", "c5_predictions", "c6_predictions", "c7_predictions",
               "d21_blocks", "reproduce", "reliability_events", "check_campaign_progress", "controlled_campaign",
               "review_split_inputs", "run_bootstrap_pilot", "verify_analysis_snapshot")
    paths = [f"scripts/{m}.py" for m in modules] + [
        "research/registry.py", "research/configs/experiments/paper.yaml", "research/data.py", "research/splits.py",
        "research/evaluation.py", "research/methods/classical.py", "research/methods/postprocessing.py",
        "research/frozen.py"]
    return {p: sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}


def _summaries(values, other=None):
    return {k: stats.endpoint(k, values, other) for k in events.PERFORMANCE}


def analyze(inputs, observed, stability):
    systems, policies, comparisons = {}, {}, []
    for name in SYSTEMS:
        items = [inputs[name][s][m] for s in SPLITS for m in SEEDS]
        accounting = c5_predictions._counts(items)
        if accounting["completed"] != sum(row["training_seeds_observed"] for row in stability[name]):
            raise ValueError(f"Completed and observed C counts differ for {name}")
        system = {"accounting": accounting, "stability": stability[name], "events": stats.system_events(observed[name]),
                  "endpoints": _summaries(observed[name])}
        if name == "EG-LR":
            system["invariance"] = {
                "verified": all(r["training_seeds_observed"] == len(SEEDS)
                                and r["distinct_score_vectors"] == r["distinct_decision_vectors"] == 1
                                for r in stability[name]),
                "scope": "Training seed within each fixed split at p0",
                "evidence": "The pinned lbfgs oracle starts at zero and does not use the training seed. "
                            "Fairlearn uses signed costs, deterministic dual and linear-program updates and "
                            "a constant classifier for single-class targets. Its positive decision probabilities "
                            "use the separate prediction seed 3000 for Bernoulli decisions.",
                "sources": ["research/methods/classical.py", "research/frozen.py", "sklearn/linear_model/_logistic.py",
                            "fairlearn/reductions/_exponentiated_gradient/exponentiated_gradient.py",
                            "fairlearn/reductions/_exponentiated_gradient/_lagrangian.py"]}
        systems[name] = system
        if name in GUARDS:
            policies[name] = stats.policy_events(inputs[name], observed["CEO(ADB)"], observed["RW-RF"])
    for (contrast, tag), (left, right) in PAIRS.items():
        a, b = observed[left], observed[right]
        paired = sum(not isinstance(a[s][m], str) and not isinstance(b[s][m], str)
                     for s in SPLITS for m in SEEDS)
        comparisons.append({"contrast": contrast, "tag": tag, "left": left, "right": right,
                            "paired_cells": paired, "valid_only_due_to_run_failures": paired < 100,
                            "events": stats.paired_events(a, b), "endpoints": _summaries(a, b)})
    if len(systems) != 17 or len(comparisons) != 14 or len(policies) != 4:
        raise ValueError("Incomplete Experiment C roster")
    return {"systems": systems, "comparisons": comparisons, "policies": policies}


def generate(store, output_dir, prior_dir, *, workers=4):
    ledger, reg = verified_ledger(FROZEN, require_frozen=True)
    gates = sha256((json.dumps(ledger, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()).hexdigest()
    common = {"experiment": "C", "report_version": 1, "analysis_version": reg["plan"]["version"],
              "analysis_snapshot": reg["snapshot"], "manifest_id": reg["manifest_id"], "gates_sha256": gates,
              "report_code_sha256": _code(), "prediction_seed": 3000, "training_seeds": list(SEEDS),
              "split_seeds": list(SPLITS), "orientation": "Rows are splits and columns are training seeds",
              "comparison": "Left minus right within the same split and training seed",
              "method": "Exploratory balanced two-way random-intercept ANOVA on complete grids only",
              "units": "Metric proportions or differences. Components are squared on this scale.",
              "residual_label": stats.RESIDUAL,
              "conditioning": "Ten levels per factor, one observation per cell. Overlapping splits. No iid interval.",
              "events": "Descriptive counts with a 0.02 study margin and exact confusion-count ratios"}
    output_dir.mkdir(parents=True, exist_ok=True)
    print("Checking Experiment C campaign receipts", flush=True)
    rows = c_predictions.iter_c_cells(store, DATASETS, workers=workers)
    reports = {}
    for ds, blocks in groupby(rows, key=lambda row: row[0]):
        if ds in reports or ds not in DATASETS:
            raise ValueError(f"Unexpected C dataset {ds}")
        a, a_id = c_inputs.linked(prior_dir, ds, "A", common)
        b, b_id = c_inputs.linked(prior_dir, ds, "B", common)
        inputs, evaluated, stability, splits = c_inputs.collect(ds, blocks, SYSTEMS, a, b)
        result = analyze(inputs, evaluated, stability)
        overlap = c_inputs.check_outcomes(result, a, b)
        report = {**common, "dataset": ds, "splits": splits, "inputs": inputs, **result,
                  "overlap_checks": {**overlap, "A": a_id, "B": b_id}}
        if _code() != common["report_code_sha256"] or (store / ".executor-lease").exists():
            raise ValueError("C analysis sources changed or campaign execution resumed")
        content = (json.dumps(report, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n").encode()
        filename = f"{ds}-c-{sha256(content).hexdigest()[:16]}.json"
        reproduce.atomic_write(output_dir / filename, content)
        reports[ds] = json.loads(content), filename
        print(ds, "crossed estimates and A/B checks complete", flush=True)
    if set(reports) != set(DATASETS):
        raise ValueError("Missing Experiment C dataset")
    verified_ledger(FROZEN, require_frozen=True)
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
        from scripts.c_tables import publish
        print(publish(reports, args.output_dir).resolve())
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Experiment C analysis failed: {exc}\n")


if __name__ == "__main__":
    main()
