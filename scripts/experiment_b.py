"""Recover Experiment B C1–C7 and S1–S2 from the frozen campaign, including split reliability."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path

from research.run import configure_cpu

if __name__ == "__main__":
    configure_cpu(1)

import numpy as np

from scripts import b_policies, b_predictions, b_statistics as statistics, c5_predictions
from scripts import reliability_a, reliability_events, reproduce, sensitivity_a
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


PAIRS = {(c, tag): reproduce.arm_labels(c, tag)[0] for c, tags in reliability_a.TAGS.items() for tag in tags}
PAIRS.update({("S1", tag): arms for tag, arms in b_policies.S1_ARMS.items()})
PAIRS.update({("S2", tag): arms for tag, arms in b_policies.S2_ARMS.items()})
NAMES = tuple(dict.fromkeys(name for pair in PAIRS.values() for name in pair))
SPLITS = statistics.SPLITS
DATASETS = tuple(reproduce.DATASET_NAMES)


def _code():
    # The estimates bind their input and numerical paths. Views are rendered anew from the JSON.
    paths = ["scripts/experiment_b.py", "scripts/b_predictions.py", "scripts/b_policies.py",
             "scripts/d21_blocks.py", "scripts/b_statistics.py", "scripts/reliability_a.py",
             "research/registry.py", "research/configs/experiments/paper.yaml", "research/data.py",
             "research/splits.py", "research/methods/classical.py"]
    return {**sensitivity_a.code_digests("S1"), **sensitivity_a.code_digests("S2"),
            **{p: sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}}


def _collect(dataset, rows, common):
    """Reduce one aligned split at a time. Only trial receipts and scalar endpoints leave this step."""
    splits, attempts = {}, set()
    inputs, observed, evaluated, semantics = ({name: {} for name in NAMES} for _ in range(4))
    for ds, s, runs, receipts, binding in rows:
        if (dataset != ds or s not in SPLITS or s in splits or set(receipts) != set(NAMES)
                or any(binding[k] != common[k] for k in ("manifest_id", "gates_sha256"))):
            raise ValueError(f"{dataset} {s}: incomplete roster, changed campaign or duplicate split")
        splits[s] = binding
        completed = {name for name, i in receipts.items() if i["prediction_status"] == "completed"}
        if not runs.keys() == completed:
            raise ValueError(f"{dataset} {s}: completed predictions disagree with receipts")
        exemplar = next(iter(runs.values()))
        for name, item in receipts.items():
            if (item["split_seed"] != s or item["training_seed"] != 1000 or item["system"] != name
                    or item["prediction_status"] not in ("completed", "failed", "blocked")):
                raise ValueError(f"{dataset} {s} {name}: incompatible assignment")
            for entry in [item, *item.get("candidates", {}).values()]:
                for kind in ("fit_run_id", "prediction_run_id"):
                    if kind in entry:
                        if entry[kind] in attempts:
                            raise ValueError(f"{dataset} {s}: attempt counted twice")
                        attempts.add(entry[kind])
            inputs[name][s] = item
            if name not in runs:
                evaluated[name][s] = reliability_events.unavailable(item)
                continue
            run = runs[name]
            if (run.run_id != item["prediction_run_id"] or run.block_id != s
                    or len(run.observation_ids) != binding["test_rows"]
                    or any(not np.array_equal(getattr(run, key), getattr(exemplar, key))
                           for key in ("observation_ids", "entity_ids", "y_true", "groups"))):
                raise ValueError(f"{dataset} {s} {name}: mismatched receipt or test population")
            semantics[name][s] = run.score_semantics
            observed[name][s] = reproduce.observed_endpoints([run])[s]
            evaluated[name][s] = reliability_events.evaluate_run(run)
    if (set(splits) != set(SPLITS) or len({v["split_manifest_id"] for v in splits.values()}) != 10
            or len(attempts) != 710):
        raise ValueError(f"{dataset}: expected all ten B splits with 71 distinct attempts per split")
    return splits, inputs, observed, evaluated, semantics


def _system(items, values, evaluated, semantics):
    accounting = c5_predictions._counts(list(items.values()))
    if accounting["completed"] != len(values):
        raise ValueError("System receipt accounting disagrees with evaluated split count")
    flags = {k: statistics.frequency({s: v if isinstance(v, str) else v[k] for s, v in evaluated.items()})
             for k in reliability_events.FLAGS}
    if "fit_run_id" in items[SPLITS[0]]:
        flags["fit_failure"] = statistics.frequency({
            s: reliability_events.unavailable(i) if i.get("fit_failure_class") == "dependency"
            else i["fit_status"] == "failed" for s, i in items.items()})
        flags["prediction_failure"] = statistics.frequency({
            s: reliability_events.unavailable(i) if i["prediction_status"] == "blocked"
            else i["prediction_status"] == "failed" for s, i in items.items()})
    return {"accounting": accounting, "completed_splits": sorted(values), "score_semantics": semantics,
            "excluded": {s: v for s, v in evaluated.items() if isinstance(v, str)}, "events": flags,
            "di_rate_cases": statistics.di_cases(values), "pairing": "single"}


def _submit(pool, inputs, observed, evaluated, semantics):
    systems, policies, comparisons, jobs = {}, {}, [], []
    for name in NAMES:
        system = _system(inputs[name], observed[name], evaluated[name], semantics[name])
        systems[name] = system
        if "policy_run_id" in inputs[name][SPLITS[0]]:
            policies[name] = statistics.policy_events(name, inputs, evaluated)
        jobs.append((system, pool.submit(statistics.endpoints, observed[name])))
    for (contrast, tag), (left, right) in PAIRS.items():
        paired = sorted(observed[left].keys() & observed[right].keys())
        excluded = {s: {n: evaluated[n][s] for n in (left, right) if s not in observed[n]}
                    for s in SPLITS if s not in paired}
        row = {"contrast": contrast, "tag": tag, "left": left, "right": right, "pairing": "matched",
               "paired_splits": paired, "excluded": excluded, "valid_only_due_to_run_failures": bool(excluded),
               "events": statistics.paired_events(evaluated[left], evaluated[right]) if contrast.startswith("C") else {}}
        comparisons.append(row)
        jobs.append((row, pool.submit(statistics.endpoints, observed[left], observed[right])))
    if len(policies) != 9 or len(comparisons) != 44 or len(systems) != 37:
        raise ValueError("Incomplete B analysis inventory")
    return {"systems": systems, "policies": policies, "comparisons": comparisons}, jobs


def _content(data):
    return (json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()


def generate(store, output_dir, *, workers=5, recompute=False):
    """Reverify every attempt before reusing an estimate. Pairing always uses numeric split seeds."""
    ledger, reg = verified_ledger(FROZEN, require_frozen=True)
    gates = sha256((json.dumps(ledger, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()).hexdigest()
    common = {"report_version": 1, "experiment": "B", "analysis_version": reg["plan"]["version"],
              "analysis_snapshot": reg["snapshot"], "manifest_id": reg["manifest_id"], "gates_sha256": gates,
              "training_seed": 1000, "prediction_seed": 3000, "sampler_seed": 5000, "split_seeds": list(SPLITS),
              "report_code_sha256": _code(), "resampling_unit": "split",
              "conditioning": "Finite dataset and partition mechanism, overlapping test sets",
              "bootstrap": {"replicates": 10000, "seed": 4000, "rng": "NumPy PCG64", "confidence_level": .95,
                            "interval_method": "pointwise percentile, linear interpolation",
                            "matched": "Mean of paired split differences, left minus right",
                            "single": "Mean over completed splits of one system",
                            "undefined": "Any sampled undefined block invalidates its draw. Log-DI requires positive rates in all blocks."},
              "reliability": "Descriptive split frequencies only. Exact confusion ratios, study margin 0.02."}
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = b_predictions.iter_b_blocks(store, DATASETS, include_policies=True)
    reports, pending = {}, {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for dataset, blocks in groupby(rows, key=lambda row: row[0]):
            splits, inputs, observed, evaluated, semantics = _collect(dataset, blocks, common)
            binding = json.loads(_content({**common, "dataset": dataset, "splits": splits, "inputs": inputs}))
            if dataset in reports or dataset in pending:
                raise ValueError(f"Duplicate dataset {dataset}")
            stem = f"{dataset}-b"
            if not recompute:
                old, filename = reproduce.existing_evidence(output_dir, stem, binding)
                if old is not None:
                    reports[dataset] = old, filename
                    print(dataset, "verified and reused", flush=True)
                    continue
            result, jobs = _submit(pool, inputs, observed, evaluated, semantics)
            pending[dataset] = (binding, result, jobs)
            print(dataset, "710 attempts verified, estimating 37 systems and 44 comparisons", flush=True)
        for dataset, (binding, result, jobs) in pending.items():
            for item, future in jobs:
                item["endpoints"] = future.result()
            if _code() != common["report_code_sha256"] or (store / ".executor-lease").exists():
                raise ValueError("Analysis code changed or campaign execution resumed")
            content = _content({**binding, **result})
            filename = f"{dataset}-b-{sha256(content).hexdigest()[:16]}.json"
            reproduce.atomic_write(output_dir / filename, content)
            reports[dataset] = json.loads(content), filename
            print(dataset, "estimates complete", flush=True)
    if set(reports) != set(DATASETS) or common["report_code_sha256"] != _code():
        raise ValueError("Incomplete B evidence or changed source files")
    verified_ledger(FROZEN, require_frozen=True)
    return {ds: reports[ds] for ds in DATASETS}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-results", type=Path, default=ROOT / "artifacts/campaign")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/tables")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args(argv)
    try:
        reports = generate(args.from_results, args.output_dir, workers=args.workers, recompute=args.recompute)
        from scripts.b_tables import publish
        print(publish(reports, args.output_dir).resolve())
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Experiment B analysis failed: {exc}\n")


if __name__ == "__main__":
    main()
