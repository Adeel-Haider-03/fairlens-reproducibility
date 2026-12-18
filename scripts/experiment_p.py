"""Experiment P. Prediction-seed spread and reliability conditional on frozen s0/m0 fits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from research.run import configure_cpu

if __name__ == "__main__":
    configure_cpu(1)

import numpy as np

from research.registry import CORE
from scripts import c_inputs, experiment_b, p_events, p_predictions, reliability_events as events
from scripts import reproduce, seed_statistics
from scripts.bootstrap_metrics import ALL_ENDPOINTS
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


DATASETS = tuple(reproduce.DATASET_NAMES)
SYSTEMS, SEEDS = p_predictions.SYSTEMS, p_predictions.PREDICTION_SEEDS
PAIRS = {k: v for k, v in experiment_b.PAIRS.items() if k[0] in ("C4", "C5", "C6")}
METRICS = (*reproduce.HEADLINES, "group_0.recall", "group_1.recall")
P0 = SEEDS[0]


def _content(data):
    return (json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()


def _registration():
    ledger, reg = verified_ledger(FROZEN, require_frozen=True)
    paths = ["scripts/" + m + ".py" for m in ("experiment_p", "p_events", "p_predictions", "seed_statistics",
                                             "c_inputs", "c_statistics", "f_predictions", "d_predictions")]
    paths += ["research/preprocessing.py", "research/methods/neural.py", "research/methods/base.py",
              "research/artifacts.py"]
    code = {**experiment_b._code(), **{p: sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}}
    return {"experiment": "P", "report_version": 1, "analysis_version": reg["plan"]["version"],
            "analysis_snapshot": reg["snapshot"], "manifest_id": reg["manifest_id"],
            "gates_sha256": sha256(_content(ledger)).hexdigest(), "report_code_sha256": code,
            "split": "s0", "split_seed": 2000, "training_seed": 1000, "prediction_seeds": list(SEEDS),
            "fixed_comparator_seed": P0, "encoding": "onehot", "include_protected": True,
            "view": "fixed_fit", "resampling_unit": "prediction seed",
            "conditioning": "Fixed s0 test rows and fitted models at training seed 1000",
            "bootstrap": {"replicates": 10000, "seed": 4000, "rng": "NumPy PCG64", "confidence_level": .95,
                          "interval_method": "pointwise percentile, linear interpolation",
                          "single": "Completed prediction seeds for one fit",
                          "undefined": "An undefined sampled metric invalidates its draw. Log-DI requires positive rates throughout."},
            "reliability": {"margin": .02, "interval": "pointwise Wilson 95% over evaluable prediction seeds",
                            "thresholding": "Exact ratios from the registered confusion counts",
                            "bounds": "Row label extrema at U=0 and U=1-2^-53 enclose every frozen outcome. "
                                      "Rational bounds on group rates, BA and gap are sufficient tests only. "
                                      "A fixed comparator uses its original p0 decisions throughout."}}


def _priors(folder, ds, common):
    a, a_id = c_inputs.linked(folder, ds, "A", common)
    b, b_id = c_inputs.linked(folder, ds, "B", common)
    return a, b, {"A": a_id, "B": b_id}


def _accounting(items):
    """One shared fit. A blocked prediction is outside the attempted prediction count."""
    first = items[P0]
    fit = {k: v for k, v in first.items() if k.startswith("fit_")}
    if any({k: v for k, v in i.items() if k.startswith("fit_")} != fit for i in items.values()):
        raise ValueError("Prediction seeds refer to different fitted states")
    status = first["fit_status"]
    kind = first.get("fit_failure_class")
    if (status, kind) not in (("success", None), ("failed", "numerical"), ("failed", "dependency")):
        raise ValueError("Incompatible fit status or failure class")
    counts = {k: sum(i["prediction_status"] == k for i in items.values()) for k in ("blocked", "completed", "failed")}
    if (sum(counts.values()) != len(items) or counts["blocked"] != (len(items) if status == "failed" else 0)
            or (kind == "numerical" and any(i["root_failure"]["run_id"] != first["fit_run_id"] for i in items.values()))):
        raise ValueError("Prediction requests disagree with the shared fit")
    return {"planned_fits": 1, "attempted_fits": int(kind != "dependency"), "completed_fits": int(status == "success"),
            "blocked_fits": int(kind == "dependency"), "failed_fits": int(kind == "numerical"),
            "planned": len(items), "attempted": counts["completed"] + counts["failed"], **counts}


def _validate(ds, runs, inputs, fixed_runs, fixed_inputs, split, a, b, attempts):
    if split != b["splits"]["2000"] or any(a[k] != v for k, v in split.items()):
        raise ValueError(f"{ds}: P split differs from A or B")
    if (set(inputs) != set(SYSTEMS) or runs.keys() != inputs.keys() or set(fixed_inputs) != set(CORE)
            or not fixed_runs.keys() <= fixed_inputs.keys() or len(PAIRS) != 22):
        raise ValueError("Incomplete P roster")
    anchor = next(iter(fixed_runs.values()), None)
    counts = {}
    for name in (*CORE, *SYSTEMS):
        if name in CORE:
            items = {P0: fixed_inputs[name]}
            outputs = {P0: fixed_runs[name]} if name in fixed_runs else {}
        else:
            items, outputs = inputs[name], runs[name]
            if set(items) != set(SEEDS):
                raise ValueError(f"{name}: expected 30 prediction assignments")
        counts[name] = _accounting(items)
        if outputs.keys() != {s for s, i in items.items() if i["prediction_status"] == "completed"}:
            raise ValueError(f"{name}: outputs differ from prediction inventory")
        c_inputs._shared_receipt(items[P0], a["inputs"][name]["1000"])
        c_inputs._shared_receipt(items[P0], b["inputs"][name]["2000"])
        for run_id in (items[P0]["fit_run_id"], *(i["prediction_run_id"] for i in items.values())):
            if run_id in attempts:
                raise ValueError(f"{name}: attempt reused in P")
            attempts.add(run_id)
        for seed, item in items.items():
            if (item["system"], item["prediction_seed"], item["training_seed"], item["split_seed"]) != (name, seed, 1000, 2000):
                raise ValueError(f"{name}: incorrect assignment at {seed}")
            if name in p_predictions.CHILDREN:
                parent = fixed_inputs[p_predictions.CHILDREN[name][1]]
                if any(item["parent_" + k] != parent[k] for k in
                       ("fit_run_id", "fit_node_id", "prediction_run_id", "prediction_node_id")):
                    raise ValueError(f"{name}: wrong fitted parent at {seed}")
            if seed in outputs:
                run = outputs[seed]
                if anchor is None:
                    anchor = run
                if (run.run_id != item["prediction_run_id"] or run.block_id != seed
                        or len(run.decisions) != split["test_rows"]
                        or any(not np.array_equal(getattr(run, field), getattr(anchor, field))
                               for field in ("observation_ids", "entity_ids", "y_true", "groups"))):
                    raise ValueError(f"{name}: misaligned test rows or prediction receipt at {seed}")
    return counts


def _stability(store, name, items, runs):
    b = changed = None
    if runs:
        anchor = next(iter(runs.values()))
        changed = np.zeros(len(anchor.decisions), dtype=bool)
        if P0 in runs:
            low, high = p_predictions.decision_support(store, name, items[P0], runs[P0])
            b = p_events.bounds(runs[P0], low, high)
        for r in runs.values():
            if b and (np.any(r.decisions < low) or np.any(r.decisions > high)):
                raise ValueError(f"{name}: prediction outside the frozen decision bounds")
            changed |= r.decisions != anchor.decisions
    decisions = {np.asarray(r.decisions, dtype=np.int8).tobytes() for r in runs.values()}
    scores = {np.asarray(r.scores, dtype=np.float64).tobytes() for r in runs.values()}
    # This check only certifies decision support. CEO can also vary its continuous scores.
    return {"distinct_decision_vectors": len(decisions), "distinct_score_vectors": len(scores),
            "rows_with_observed_decision_changes": int(changed.sum()) if runs else None,
            "prediction_seed_insensitivity_verified": False, "decision_bounds": p_events.evidence(b)}, b


def _differences(x, y, seeds):
    result = {k: dict.fromkeys(SEEDS) for k in METRICS}
    for s in seeds:
        for k in METRICS:
            left, right = x[s][k]["value"], y[s][k]["value"]
            if None not in (left, right):
                result[k][s] = left - right
    return result


def _submit(pool, store, runs, inputs, fixed_runs, fixed_inputs, counts):
    systems, controls, comparisons, jobs = {}, {}, [], []
    observed, evaluated, bounds = {}, {}, {}
    for name in CORE:
        # Only the scalar comparator and its exact evaluation are reused across prediction seeds.
        item = fixed_inputs[name]
        run = fixed_runs.get(name)
        value = events.evaluate_run(run) if run else events.unavailable(item)
        metrics = reproduce.observed_endpoints([run])[P0] if run else {}
        bounds[name] = p_events.bounds(run, run.decisions, run.decisions) if run else None
        evaluated[name] = dict.fromkeys(SEEDS, value)
        observed[name] = dict.fromkeys(SEEDS, metrics) if run else {}
        controls[name] = {"accounting": counts[name], "score_semantics": run.score_semantics if run else None,
                          "decision_bounds": p_events.evidence(bounds[name]),
                          "endpoints": metrics, "flags": {k: value[k] if run else None for k in events.FLAGS}}
    for name in SYSTEMS:
        items, outputs = inputs[name], runs[name]
        values = reproduce.observed_endpoints(outputs.values())
        observed[name] = values
        evaluated[name] = {s: events.evaluate_run(outputs[s]) if s in outputs else events.unavailable(i)
                           for s, i in items.items()}
        stability, bounds[name] = _stability(store, name, items, outputs)
        row = {"accounting": counts[name], "completed_seeds": sorted(values), "stability": stability,
               "excluded": {s: v for s, v in evaluated[name].items() if s not in values},
               "score_semantics": {s: r.score_semantics for s, r in outputs.items()},
               "events": p_events.system(items, evaluated[name], bounds[name]),
               "di_rate_cases": seed_statistics.di_rate_cases(values)}
        systems[name] = row
        jobs.append((row, pool.submit(seed_statistics.endpoints, SEEDS, values)))
    for (contrast, tag), (left, right) in PAIRS.items():
        paired = sorted(observed[left].keys() & observed[right].keys())
        excluded = {s: {n: evaluated[n][s] for n in (left, right) if s not in observed[n]}
                    for s in SEEDS if s not in paired}
        comparisons.append({"contrast": contrast, "tag": tag, "left": left, "right": right,
                            "pairing": "fixed comparator" if right in CORE else "matched prediction seed",
                            "paired_seeds": paired, "excluded": excluded, "valid_only_due_to_run_failures": bool(excluded),
                            "events": p_events.paired(evaluated[left], evaluated[right], bounds[left], bounds[right]),
                            "differences": _differences(observed[left], observed[right], paired)})
    return {"systems": systems, "fixed_comparators": controls, "comparisons": comparisons}, jobs


def _indicator(e, seed, key="positive_seeds"):
    return None if str(seed) in e["excluded"] else seed in e[key]


def _check_overlap(result, a, b):
    """Check p0 at the shared cell, including undefined outcomes and unavailable comparisons."""
    def check_event(value, ra, rb, key):
        if value != _indicator(ra[key], 1000) or value != _indicator(rb["events"][key], 2000, "positive_splits"):
            raise ValueError(f"P {key} at p0 differs from A or B")

    for name in (*CORE, *SYSTEMS):
        x = result["fixed_comparators"][name] if name in CORE else result["systems"][name]
        ra, rb = a["systems"][name], b["systems"][name]
        for k in ALL_ENDPOINTS:
            if name in CORE:
                v = x["endpoints"][k]["value"] if x["endpoints"] else None
            else:
                v = x["endpoints"][k]["block_values"][str(P0)]
            if v != rb["endpoints"][k]["block_values"]["2000"]:
                raise ValueError(f"P {name} {k} at p0 differs from B")
        for k in events.FLAGS:
            v = x["flags"][k] if name in CORE else _indicator(x["events"][k], P0)
            check_event(v, ra, rb, k)
    for row, (pair, arms) in zip(result["comparisons"], PAIRS.items(), strict=True):
        ra, rb = ([r for r in prior["comparisons"] if (r["contrast"], r["tag"]) == pair] for prior in (a, b))
        if len(ra) != 1 or len(rb) != 1 or any((r["left"], r["right"]) != arms or
                (r["contrast"], r["tag"]) != pair for r in (ra[0], rb[0], row)):
            raise ValueError(f"P contrast differs from A or B for {pair}")
        for k in (p_events.JOINT, p_events.LOSS):
            check_event(_indicator(row["events"][k], P0), ra[0], rb[0], k)
        for k in METRICS:
            if row["differences"][k][str(P0)] != rb[0]["endpoints"][k]["block_values"]["2000"]:
                raise ValueError(f"P {pair} {k} difference at p0 differs from B")


def generate(store, output_dir, prior_dir, *, workers=4, recompute=False):
    common = _registration()
    output_dir.mkdir(parents=True, exist_ok=True)
    print("Checking Experiment P campaign attempts and replaying saved predictions", flush=True)
    blocks = p_predictions.iter_p_datasets(store, DATASETS, workers=workers)
    attempts, pending, reports = set(), {}, {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for ds, block in zip(DATASETS, blocks, strict=True):
            label, runs, inputs, fixed_runs, fixed_inputs, split = block
            if label != ds:
                raise ValueError(f"Expected P dataset {ds}")
            a, b, sources = _priors(prior_dir, ds, common)
            counts = _validate(ds, runs, inputs, fixed_runs, fixed_inputs, split, a, b, attempts)
            binding = json.loads(_content({**common, **split, "dataset": ds, "inputs": inputs,
                                           "fixed_inputs": fixed_inputs, "overlap": sources}))
            if not recompute:
                cached, filename = reproduce.existing_evidence(output_dir, f"{ds}-p", binding)
                if cached is not None:
                    _check_overlap(cached, a, b)
                    reports[ds] = cached, filename
                    print(ds, "verified and reused", flush=True)
                    continue
            pending[ds] = binding, a, b, _submit(pool, store, runs, inputs, fixed_runs, fixed_inputs, counts)
            print(ds, "446 attempts verified, computing prediction-seed summaries", flush=True)
        if len(attempts) != 1784:
            raise ValueError("Unexpected Experiment P campaign inventory")
        for ds, (binding, a, b, (result, jobs)) in pending.items():
            for row, future in jobs:
                row["endpoints"] = future.result()
            content = _content({**binding, **result})
            report = json.loads(content)
            _check_overlap(report, a, b)
            if (store / ".executor-lease").exists() or common != _registration():
                raise ValueError("Analysis sources changed or campaign execution resumed")
            filename = f"{ds}-p-{sha256(content).hexdigest()[:16]}.json"
            reproduce.atomic_write(output_dir / filename, content)
            reports[ds] = report, filename
            print(ds, "estimates and A/B checks complete", flush=True)
    if (store / ".executor-lease").exists() or common != _registration():
        raise ValueError("Analysis sources changed or campaign execution resumed")
    return {ds: reports[ds] for ds in DATASETS}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-results", type=Path, default=ROOT / "artifacts/campaign")
    parser.add_argument("--prior-dir", type=Path, default=ROOT / "paper/tables")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/tables")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args(argv)
    try:
        reports = generate(args.from_results, args.output_dir, args.prior_dir,
                           workers=args.workers, recompute=args.recompute)
        from scripts.p_tables import publish
        print(publish(reports, args.output_dir).resolve())
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Experiment P analysis failed: {exc}\n")


if __name__ == "__main__":
    main()
