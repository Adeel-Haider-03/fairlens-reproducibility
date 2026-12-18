"""Experiment F. Evaluate the prespecified adversarial training grid on the fixed s0 test set."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import re

from research.run import configure_cpu

if __name__ == "__main__":
    configure_cpu(1)

import numpy as np

from scripts import c_inputs, c5_predictions, reliability_events as events, reproduce, seed_statistics
from scripts.c_statistics import SEEDS
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


DATASETS = tuple(reproduce.DATASET_NAMES)
GRID = tuple((epochs, weight) for epochs in (50, 150) for weight in (.01, .1, .5, 1.))
PRIMARY = "ADB-50-0.1"
SHARED = {"NN-50": "NN", PRIMARY: "ADB", f"CEO({PRIMARY})": "CEO(ADB)", f"TO({PRIMARY})": "TO(ADB)"}


def _design():
    models = {f"NN-{e}": dict(method="NN", epochs=e, weight=None) for e in (50, 150)}
    comparisons = []
    for e, w in GRID:
        parent = f"ADB-{e}-{w}"
        ceo, to = f"CEO({parent})", f"TO({parent})"
        models[parent] = dict(method="ADB", epochs=e, weight=w)
        models[ceo] = dict(method="CEO", epochs=e, weight=w, parent=parent)
        models[to] = dict(method="TO", epochs=e, weight=w, parent=parent)
        pairs = [("adb-nn", parent, f"NN-{e}"), ("ceo-adb", ceo, parent),
                 ("to-adb", to, parent), ("ceo-to", ceo, to)]
        if parent != PRIMARY:
            pairs.append(("adb-primary", parent, PRIMARY))
        comparisons.extend(dict(contrast=c, epochs=e, weight=w, left=left, right=right) for c, left, right in pairs)
    return models, comparisons


SYSTEMS, COMPARISONS = _design()


def _content(data):
    return (json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()


def _registration():
    ledger, reg = verified_ledger(FROZEN, require_frozen=True)
    paths = ["scripts/" + module + ".py" for module in (
        "experiment_f", "f_predictions", "seed_statistics", "paired_statistics", "bootstrap_metrics",
        "c_inputs", "c_statistics", "reliability_events", "reproduce", "campaign_predictions",
        "c3_predictions", "c4_predictions", "c5_predictions", "c7_predictions", "d21_blocks",
        "verify_analysis_snapshot", "check_campaign_progress", "controlled_campaign",
        "review_split_inputs", "run_bootstrap_pilot")]
    paths += ["research/configs/experiments/paper.yaml", "research/data.py", "research/splits.py",
              "research/evaluation.py", "research/registry.py", "research/preprocessing.py", "research/frozen.py",
              "research/methods/neural.py", "research/methods/postprocessing.py"]
    return {"experiment": "F", "report_version": 1, "analysis_version": reg["plan"]["version"],
            "analysis_snapshot": reg["snapshot"], "manifest_id": reg["manifest_id"],
            "gates_sha256": sha256(_content(ledger)).hexdigest(),
            "report_code_sha256": {p: sha256((ROOT / p).read_bytes()).hexdigest() for p in paths},
            "primary": PRIMARY, "split": "s0", "split_seed": 2000, "prediction_seed": 3000,
            "training_seeds": list(SEEDS), "encoding": "onehot", "include_protected": True,
            "view": "fixed_test", "resampling_unit": "training seed",
            "conditioning": "Fixed s0 training, validation and test rows, fixed recipe and prediction seed",
            "bootstrap": {"replicates": 10000, "seed": 4000, "rng": "NumPy PCG64", "confidence_level": .95,
                          "interval_method": "pointwise percentile, linear interpolation",
                          "single": "Completed training seeds of the system",
                          "matched": "Left minus right on common completed training seeds",
                          "undefined": "An undefined sampled metric invalidates its draw. Log-DI requires positive rates throughout."},
            "reliability": {"margin": .02, "interval": "pointwise Wilson 95% over evaluable training seeds",
                            "thresholding": "Exact ratios from the registered confusion counts"}}


def _priors(folder, ds, common):
    a, a_id = c_inputs.linked(folder, ds, "A", common)
    stem = f"{ds}-c"
    md = (folder / f"{stem}.md").read_text("utf-8")
    names = set(re.findall(r"\]\((" + stem + r"-[a-f0-9]{16}\.json)\)", md))
    if len(names) != 1:
        raise ValueError(f"Expected one linked Experiment C report for {ds}")
    filename, = names
    data = (folder / filename).read_bytes()
    digest = sha256(data).hexdigest()
    c = json.loads(data)
    if (filename != f"{stem}-{digest[:16]}.json" or c["dataset"] != ds or c["experiment"] != "C"
            or c["training_seeds"] != list(SEEDS) or c["split_seeds"] != list(range(2000, 2010))
            or c["overlap_checks"]["A"] != a_id
            or any(c[k] != common[k] for k in ("manifest_id", "gates_sha256", "analysis_snapshot", "prediction_seed"))):
        raise ValueError(f"Incompatible Experiment C evidence for {ds}")
    return a, c, {"A": a_id, "C": {"file": filename, "sha256": digest}}


def _check_cell(seed, runs, inputs, attempts, binding, anchor):
    if (set(inputs) != set(SYSTEMS) or not runs or
            runs.keys() != {n for n, i in inputs.items() if i["prediction_status"] == "completed"}):
        raise ValueError(f"Incomplete F roster or missing completed prediction at {seed}")
    for n, i in inputs.items():
        if ((i["training_seed"], i["split_seed"], i["system"]) != (seed, 2000, n)
                or i["prediction_status"] not in ("completed", "failed", "blocked")):
            raise ValueError(f"Unexpected F assignment for {n} at {seed}")
        for k in ("fit_run_id", "prediction_run_id"):
            if i[k] in attempts:
                raise ValueError(f"Attempt reused across F systems or assignments at {seed}")
            attempts.add(i[k])
        if "parent" in SYSTEMS[n]:
            parent = inputs[SYSTEMS[n]["parent"]]
            if any(i["parent_" + k] != parent[k] for k in
                   ("fit_run_id", "fit_node_id", "prediction_run_id", "prediction_node_id")):
                raise ValueError(f"Wrong fitted parent for {n} at {seed}")
        if n in runs:
            run = runs[n]
            if (run.run_id != i["prediction_run_id"] or run.block_id != seed or len(run.decisions) != binding["test_rows"]
                    or any(not np.array_equal(getattr(run, k), getattr(anchor, k))
                           for k in ("observation_ids", "entity_ids", "groups", "y_true"))):
                raise ValueError(f"Misaligned test population or receipt for {n} at {seed}")


def _collect(ds, blocks, a, c, attempts):
    inputs, observed, evaluated, semantics = ({n: {} for n in SYSTEMS} for _ in range(4))
    scores, decisions = ({n: set() for n in SYSTEMS} for _ in range(2))
    anchor = None
    for seed in SEEDS:
        block = next(blocks, None)
        if block is None or block[:2] != (ds, seed):
            raise ValueError(f"Expected one ordered F assignment for {ds} at {seed}")
        _, _, runs, receipts, binding = block
        if binding != c["splits"]["2000"] or any(a[k] != v for k, v in binding.items()):
            raise ValueError(f"F split differs from A or C for {ds}")
        if anchor is None:
            anchor = next(iter(runs.values()), None)
        _check_cell(seed, runs, receipts, attempts, binding, anchor)
        for n, i in receipts.items():
            if n in SHARED:
                prior = SHARED[n]
                normalized = {**i, "system": prior}
                c_inputs._shared_receipt(normalized, a["inputs"][prior][str(seed)])
                c_inputs._shared_receipt(normalized, c["inputs"][prior]["2000"][str(seed)])
            inputs[n][seed] = i
            if n not in runs:
                evaluated[n][seed] = events.unavailable(i)
                continue
            run = runs[n]
            observed[n][seed] = reproduce.observed_endpoints([run])[seed]
            evaluated[n][seed] = events.evaluate_run(run)
            semantics[n][seed] = run.score_semantics
            scores[n].add(np.asarray(run.scores, dtype=np.float64).tobytes())
            decisions[n].add(np.asarray(run.decisions, dtype=np.int8).tobytes())
    stability = {n: {"training_seeds_observed": len(observed[n]), "distinct_decision_vectors": len(decisions[n]),
                     "distinct_score_vectors": len(scores[n]), "training_seed_insensitivity_verified": False}
                 for n in SYSTEMS}
    return binding, inputs, observed, evaluated, semantics, stability


def _submit(pool, inputs, observed, evaluated, semantics, stability):
    systems, comparisons, jobs = {}, [], []
    for name, spec in SYSTEMS.items():
        counts = c5_predictions._counts(list(inputs[name].values()))
        flags = events.system_events(inputs[name], evaluated[name], stability[name])
        if flags["completed"] != counts["completed"] or counts["completed"] != len(observed[name]):
            raise ValueError(f"Inconsistent F system count for {name}")
        row = {**spec, "pairing": "single", "accounting": counts, "completed_seeds": sorted(observed[name]),
               "excluded": {s: v for s, v in evaluated[name].items() if s not in observed[name]},
               "stability": stability[name], "score_semantics": semantics[name],
               "events": {k: flags[k] for k in (*events.FLAGS, "fit_failure", "prediction_failure")},
               "di_rate_cases": seed_statistics.di_rate_cases(observed[name])}
        systems[name] = row
        jobs.append((row, pool.submit(seed_statistics.endpoints, SEEDS, observed[name])))
    for spec in COMPARISONS:
        left, right = spec["left"], spec["right"]
        common = sorted(observed[left].keys() & observed[right].keys())
        excluded = {s: {n: evaluated[n][s] for n in (left, right) if s not in observed[n]}
                    for s in SEEDS if s not in common}
        row = {**spec, "pairing": "matched", "paired_seeds": common, "excluded": excluded,
               "valid_only_due_to_run_failures": bool(excluded),
               "events": events.paired_events(evaluated[left], evaluated[right])}
        comparisons.append(row)
        jobs.append((row, pool.submit(seed_statistics.endpoints, SEEDS, observed[left], observed[right])))
    return {"systems": systems, "comparisons": comparisons}, jobs


def _check_overlap(result, a, c):
    """F shares four systems and four comparisons with A and the s0 row of C."""
    rows = []
    for name, prior in SHARED.items():
        f = result["systems"][name]
        if any(c["systems"][prior]["stability"][0][k] != f["stability"][k]
               for k in ("training_seeds_observed", "distinct_score_vectors", "distinct_decision_vectors")):
            raise ValueError(f"Stability counts differ from C for {name}")
        rows.append((f, a["systems"][prior], c["systems"][prior]))
    for f in result["comparisons"]:
        if f["left"] not in SHARED or f["right"] not in SHARED:
            continue
        pair = SHARED[f["left"]], SHARED[f["right"]]
        old = []
        for report in (a, c):
            record, = [r for r in report["comparisons"] if (r["left"], r["right"]) == pair]
            old.append(record)
        rows.append((f, *old))
    if len(rows) != 8:
        raise ValueError("Incomplete F overlap with A and C")
    for current, prior_a, prior_c in rows:
        for key in prior_c["events"]:
            f_event = current["events"][key]
            for event in (prior_a[key], prior_c["events"][key]["by_split"][0]):
                if (set(f_event["positive_seeds"]) != set(SEEDS).intersection(event["positive_seeds"])
                        or set(map(int, f_event["excluded"])) != set(SEEDS).intersection(map(int, event["excluded"]))):
                    raise ValueError(f"F {key} trials differ from A or C")
        for key in reproduce.HEADLINES:
            row = prior_c["endpoints"][key]["matrix"][0]
            for seed, expected in zip(SEEDS, row, strict=True):
                value = current["endpoints"][key]["block_values"][str(seed)]
                if ((value is None) != (expected is None)
                        or (value is not None and not isclose(value, expected, abs_tol=1e-14, rel_tol=0))):
                    raise ValueError(f"F {key} differs from the s0 row of C at {seed}")


def generate(store, output_dir, prior_dir, *, workers=4, recompute=False):
    from scripts.f_predictions import iter_f_cells

    common = _registration()
    output_dir.mkdir(parents=True, exist_ok=True)
    print("Checking Experiment F campaign attempts", flush=True)
    blocks = iter_f_cells(store, DATASETS, workers=workers)
    attempts, pending, reports = set(), {}, {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for ds in DATASETS:
            a, c, sources = _priors(prior_dir, ds, common)
            split, inputs, *data = _collect(ds, blocks, a, c, attempts)
            binding = json.loads(_content({**common, **split, "dataset": ds, "inputs": inputs, "overlap": sources}))
            if not recompute:
                cached, filename = reproduce.existing_evidence(output_dir, f"{ds}-f", binding)
                if cached is not None:
                    _check_overlap(cached, a, c)
                    reports[ds] = cached, filename
                    print(ds, "verified and reused", flush=True)
                    continue
            pending[ds] = binding, a, c, _submit(pool, inputs, *data)
            print(ds, "520 attempts verified, computing 26 system means and 39 comparisons", flush=True)
        if next(blocks, None) is not None or len(attempts) != 2080:
            raise ValueError("Unexpected Experiment F campaign inventory")
        for ds, (binding, a, c, (result, jobs)) in pending.items():
            for row, future in jobs:
                row["endpoints"] = future.result()
            content = _content({**binding, **result})
            report = json.loads(content)
            _check_overlap(report, a, c)
            if (store / ".executor-lease").exists() or common != _registration():
                raise ValueError("Analysis sources changed or campaign execution resumed")
            filename = f"{ds}-f-{sha256(content).hexdigest()[:16]}.json"
            reproduce.atomic_write(output_dir / filename, content)
            reports[ds] = report, filename
            print(ds, "estimates and A/C checks complete", flush=True)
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
        from scripts.f_tables import publish
        print(publish(reports, args.output_dir).resolve())
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Experiment F analysis failed: {exc}\n")


if __name__ == "__main__":
    main()
