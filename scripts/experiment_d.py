"""Experiment D. Reconstruct the paired 2 × 2 representation design from saved predictions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from research.run import configure_cpu

if __name__ == "__main__":
    configure_cpu(1)

import numpy as np

from scripts import b_predictions, b_statistics as stats, c_inputs, experiment_b as b
from scripts import reliability_events as events, reproduce
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


DATASETS, SPLITS = b.DATASETS, b.SPLITS
PAIRS = {key: arms for key, arms in b.PAIRS.items() if key[0].startswith("C")}
SYSTEMS = tuple(dict.fromkeys(name for arms in PAIRS.values() for name in arms))
GUARDS = tuple(n for n in SYSTEMS if n.startswith("Guard["))
REFERENCE = "onehot-in"
ALTERNATIVES = ("onehot-out", "ordinal-in", "ordinal-out")
CONDITIONS = (REFERENCE, *ALTERNATIVES)
# Each adjacent change is expressed as the first condition minus the second.
EDGES = (("onehot-out", "onehot-in"), ("ordinal-out", "ordinal-in"),
         ("ordinal-in", "onehot-in"), ("ordinal-out", "onehot-out"))


def _code():
    extra = ("scripts/experiment_d.py", "scripts/d_predictions.py", "scripts/c_inputs.py",
             "scripts/c_statistics.py", "research/preprocessing.py")
    return {**b._code(), **{p: sha256((ROOT / p).read_bytes()).hexdigest() for p in extra}}


def _content(data):
    return (json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _check_block(s, runs, receipts, binding, attempts, populations):
    """All four conditions must refer to exactly the same ordered test population on a split."""
    if receipts.keys() != set(SYSTEMS) or not runs or runs.keys() != {
            n for n, item in receipts.items() if item["prediction_status"] == "completed"}:
        raise ValueError(f"Unexpected D roster or completed runs at {s}")
    anchor = next(iter(runs.values()))
    fields = ("observation_ids", "entity_ids", "y_true", "groups")
    expected = populations.setdefault(s, tuple(getattr(anchor, k) for k in fields))
    for name, item in receipts.items():
        if ((item["system"], item["training_seed"], item["split_seed"]) != (name, 1000, s)
                or item["prediction_status"] not in ("completed", "blocked", "failed")
                or ("fit_run_id" in item) == (name in GUARDS)):
            raise ValueError(f"Incompatible assignment for {name} at {s}")
        for key in ("prediction_run_id", "fit_run_id"):
            if key in item:
                if item[key] in attempts:
                    raise ValueError(f"Duplicate D attempt for {name} at {s}")
                attempts.add(item[key])
        if name in runs:
            run = runs[name]
            if (run.run_id != item["prediction_run_id"] or run.block_id != s
                    or len(run.decisions) != binding["test_rows"]
                    or any(not np.array_equal(getattr(run, k), v) for k, v in zip(fields, expected))):
                raise ValueError(f"Misaligned D prediction for {name} at {s}")


def _collect(ds, condition, blocks, prior, attempts, populations, store):
    inputs, observed, evaluated, semantics = ({n: {} for n in SYSTEMS} for _ in range(4))
    for s in SPLITS:
        block = next(blocks, None)
        if block is None or block[:3] != (ds, condition, s):
            raise ValueError(f"Expected one ordered D block for {ds} {condition} {s}")
        _, _, _, runs, receipts, binding = block
        if binding != prior["splits"][str(s)]:
            raise ValueError(f"{ds} {condition} {s}: split binding differs from B")
        _check_block(s, runs, receipts, binding, attempts, populations)
        if condition == REFERENCE:
            from scripts.d_predictions import verify_representation
            verify_representation(store, condition, receipts)
        for n, item in receipts.items():
            inputs[n][s] = item
            if n not in runs:
                evaluated[n][s] = events.unavailable(item)
                continue
            run = runs[n]
            semantics[n][s] = run.score_semantics
            observed[n][s] = reproduce.observed_endpoints([run])[s]
            evaluated[n][s] = events.evaluate_run(run)
    if condition == REFERENCE and json.loads(_content(inputs)) != {n: prior["inputs"][n] for n in SYSTEMS}:
        raise ValueError(f"{ds}: D reference inputs differ from the published B attempts")
    return inputs, observed, evaluated, semantics


def _pair(exclusions):
    return {"pairing": "matched", "paired_splits": [s for s in SPLITS if s not in exclusions],
            "excluded": exclusions, "valid_only_due_to_run_failures": bool(exclusions)}


def _within(inputs, observed, evaluated, semantics, submit):
    """B's main family, including the four active guards. OFF is the raw CEO(ADB) row."""
    systems, policies, comparisons = {}, {}, []
    for n in SYSTEMS:
        row = b._system(inputs[n], observed[n], evaluated[n], semantics[n])
        systems[n] = row
        if n in GUARDS:
            policies[n] = stats.policy_events(n, inputs, evaluated)
        submit(row, observed[n])
    for (contrast, tag), (a, z) in PAIRS.items():
        excluded = {s: {n: evaluated[n][s] for n in (a, z) if s not in observed[n]}
                    for s in SPLITS if s not in observed[a] or s not in observed[z]}
        row = dict(contrast=contrast, tag=tag, left=a, right=z, **_pair(excluded),
                   events=stats.paired_events(evaluated[a], evaluated[z]))
        comparisons.append(row)
        submit(row, observed[a], observed[z])
    return {"systems": systems, "policies": policies, "comparisons": comparisons}


def _change(left, right):
    """Resample two split-indexed contrasts together, keeping only four-arm intersections."""
    shared = sorted(set(left["paired_splits"]) & set(right["paired_splits"]))
    endpoints = {}
    for key in reproduce.HEADLINES:
        columns = []
        for row in (left, right):
            e = row["endpoints"][key]
            columns.append({s: {key: {"value": e["block_values"][s], "reason": e["undefined_reasons"].get(s)}}
                            for s in shared})
        result = stats._endpoint(key, columns)
        valid = [s for s in shared if result["block_values"][s] is not None]
        for field, column in zip(("condition_mean_matched", "reference_mean_matched"), columns):
            result[field] = mean(column[s][key]["value"] for s in valid) if valid else None
        endpoints[key] = result
    return endpoints


def _between(conditions, observed, submit):
    edges, differences = [], []
    for c, ref in EDGES:
        for n in SYSTEMS:
            excluded = _exclusions(c, ref, conditions[c]["systems"][n], conditions[ref]["systems"][n])
            row = dict(condition=c, reference=ref, left=n, **_pair(excluded))
            edges.append(row)
            submit(row, observed[c][n], observed[ref][n])
    for c in ALTERNATIVES:
        for alt, primary in zip(conditions[c]["comparisons"], conditions[REFERENCE]["comparisons"], strict=True):
            fields = {k: alt[k] for k in ("contrast", "tag", "left", "right")}
            if any(primary[k] != v for k, v in fields.items()):
                raise ValueError("Mismatched comparison for difference-in-differences")
            excluded = _exclusions(c, REFERENCE, alt, primary)
            differences.append(dict(condition=c, reference=REFERENCE, **fields, **_pair(excluded)))
    return edges, differences


def _exclusions(c, ref, a, b):
    return {s: {k: row["excluded"][s] for k, row in ((c, a), (ref, b)) if s in row["excluded"]}
            for s in SPLITS if s in a["excluded"] or s in b["excluded"]}


def _complete(result, jobs):
    for row, future in jobs:
        row["endpoints"] = future.result()
    by_key = {(c, row["contrast"], row["tag"]): row for c, condition in result["conditions"].items()
              for row in condition["comparisons"]}
    for row in result["differences"]:
        key = row["contrast"], row["tag"]
        row["endpoints"] = _change(by_key[row["condition"], *key], by_key[REFERENCE, *key])
        for e in row["endpoints"].values():
            if e["descriptives"]["completed"] != len(row["paired_splits"]):
                raise ValueError("Four-arm count disagrees with completed blocks")


def _check_reference(result, prior):
    reference = result["conditions"][REFERENCE]
    expected = {"systems": {n: prior["systems"][n] for n in SYSTEMS},
                "policies": {n: prior["policies"][n] for n in GUARDS},
                "comparisons": [r for r in prior["comparisons"] if r["contrast"].startswith("C")]}
    for section in expected:
        if reference[section] != expected[section]:
            raise ValueError(f"Experiment D reference {section} differ from B")


def _analyze(cells, pool):
    jobs = []

    def submit(row, *args):
        jobs.append((row, pool.submit(stats.endpoints, *args)))

    conditions = {c: _within(*cells[c], submit) for c in CONDITIONS}
    edges, differences = _between(conditions, {c: cells[c][1] for c in CONDITIONS}, submit)
    return {"conditions": conditions, "edges": edges, "differences": differences}, jobs


def _common():
    ledger, reg = verified_ledger(FROZEN, require_frozen=True)
    gates = sha256((json.dumps(ledger, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()).hexdigest()
    return {"experiment": "D", "report_version": 1, "analysis_version": reg["plan"]["version"],
            "analysis_snapshot": reg["snapshot"], "manifest_id": reg["manifest_id"], "gates_sha256": gates,
            "report_code_sha256": _code(), "training_seed": 1000, "prediction_seed": 3000, "sampler_seed": 5000,
            "split_seeds": list(SPLITS), "resampling_unit": "split", "reference": REFERENCE,
            "design": {c: {"encoding": c.split("-")[0], "include_protected": c.endswith("-in")} for c in CONDITIONS},
            "conditioning": "Fixed training and prediction seeds, finite dataset and overlapping partitions",
            "bootstrap": {"replicates": 10000, "seed": 4000, "rng": "NumPy PCG64", "confidence_level": .95,
                          "interval_method": "pointwise percentile, linear interpolation",
                          "single": "Mean over completed splits of one system",
                          "matched": "Within condition left minus right. Edges and contrast changes use condition minus reference.",
                          "undefined": "Any sampled undefined split invalidates the draw. Log-DI requires positive rates throughout."},
            "reliability": "Descriptive split frequencies. Exact confusion ratios and 0.02 margin."}


def generate(store, output_dir, prior_dir, *, workers=5, recompute=False):
    from scripts.d_predictions import iter_d_blocks

    common = _common()
    output_dir.mkdir(parents=True, exist_ok=True)
    print("Verifying the Experiment B reference and three D alternatives", flush=True)
    base = ((ds, REFERENCE, *args) for ds, *args in b_predictions.iter_b_blocks(store, DATASETS))
    others = iter_d_blocks(store, DATASETS, workers=workers)
    attempts, pending, reports = set(), {}, {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for ds in DATASETS:
            prior, source = c_inputs.linked(prior_dir, ds, "B", common)
            populations = {}
            cells = {c: _collect(ds, c, base if c == REFERENCE else others, prior, attempts, populations, store)
                     for c in CONDITIONS}
            if len({v["split_manifest_id"] for v in prior["splits"].values()}) != 10:
                raise ValueError(f"{ds}: expected ten distinct split identities")
            binding = json.loads(_content({**common, "dataset": ds, "experiment_b": source, "splits": prior["splits"],
                                           "inputs": {c: cells[c][0] for c in CONDITIONS}}))
            if not recompute:
                record, filename = reproduce.existing_evidence(output_dir, f"{ds}-d", binding)
                if record is not None:
                    _check_reference(record, prior)
                    reports[ds] = record, filename
                    print(ds, "verified and reused", flush=True)
                    continue
            pending[ds] = binding, prior, _analyze(cells, pool)
            print(ds, "2,400 attempts verified, computing split estimates", flush=True)
        if next(base, None) or next(others, None) or len(attempts) != 9600:
            raise ValueError("Unexpected Experiment D campaign inventory")
        for ds, (binding, prior, (result, jobs)) in pending.items():
            _complete(result, jobs)
            if _common() != common or (store / ".executor-lease").exists():
                raise ValueError("Analysis inputs changed or campaign execution resumed")
            content = _content({**binding, **result})
            record = json.loads(content)
            _check_reference(record, prior)
            filename = f"{ds}-d-{sha256(content).hexdigest()[:16]}.json"
            reproduce.atomic_write(output_dir / filename, content)
            reports[ds] = record, filename
            print(ds, "estimates and B agreement verified", flush=True)
    if _common() != common or (store / ".executor-lease").exists():
        raise ValueError("Analysis inputs changed or campaign execution resumed")
    return {ds: reports[ds] for ds in DATASETS}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-results", type=Path, default=ROOT / "artifacts/campaign")
    parser.add_argument("--prior-dir", type=Path, default=ROOT / "paper/tables")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/tables")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args(argv)
    try:
        reports = generate(args.from_results, args.output_dir, args.prior_dir,
                           workers=args.workers, recompute=args.recompute)
        from scripts.d_tables import publish
        print(publish(reports, args.output_dir).resolve())
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Experiment D analysis failed: {exc}\n")


if __name__ == "__main__":
    main()
