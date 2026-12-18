"""Reproduce the registered D21 COMPAS sensitivity for Experiments A and B without refitting."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from research.run import configure_cpu

if __name__ == "__main__":
    configure_cpu(6)

from scripts import d21_cohort, d21_results, reliability_a, reproduce
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


PAIRS = {(c, tag): reproduce.arm_labels(c, tag)[0] for c, tags in reliability_a.TAGS.items() for tag in tags}
SYSTEMS = {name for pair in PAIRS.values() for name in pair}


def _binding(account, cohort, gates):
    evidence = cohort.evidence
    expected = {key: evidence[key] for key in ("manifest_id", "split_manifest_id", "split_sha256")}
    n = evidence["full"]["row_count"]
    expected.update(gates_sha256=gates, test_rows=n, test_entities=n)
    if any(account[k] != v for k, v in expected.items()):
        raise ValueError("D21 split or campaign differs from the verified prediction inputs")


def _experiment_a(store, cohorts, gates):
    """Reuse all A lineage checks and reconcile common receipts before evaluating either cohort."""
    data = {"inputs": {}, "values": {}, "stability": {}}
    runs, seen = {}, set()
    for contrast, (dataset, tag, left, right, account) in reliability_a.comparisons(store, ["compas"]):
        _binding(account, cohorts[2000], gates)
        key = contrast, tag
        if (dataset != "compas" or key in seen or set(account["arms"]) != set(PAIRS[key])
                or account["paired_seeds"] != list(reliability_a.SEEDS) or account["excluded_seeds"]):
            raise ValueError(f"Unexpected or incomplete COMPAS A contrast {key}")
        seen.add(key)
        for name, arm in zip(PAIRS[key], (left, right)):
            reliability_a._record_arm(data, name, arm, account)
            runs.setdefault(name, {run.block_id: run for run in arm})
    if seen != PAIRS.keys():
        raise ValueError("Incomplete COMPAS A contrast inventory")
    return d21_results.analyze("A", runs, data["inputs"], cohorts, PAIRS,
                               stability=data["stability"], full_values=data["values"])


def _experiment_b(store, cohorts, gates, shared):
    from scripts.d21_blocks import iter_b_blocks

    runs, inputs = {name: {} for name in SYSTEMS}, {name: {} for name in SYSTEMS}
    seen = set()
    for seed, block, receipts, binding in iter_b_blocks(store):
        if seed in seen or seed not in cohorts or block.keys() != SYSTEMS or receipts.keys() != SYSTEMS:
            raise ValueError("Unexpected D21 split or incomplete COMPAS B inventory")
        _binding(binding, cohorts[seed], gates)
        seen.add(seed)
        for name in SYSTEMS:
            item = receipts[name]
            if seed == 2000:
                a = shared[name][1000]
                if any(a[key] != item[key] for key in ("prediction_node_id", "prediction_run_id", "predictions_sha256")):
                    raise ValueError(f"{name} does not reuse the same s0/m0 attempt in A and B")
            runs[name][seed], inputs[name][seed] = block[name], item
    if seen != cohorts.keys():
        raise ValueError("Missing COMPAS B splits")
    return d21_results.analyze("B", runs, inputs, cohorts, PAIRS)


def _code():
    modules = ("d21", "d21_results", "d21_table", "d21_cohort", "d21_blocks", "bootstrap_metrics")
    paths = [f"scripts/{m}.py" for m in modules]
    paths += ["research/registry.py", "research/configs/experiments/paper.yaml", "research/data.py",
              "research/splits.py", "research/evaluation.py", "research/configs/datasets/compas.yaml"]
    return {**reliability_a._code_digests(), **{p: sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}}


def build(store):
    code = _code()
    ledger, registration = verified_ledger(FROZEN, require_frozen=True)
    gates = sha256((json.dumps(ledger, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()).hexdigest()
    cohorts = d21_cohort.load_cohorts()
    if sorted(cohorts) != list(range(2000, 2010)) or len(PAIRS) != 39 or len(SYSTEMS) != 32:
        raise ValueError("D21 needs ten COMPAS splits, 32 systems and 39 main contrasts")
    print("D21 source join and split identities verified. Checking A.", flush=True)
    a = _experiment_a(store, cohorts, gates)
    print("A fixed-test estimates complete. Checking B.", flush=True)
    b = _experiment_b(store, cohorts, gates, a["inputs"])
    if code != _code() or (store / ".executor-lease").exists():
        raise ValueError("D21 code changed or campaign execution started during analysis")
    return {"report_version": 1, "dataset": "compas", "sensitivity": "D21",
            "manifest_id": registration["manifest_id"], "gates_sha256": gates,
            "analysis_version": registration["plan"]["version"], "analysis_snapshot": registration["snapshot"],
            "report_code_sha256": code, "prediction_seed": 3000, "sampler_seed": 5000,
            "primary": "full", "restriction": "test only, compas_screening_date <= 2014-04-01, no refits",
            "sign_rule": "Opposite nonzero signs of exact mean paired differences from evaluator counts",
            "bootstrap": {"seed": 4000, "replicates": 10000, "rng": "NumPy PCG64", "confidence_level": 0.95,
                          "interval_method": "pointwise percentile, linear interpolation",
                          "contrast_pairing": "matched", "system_pairing": "single",
                          "A": "fixed_test, sorted training seeds for pairs and sorted run IDs for systems",
                          "B": "sorted split seeds for pairs and systems, training seed 1000"},
            "cohorts": {s: cohort.evidence for s, cohort in cohorts.items()}, "experiments": {"A": a, "B": b}}


def write(report, output_dir):
    from scripts.d21_table import render

    content = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    filename = f"compas-d21-{sha256(content).hexdigest()[:16]}.json"
    # Render from the serialized form so block keys and row order are reproducible from the JSON.
    table = render(json.loads(content), filename)
    output_dir.mkdir(parents=True, exist_ok=True)
    reproduce.atomic_write(output_dir / filename, content)
    path = output_dir / "compas-d21.md"
    reproduce.atomic_write(path, table.encode())
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-results", type=Path, default=ROOT / "artifacts/campaign")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/tables")
    args = parser.parse_args(argv)
    try:
        report = build(args.from_results)
        for name, experiment in report["experiments"].items():
            print(name, experiment["reversal_counts"])
        print(write(report, args.output_dir).resolve())
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"D21 analysis failed: {exc}\n")


if __name__ == "__main__":
    main()
