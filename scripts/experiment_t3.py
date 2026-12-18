"""Rebuild T3 from the frozen fixture, linked A/B/D analyses and saved campaign artifacts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from research.run import configure_cpu

if __name__ == "__main__":
    configure_cpu(1)

from research.registry import CORE, PARENTS
from scripts import experiment_a_f1 as f1, t3_pairs, t3_weights
from scripts.experiment_a_f1 import DATASETS, SEEDS, _content
from scripts.reproduce import atomic_write
from scripts.t3_pairs import SPLITS
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


CELLS = {(2000, m) for m in SEEDS} | {(s, 1000) for s in SPLITS}
FIT_KEYS = {(s, m, n) for s, m in CELLS for n in PARENTS}
LINK_KEYS = {(s, m, n) for s, m in CELLS for n in CORE}


def _registration():
    prior = f1._registration()
    _, reg = verified_ledger(FROZEN, require_frozen=True)
    scripts = ("experiment_t3", "t3_pairs", "t3_weights", "t3_fixture", "t3_scores", "t5_lineage",
               "f1_tables", "b_statistics", "d21_blocks", "compare_portable_fixture", "verify_repeatability",
               "validate_full_recipes", "validate_reference_environment")
    sources = {**prior["report_code_sha256"], **reg["code_and_config_sha256"],
               **{f"scripts/{m}.py": sha256((ROOT / "scripts" / (m+".py")).read_bytes()).hexdigest() for m in scripts}}
    out = {k: prior[k] for k in ("analysis_version", "analysis_snapshot", "manifest_id", "gates_sha256",
                                 "include_protected", "encoding", "prediction_seed", "sampler_seed")}
    bootstrap = {**prior["bootstrap"], "resampling_unit": {"A": "paired training seeds", "B": "paired splits"},
                 "conditioning": {"A": "s0 and fixed sampling draws, original fits at p0",
                                  "B": "Finite dataset and partition mechanism, overlapping test sets"}}
    return {**out, "table": "T3", "report_version": 1, "report_code_sha256": sources,
            "environment_id": reg["environment_id"], "bootstrap": bootstrap,
            "eg_weight_spread_tolerance": t3_weights.SPREAD_TOL,
            "experiments": {"A": {"training_seeds": list(SEEDS), "split_seed": 2000},
                            "B": {"training_seed": 1000, "split_seeds": list(SPLITS)}}}, prior


def _index(rows, field, expected):
    indexed = {(r["split_seed"], r["training_seed"], r[field]): r for r in rows}
    if len(indexed) != len(rows) or indexed.keys() != expected:
        raise ValueError(f"T3 missing or duplicate {field} assignment")
    return indexed


def _cross_check(fixture, weights, evidence, a, b):
    """Make sure the fixture, campaign inputs, outputs and child receipts describe the same paths."""
    if fixture["implementation"]["adb_class_sha256"] != t3_weights.ADB_IMPLEMENTATION:
        raise ValueError("Different ADB implementation in fixture and campaign")
    fits = _index(weights["fits"], "system", FIT_KEYS)
    links = _index(evidence["parent_links"], "parent", LINK_KEYS)
    seen = set()
    for key, fit in fits.items():
        split, seed, name = key
        receipt = a["inputs"][name][str(seed)] if split == 2000 else b["inputs"][name][str(split)]
        if (fit["fit_run_id"] != receipt["fit_run_id"] or fit["fit_run_id"] in seen
                or fit.get("fit_predictions_sha256", receipt["predictions_sha256"]) != receipt["predictions_sha256"]):
            raise ValueError(f"T3 fit and p0 output differ at {key}")
        seen.add(fit["fit_run_id"])
        if key in links:
            link = links[key]
            if any(link[k] != receipt[k] for k in ("fit_run_id", "prediction_run_id", "predictions_sha256")):
                raise ValueError("T3 child does not identify this parent output")
            ceo, to = link["CEO"], link["TO"]
            if (to["prediction_status"] != "completed" or ceo["prediction_status"] == "completed"
                    and ceo["scored_validation_sha256"] != to["scored_validation_sha256"]):
                raise ValueError("Inconsistent validation inputs")
    for exp, n in (("A", 30), ("B", 10), ("unique", 39)):
        counts = weights["counts"][exp]
        if (counts["by_system"] != dict.fromkeys(PARENTS, n) or counts["fits"] != n*len(PARENTS)
                or any(v["paired_fits"] != n or v["estimator_pairs_differing"] for v in counts["families"].values())):
            raise ValueError("Inconsistent A/B weight coverage")


def generate(store, prior_dir, output_dir):
    from scripts import t3_fixture
    reg, prior = _registration()
    fixture = t3_fixture.verify()
    if fixture["environment_id"] != reg["environment_id"]:
        raise ValueError("Different environment in T3 fixture")
    print("Verified synthetic fixture and installed source", flush=True)
    reports = {}
    with ThreadPoolExecutor(max_workers=1) as pool:
        for ds in DATASETS:
            inputs = f1._priors(prior_dir, ds, prior)
            a, b = inputs[:2]
            print(ds, "verifying weights, scores, matched pairs and draws", flush=True)
            future = pool.submit(t3_pairs.verify, store, prior_dir, ds, inputs, prior)
            weights = t3_weights.check(store, ds, a, b)
            evidence = future.result()
            _cross_check(fixture, weights, evidence, a, b)
            data = _content({**reg, "dataset": ds, "fixture": fixture, "weight_audit": weights, **evidence})
            reports[ds] = json.loads(data), f"{ds}-t3-{sha256(data).hexdigest()[:16]}.json"
            print(ds, "verified 624 fits and 234 postprocessor parents", flush=True)
    if (store / ".executor-lease").exists() or reg != _registration()[0]:
        raise ValueError("T3 sources changed or campaign execution resumed")
    output_dir.mkdir(parents=True, exist_ok=True)
    for report, name in reports.values():
        atomic_write(output_dir / name, _content(report))
    return reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-results", type=Path, default=ROOT / "artifacts/campaign")
    parser.add_argument("--prior-dir", type=Path, default=ROOT / "paper/tables")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/tables")
    args = parser.parse_args(argv)
    try:
        reports = generate(args.from_results, args.prior_dir, args.output_dir)
        from scripts.t3_tables import publish
        print(publish(reports, args.output_dir).resolve())
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"T3 analysis failed: {exc}\n")


if __name__ == "__main__":
    main()
