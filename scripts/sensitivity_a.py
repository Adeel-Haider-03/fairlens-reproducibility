"""Reproduce Experiment A sensitivity S1 and S2 from the frozen campaign, without refitting."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean

from research.run import configure_cpu

if __name__ == "__main__":
    configure_cpu(6)

import numpy as np

from scripts import c6_predictions, campaign_predictions as reader, reproduce, s1_predictions, s2_predictions
from scripts.bootstrap_metrics import ALL_ENDPOINTS
from scripts.paired_statistics import bootstrap_runs
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


ARMS = {"S1": s1_predictions.S1_ARMS, "S2": s2_predictions.S2_ARMS}
VIEWS = {"fixed_test": ALL_ENDPOINTS, "combined": tuple(reproduce.HEADLINES)}


def _check_estimate(observed, estimate, key):
    if (observed is None) != (estimate is None) or (
            observed is not None and not math.isclose(observed, estimate, abs_tol=1e-12)):
        raise ValueError(f"Bootstrap point estimate differs from registered evaluation for {key}")


def _system(label, runs, observed, account):
    """Keep unmatched completions in each marginal, with path evidence from the verified reader."""
    stability = account["seed_stability"][label]
    result = reproduce.system_summary(runs, observed, family=None)
    if any(result["seed_stability"][field] != stability[field]
           for field in ("training_seeds_observed", "distinct_score_vectors", "distinct_decision_vectors")):
        raise ValueError(f"{label} stability disagrees with the saved predictions")
    if stability["training_seed_insensitivity_verified"]:
        policy = account.get("policies", {}).get(label, {})
        if not (policy.get("structural_support_rejection") and policy["fallback"] == "RW-LR"
                and account["fallback_seed_stability"]["RW-LR"]["training_seed_insensitivity_verified"]
                and len(runs) == len(reader.TRAINING_SEEDS)
                and stability["distinct_score_vectors"] == stability["distinct_decision_vectors"] == 1
                and stability["path_evidence"] and stability["sources"]):
            raise ValueError("Seed invariance requires a forced, verified RW-LR fallback")
    result.update(seed_stability=stability, score_semantics="outcome_probability")
    for view in result["views"].values():
        for key, record in view["endpoints"].items():
            desc = result["descriptives"][key]
            expected = desc["mean_on_valid_runs"] if desc["metric_valid"] == len(runs) else None
            _check_estimate(expected, record["estimate"], key)
    return result


def analyze(binding, left, right):
    """Join explicitly by seed, then use the frozen estimator for each registered view."""
    account = binding["accounting"]
    names = binding["left"], binding["right"]
    population = next(iter(left or right), None)
    vectors = () if population is None else (population.observation_ids, population.y_true,
                                             population.groups, population.entity_ids)
    by_seed = []
    for label, runs in zip(names, (left, right)):
        receipts = c6_predictions._receipts_by_seed(account["inputs"], label)
        c6_predictions._check_runs(label, runs, receipts, "outcome_probability", vectors, account["test_rows"])
        if len(runs) != account["arms"][label]["completed"]:
            raise ValueError(f"{label} completed count differs from the campaign")
        by_seed.append({run.block_id: run for run in runs})
    paired = sorted(by_seed[0].keys() & by_seed[1].keys())
    if paired != account["paired_seeds"] or sorted(set(reader.TRAINING_SEEDS) - set(paired)) != account["excluded_seeds"]:
        raise ValueError("Sensitivity pairs disagree with the verified training seeds")
    lhs, rhs = ([arm[s] for s in paired] for arm in by_seed)
    observations = [reproduce.observed_endpoints(runs) for runs in (left, right)]
    views = {}
    if len(paired) >= 2:
        for view, endpoints in VIEWS.items():
            views[view] = bootstrap_runs(lhs, rhs, pairing="matched", view=view, endpoints=endpoints,
                                         replicates=10_000, seed=4000)
    matched = {}
    for key in ALL_ENDPOINTS:
        valid, missing = [], {}
        for seed in paired:
            a, b = (obs[seed][key] for obs in observations)
            if a["value"] is None or b["value"] is None:
                missing[str(seed)] = {names[0]: a["reason"], names[1]: b["reason"]}
            else:
                valid.append((a["value"], b["value"]))
        estimate = mean(a - b for a, b in valid) if valid and not missing else None
        for view in views.values():
            if key in view["endpoints"]:
                _check_estimate(estimate, view["endpoints"][key]["estimate"], key)
        matched[key] = {"estimate": estimate, "matched_pairs": len(paired), "metric_valid_pairs": len(valid),
                        "undefined_pair_reasons": missing,
                        "left_mean_on_valid_pairs": mean(a for a, _ in valid) if valid else None,
                        "right_mean_on_valid_pairs": mean(b for _, b in valid) if valid else None}
    systems = {name: _system(name, arm, obs, account)
               for name, arm, obs in zip(names, (left, right), observations)}
    return {**binding, "matched_endpoints": matched, "headline": {k: matched[k] for k in reproduce.HEADLINES},
            "views": views, "systems": systems,
            "different_test_decisions_seeds": [a.block_id for a, b in zip(lhs, rhs)
                                               if not np.array_equal(a.decisions, b.decisions)],
            "different_test_scores_seeds": [a.block_id for a, b in zip(lhs, rhs)
                                            if not np.array_equal(a.scores, b.scores)]}


def code_digests(contrast):
    # Rendering is repeated on every invocation. Bind the estimates to the numerical and reader code.
    modules = ("sensitivity_a", contrast.lower() + "_predictions", "reproduce", "reliability_events",
               "campaign_predictions", "c3_predictions", "c4_predictions", "c5_predictions", "c6_predictions",
               "c7_predictions", "check_campaign_progress", "review_split_inputs", "run_bootstrap_pilot",
               "controlled_campaign", "verify_analysis_snapshot", "paired_statistics", "bootstrap_metrics")
    paths = [f"scripts/{m}.py" for m in modules] + [
        "research/evaluation.py", "research/policies.py", "research/frozen.py", "research/methods/postprocessing.py"]
    return {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in paths}


def _binding(contrast, dataset, tag, account, registration, code):
    left, right = ARMS[contrast][tag]
    if account["manifest_id"] != registration["manifest_id"] or set(account["arms"]) != {left, right}:
        raise ValueError(f"{dataset} {contrast} {tag} has the wrong campaign or arms")
    # Seed-keyed event maps must use the same keys before and after writing JSON.
    account = json.loads(json.dumps(account, allow_nan=False))
    binding = {"report_version": 1, "experiment": "A", "dataset": dataset, "contrast": contrast, "family": tag,
               "left": left, "right": right, "split": "s0", "prediction_seed": 3000,
               "analysis_version": registration["plan"]["version"], "analysis_snapshot": registration["snapshot"],
               "report_code_sha256": code, "accounting": account,
               "valid_only_due_to_run_failures": bool(account["excluded_seeds"])}
    if account["excluded_seeds"]:
        binding["exclusion_causes"] = reproduce.excluded_pair_causes(account)
    return binding


def generate(store, output_dir, contrast, datasets=reader.DATASETS, *, workers=1, recompute=False):
    """Reverify all selected inputs even on a report-cache hit. Never reuse a changed binding."""
    _, registration = verified_ledger(FROZEN, require_frozen=True)
    code = code_digests(contrast)
    read = s1_predictions.iter_s1_pairs if contrast == "S1" else s2_predictions.iter_s2_pairs
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pending, reports = {}, {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for dataset, tag, left, right, account in read(store, datasets):
            stem = f"{dataset}-a-{contrast.lower()}-{tag}"
            if (dataset, tag) in pending:
                raise ValueError(f"Duplicate comparison {stem}")
            binding = _binding(contrast, dataset, tag, account, registration, code)
            report, evidence = (None, None) if recompute else reproduce.existing_evidence(output_dir, stem, binding)
            job = pool.submit(analyze, binding, left, right) if report is None else None
            pending[dataset, tag] = stem, job, report, evidence
            print(f"{stem} inputs verified", flush=True)
        if pending.keys() != {(d, tag) for d in datasets for tag in ARMS[contrast]}:
            raise ValueError(f"Incomplete {contrast} dataset or contrast inventory")
        for key, (stem, job, report, evidence) in pending.items():
            if job is not None:
                report = job.result()
                if code != code_digests(contrast):
                    raise ValueError("Analysis code changed during computation")
                content = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
                evidence = f"{stem}-{sha256(content).hexdigest()[:16]}.json"
                reproduce.atomic_write(output_dir / evidence, content)
            reports[key] = report, evidence
            print(f"{stem} estimates {'computed' if job else 'reused'}", flush=True)
    from scripts.sensitivity_tables import render_detail, render_overview
    for key, (report, filename) in reports.items():
        stem = pending[key][0]
        reproduce.atomic_write(output_dir / f"{stem}.md", render_detail(report, filename).encode())
    if set(datasets) == set(reader.DATASETS):
        overview = render_overview(contrast, [r for r, _ in reports.values()])
        reproduce.atomic_write(output_dir / f"experiment-a-{contrast.lower()}.md", overview.encode())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contrast", choices=ARMS, help="Default to both S1 and S2")
    parser.add_argument("--dataset", choices=reader.DATASETS, help="Default to all four datasets")
    parser.add_argument("--from-results", type=Path, default=ROOT / "artifacts/campaign")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/tables")
    parser.add_argument("--workers", type=int, default=3, help="Maximum concurrent comparisons (default 3)")
    parser.add_argument("--recompute", action="store_true", help="Ignore previously verified estimates")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("Choose a positive number of workers")
    try:
        for contrast in ([args.contrast] if args.contrast else ARMS):
            generate(args.from_results, args.output_dir, contrast,
                     (args.dataset,) if args.dataset else reader.DATASETS,
                     workers=args.workers, recompute=args.recompute)
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Analysis failed: {exc}\n")


if __name__ == "__main__":
    main()
