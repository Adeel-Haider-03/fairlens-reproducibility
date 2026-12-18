"""Figure F1. Reconstruct all matched Experiment A differences and verify both interval views."""
import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean, stdev

from research.run import configure_cpu

if __name__ == "__main__":
    configure_cpu(1)

import numpy as np

from research.evaluation import evaluate_predictions
from scripts import c_inputs, c6_predictions, f1_inputs, reliability_a, reliability_events as events, reproduce
from scripts.calibration_a import _linked
from scripts.f1_inputs import PAIRS, SEEDS
from scripts.f1_verify import BA, GAP, CombinedCheck
from scripts.paired_statistics import bootstrap_scalar_runs
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


DATASETS = tuple(reproduce.DATASET_NAMES)
VIEWS = ("fixed_test", "combined")


def _content(data):
    return (json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def _registration():
    ledger, reg = verified_ledger(FROZEN, require_frozen=True)
    paths = ["scripts/" + m + ".py" for m in ("experiment_a_f1", "f1_inputs", "f1_verify", "bootstrap_metrics",
                                             "calibration_a", "c_inputs", "c_statistics")]
    paths += ["research/configs/experiments/paper.yaml", "research/artifacts.py", "research/evaluation.py",
              "research/registry.py", "research/data.py", "research/splits.py", "research/preprocessing.py",
              "research/methods/classical.py", "research/methods/neural.py", "research/methods/postprocessing.py",
              "research/campaign_stages.py", "research/frozen.py", "research/policies.py", "research/apply_policies.py"]
    code = {**reliability_a._code_digests(), **{p: sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}}
    return {"experiment": "A", "figure": "F1", "report_version": 1, "analysis_version": reg["plan"]["version"],
            "analysis_snapshot": reg["snapshot"], "manifest_id": reg["manifest_id"],
            "gates_sha256": sha256(_content(ledger)).hexdigest(), "report_code_sha256": code,
            "split": "s0", "split_seed": 2000, "training_seeds": list(SEEDS), "prediction_seed": 3000,
            "sampler_seed": 5000, "encoding": "onehot", "include_protected": True,
            "bootstrap": {"pairing": "matched", "replicates": 10000, "seed": 4000, "rng": "NumPy PCG64",
                          "confidence_level": .95, "interval_method": "pointwise percentile, linear interpolation",
                          "contrast": "left_minus_right", "resampling_unit": "matched training seed",
                          "conditioning": "s0, fitted systems and original guard selections at p0",
                          "fixed_test": "Fixed s0 test rows. Show one value for proven invariant differences.",
                          "combined": "One common stratified draw of rows or whole duplicate blocks per replicate."}}


def stem(ds, contrast, tag):
    return f"{ds}-a-{contrast.lower()}" + ("" if contrast == "C2" else f"-{tag.lower()}")


def _comparisons(r):
    rows = {(x["contrast"], x["tag"]): x for x in r["comparisons"] if x["contrast"].startswith("C")}
    if len(rows) != 39 or rows.keys() != PAIRS.keys() or any(
            (rows[k]["left"], rows[k]["right"]) != pair for k, pair in PAIRS.items()):
        raise ValueError("Unexpected main-family comparison inventory")
    return rows


def _priors(folder, ds, reg):
    a, aid = c_inputs.linked(folder, ds, "A", reg)
    b, bid = c_inputs.linked(folder, ds, "B", reg)
    binding = b["splits"]["2000"]
    if (a["training_seeds"] != list(SEEDS) or a["sampler_seed"] != 5000
            or any(a[k] != v for k, v in binding.items()) or set(a["inputs"]) != f1_inputs.SYSTEMS):
        raise ValueError(f"{ds}: shared A/B identity or seed roster differs")
    for name in a["inputs"]:
        c_inputs._shared_receipt({**a["inputs"][name]["1000"], "split_seed": 2000}, b["inputs"][name]["2000"])
    return a, b, _comparisons(a), _comparisons(b), {"A": aid, "B": bid}


def _check_prior(ds, key, report, accounting, a, reg):
    contrast, tag = key
    if (report["analysis_snapshot"] != reg["analysis_snapshot"] or report["analysis_version"] != reg["analysis_version"]
            or (report["experiment"], report["dataset"], report["split"], report["prediction_seed"]) != ("A", ds, "s0", 3000)
            or (report["contrast"], report["family"]) != key or (report["left"], report["right"]) != PAIRS[key]
            or report["accounting"] != json.loads(_content(accounting))
            or any(accounting[k] != a[k] for k in c6_predictions.CONTEXT)
            or report["valid_only_due_to_run_failures"] != bool(accounting["excluded_seeds"])):
        raise ValueError(f"{ds} {contrast} {tag}: comparison lineage differs from A")
    for i in accounting["inputs"]:
        c_inputs._shared_receipt({**i, "split_seed": 2000}, a["inputs"][i["system"]][str(i["training_seed"])])
    for n in PAIRS[key]:
        summary = report["systems"][n]["seed_stability"]
        proof = a["systems"][n]["seed_stability"]
        if (any(summary[k] != proof[k] for k in ("distinct_score_vectors", "distinct_decision_vectors",
                "training_seeds_observed", "training_seed_insensitivity_verified"))
                or (summary["training_seed_insensitivity_verified"] and not (
                    proof["path_evidence"] and proof["sources"] and summary["path_evidence"] and summary["sources"]
                    and summary["distinct_score_vectors"] == summary["distinct_decision_vectors"] == 1
                    and summary["training_seeds_observed"] == len(SEEDS)))):
            raise ValueError(f"{ds} {n}: inconsistent training-seed stability evidence")


def _fixed(left, right, report, paired):
    """Verify two invariant paths or a guard forced by support to copy its own comparator."""
    if all(report["systems"][n]["seed_stability"]["training_seed_insensitivity_verified"] for n in (left, right)):
        return "invariant paths"
    policy = report["accounting"].get("policy")
    if not (policy and policy["structural_support_rejection"] and right == policy["fallback"]):
        return None
    inputs = report["accounting"]["inputs"]
    lhs, rhs = (c6_predictions._receipts_by_seed(inputs, n) for n in (left, right))
    if list(SEEDS) != paired or any(
            min(lhs[s]["validation_group_counts"].values()) >= policy["threshold"]
            or lhs[s]["selected_role"] != "fallback" or lhs[s]["selected_run_id"] != rhs[s]["prediction_run_id"]
            for s in SEEDS):
        raise ValueError("Unverified guard identity")
    return "forced fallback"


def _metrics(run):
    result = evaluate_predictions(run.y_true, run.decisions, run.groups)
    return {BA: result["overall"]["metrics"][BA]["value"], GAP: result["fairness"][GAP]["value"]}


def _arm(name, runs, a, b, check, cache):
    check.add(name, runs)
    if name not in cache:
        values = {r.block_id: _metrics(r) for r in runs}
        exact = {r.block_id: events.evaluate_run(r) for r in runs}
        items = a["inputs"][name]
        if set(values) != {int(s) for s, i in items.items() if i["prediction_status"] == "completed"}:
            raise ValueError(f"{name}: marginal coverage differs from A")
        for s in SEEDS:
            if s not in exact:
                exact[s] = events.unavailable(items[str(s)])
        for k in (BA, GAP):
            if values.get(1000, {}).get(k) != b["systems"][name]["endpoints"][k]["block_values"]["2000"]:
                raise ValueError(f"{name}: shared s0/m0 {k} differs from B")
        cache[name] = values, exact
    return cache[name]


def _check_views(report, reg, paired, arm_ids):
    if len(paired) < 2:
        if report["views"]:
            raise ValueError("Insufficient pairs for intervals")
        return {}
    samples = {}
    for k in VIEWS:
        v = report["views"][k]
        if (v["view"] != k or v["matched_block_ids"] != paired or v["left_run_ids"] != arm_ids[0]
                or v["right_run_ids"] != arm_ids[1] or any(v[f] != reg["bootstrap"][f] for f in
                    ("contrast", "pairing", "confidence_level", "seed", "rng", "replicates", "interval_method"))):
            raise ValueError(f"Wrong paired run IDs or bootstrap design for {k}")
        samples[k] = v["test_resampling"]
    fixed, combined = (samples[k] for k in VIEWS)
    if (fixed["unit"] != "fixed" or fixed["stratification"] != "fixed"
            or fixed["observed_row_counts"] != combined["observed_row_counts"]
            or any(fixed[k] != combined[k] for k in ("cell_order", "observation_count", "distinct_sampling_units"))):
        raise ValueError("Inconsistent fixed and combined test populations")
    return samples


def _endpoint(key, paired, left, right, exact_l, exact_r, report, reference, reason):
    """Keep evaluator values for replay. Count directions using exact confusion ratios, including ties."""
    header = report["headline"][key]
    names = reproduce.arm_labels(report["contrast"], report["family"])[1]
    x, y = ({s: side[s][key] for s in paired} for side in (left, right))
    differences, signs = dict.fromkeys(SEEDS), dict.fromkeys(SEEDS)
    for s in paired:
        if x[s] is None or y[s] is None:
            raise ValueError("A registered co-primary metric is undefined on this test set")
        differences[s] = x[s] - y[s]
        delta = exact_l[s][key] - exact_r[s][key]
        if not isclose(float(delta), differences[s], rel_tol=0, abs_tol=1e-15):
            raise ValueError("Exact differences disagree with the evaluator")
        signs[s] = (delta > 0) - (delta < 0)
    valid = [differences[s] for s in paired]
    estimate = mean(valid) if valid else None
    if (report["matched_endpoints"][key] != header or header["estimate"] != estimate
            or header["matched_pairs"] != len(valid) or header["metric_valid_pairs"] != len(valid)
            or header["undefined_pair_reasons"] or (paired and (header[names[0]], header[names[1]]) !=
                                                    (mean(x.values()), mean(y.values())))
            or differences[1000] != reference["endpoints"][key]["block_values"]["2000"]):
        raise ValueError(f"Matched {key} values disagree with A or B")
    if reason and (len(paired) != len(SEEDS) or len(set(valid)) != 1 or
                   (reason == "forced fallback" and estimate != 0)):
        raise ValueError("The claimed fixed difference varied or was incomplete")
    quantiles = np.quantile(valid, [.025, .5, .975], method="linear").tolist() if valid else [None] * 3
    result = {"estimate": estimate, "block_values": differences, "direction": signs,
              "metric_valid": len(valid), "distinct_values": len(set(valid)),
              "negative": list(signs.values()).count(-1), "ties": list(signs.values()).count(0),
              "positive": list(signs.values()).count(1), "sample_sd": stdev(valid) if len(valid) > 1 else None,
              "range": [min(valid), max(valid)] if valid else None,
              "quantile_0.025": quantiles[0], "median": quantiles[1], "quantile_0.975": quantiles[2]}
    if len(valid) < 2:
        return {**result, **dict.fromkeys(VIEWS, {"estimate": estimate, "interval": None,
                "valid_only_interval": None, "valid_replicates": 0, "undefined_replicates": 0})}
    boot = bootstrap_scalar_runs(x, y, pairing="matched")
    for k in VIEWS:
        entry = report["views"][k]["endpoints"][key]
        if (not isclose(entry["estimate"], estimate, rel_tol=0, abs_tol=1e-14)
                or entry["estimate"] != boot["estimate"]
                or (k == "fixed_test" and any(entry[f] != boot[f] for f in entry))):
            raise ValueError(f"{k} {key} does not match its paired predictions")
        result[k] = entry
    return result


def _comparison(ds, key, left_runs, right_runs, account, original, source, priors, reg, check, cache):
    a, b, ap, bp, _ = priors
    _check_prior(ds, key, original, account, a, reg)
    left, right = PAIRS[key]
    x, lx = _arm(left, left_runs, a, b, check, cache)
    y, ry = _arm(right, right_runs, a, b, check, cache)
    paired = sorted(x.keys() & y.keys())
    if paired != account["paired_seeds"]:
        raise ValueError("Wrong F1 pairing")
    reason = _fixed(left, right, original, paired)
    reference = ap[key]
    evidence = reference["joint_improvement"]["structural_reason"]
    if bool(reason) != bool(evidence):
        raise ValueError("Invariance evidence differs from the A reliability report")
    flags = json.loads(_content(events.paired_events(lx, ry, evidence)))
    if any(v != reference[k] for k, v in flags.items()):
        raise ValueError(f"{ds} {key}: trial events differ from the A reliability report")
    excluded = {s: {n: v[s] for n, v in ((left, lx), (right, ry)) if isinstance(v[s], str)}
                for s in SEEDS if s not in paired}
    ids = [[a["inputs"][n][str(s)]["prediction_run_id"] for s in paired] for n in (left, right)]
    samples = _check_views(original, reg, paired, ids)
    endpoints = {k: _endpoint(k, paired, x, y, lx, ry, original, bp[key], reason) for k in (BA, GAP)}
    return {"contrast": key[0], "tag": key[1], "left": left, "right": right,
            "source": source, "paired_seeds": paired, "excluded": excluded,
            "valid_only_due_to_run_failures": bool(excluded), "arms": account["arms"],
            "verified_fixed": bool(reason), "fixed_reason": reason, "structural_evidence": evidence,
            "test_resampling": samples, "policy": account.get("policy"), "endpoints": endpoints}


def generate(store, output_dir, prior_dir):
    reg = _registration()
    priors = {ds: _priors(prior_dir, ds, reg) for ds in DATASETS}
    rows, cache = ({ds: {} for ds in DATASETS} for _ in range(2))
    checks = {ds: CombinedCheck() for ds in DATASETS}
    for ds, contrast, tag, left, right, account in f1_inputs.iter_pairs(store, DATASETS):
        key = contrast, tag
        report, source = _linked(prior_dir, stem(ds, *key))
        rows[ds][key] = _comparison(ds, key, left, right, account, report, source,
                                    priors[ds], reg, checks[ds], cache[ds])
    reports = {}
    for ds in DATASETS:
        comparisons = [rows[ds][key] for key in PAIRS]
        print(ds, "replaying all combined draws", flush=True)
        vectors = checks[ds].check(comparisons)
        binding = priors[ds][1]["splits"]["2000"]
        result = {**reg, **binding, "dataset": ds, "overlap": priors[ds][-1], "distinct_decision_vectors": vectors,
                  "comparisons": comparisons}
        content = _content(result)
        reports[ds] = json.loads(content), f"{ds}-a-f1-{sha256(content).hexdigest()[:16]}.json"
        print(ds, "39 comparisons verified", flush=True)
    if reg != _registration() or (store / ".executor-lease").exists():
        raise ValueError("Reporting code changed or campaign execution resumed")
    output_dir.mkdir(parents=True, exist_ok=True)
    for result, name in reports.values():
        reproduce.atomic_write(output_dir / name, _content(result))
    return reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-results", type=Path, default=ROOT / "artifacts/campaign")
    parser.add_argument("--prior-dir", type=Path, default=ROOT / "paper/tables")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/tables")
    args = parser.parse_args(argv)
    try:
        reports = generate(args.from_results, args.output_dir, args.prior_dir)
        from scripts.f1_tables import publish
        print(publish(reports, args.output_dir).resolve())
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Figure F1 analysis failed: {exc}\n")


if __name__ == "__main__":
    main()
