"""Regenerate registered Experiment A C1–C7 contrasts from saved campaign predictions."""
import argparse
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
from statistics import mean, stdev
from tempfile import NamedTemporaryFile

from research.run import configure_cpu

if __name__ == "__main__":
    configure_cpu(6)

import numpy as np

from research.evaluation import evaluate_predictions
from scripts import c3_predictions, c4_predictions, c5_predictions, c6_predictions, c7_predictions, campaign_predictions
from scripts.bootstrap_metrics import ALL_ENDPOINTS
from scripts.paired_statistics import bootstrap_runs
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


DATASET_NAMES = {"german": "German Credit", "compas": "COMPAS", "taiwan": "Taiwan Credit", "adult": "Adult Census"}
FAMILY_NAMES = {"LR": "logistic regression", "RF": "random forests", "XGBoost": "XGBoost",
                "LightGBM": "LightGBM", "TabNet": "TabNet"}
HEADLINES = {"balanced_accuracy": "Balanced accuracy", "equalized_odds_gap": "Equalized-odds gap"}
COMPARISON_ARMS = {"C3": c3_predictions.C3_ARMS, "C4": c4_predictions.C4_ARMS,
                   "C5": c5_predictions.C5_ARMS, "C6": c6_predictions.C6_ARMS, "C7": c7_predictions.C7_ARMS}


def observed_endpoints(runs):
    """Flatten the registered evaluator's per-run measures, preserving undefined reasons."""
    observed = {}
    for run in runs:
        result = evaluate_predictions(run.y_true, run.decisions, run.groups, run.scores,
                                      score_semantics=run.score_semantics)
        values = dict(result["fairness"])
        di = values["di"]
        if di["value"] is not None and di["value"] > 0:
            values["log_di"] = {"value": math.log(di["value"]), "reason": None}
        else:
            values["log_di"] = {"value": None, "reason": di["reason"] or "Log-DI requires positive rates"}
        for prefix, block in (("", result["overall"]), ("group_0.", result["by_group"]["0"]),
                              ("group_1.", result["by_group"]["1"])):
            for key, value in block["counts"].items():
                values[prefix + key] = {"value": value, "reason": None}
            for key, record in {**block["rates"], **block["metrics"]}.items():
                values[prefix + key] = record
        if values.keys() != set(ALL_ENDPOINTS) or run.block_id in observed:
            raise ValueError("Unexpected endpoint inventory or duplicate training seed")
        observed[run.block_id] = values
    return observed


def arm_labels(contrast, family):
    if contrast in COMPARISON_ARMS:
        return COMPARISON_ARMS[contrast][family], ("left_mean_on_valid_pairs", "right_mean_on_valid_pairs")
    if contrast == "C2":
        return ("ADB", "NN"), ("adb_mean_on_valid_pairs", "nn_mean_on_valid_pairs")
    if contrast == "C1":
        return (f"RW-{family}", f"B-{family}"), ("rw_mean_on_valid_pairs", "baseline_mean_on_valid_pairs")
    raise ValueError(f"Unknown contrast {contrast}")


def matched_bootstrap_views(left, right):
    if len(left) < 2:
        return {}
    return {view: bootstrap_runs(left, right, pairing="matched", view=view, replicates=10_000, seed=4000)
            for view in ("fixed_test", "combined")}


def guard_bootstrap_views(cache, dataset, arms, accounting, left, right):
    """Across thresholds, a matched draw depends on seed order and values, never on the policy run ID."""
    if len(left) < 2:
        return {}
    left = sorted(left, key=lambda r: r.block_id)
    right = sorted(right, key=lambda r: r.block_id)
    choices = {item["training_seed"]: item["selected_run_id"] for item in accounting["inputs"]
               if item["system"] == arms[0]}
    key = (dataset, accounting["split_sha256"], arms[1],
           tuple((r.block_id, choices[r.block_id], s.run_id) for r, s in zip(left, right)))
    ordered = left + right
    if key in cache:
        old, views = cache[key]
        fields = ("observation_ids", "entity_ids", "y_true", "groups", "decisions", "scores")
        unique_ids = all(len({r.run_id for r in arm}) == len(arm) for arm in (left, right))
        identical = unique_ids and all(r.block_id == s.block_id and r.score_semantics == s.score_semantics
                        and all(np.array_equal(getattr(r, field), getattr(s, field)) for field in fields)
                        for r, s in zip(old, ordered))
        if identical:
            # The frozen matched estimator sorts by block ID. Only these two receipt lists change.
            return {name: {**view, "left_run_ids": [r.run_id for r in left], "right_run_ids": [s.run_id for s in right]}
                    for name, view in views.items()}
    views = matched_bootstrap_views(left, right)
    cache[key] = ordered, views
    return views


def analyze(left, right, by_left=None, by_right=None, family="RF", contrast="C1", *, views=None):
    (left_label, right_label), (left_mean, right_mean) = arm_labels(contrast, family)
    by_left = observed_endpoints(left) if by_left is None else by_left
    by_right = observed_endpoints(right) if by_right is None else by_right
    paired = {r.block_id for r in left}
    if paired != {r.block_id for r in right} or len(paired) != len(left) or len(left) != len(right):
        raise ValueError("Expected unique matched training seeds")
    if views is None:
        views = matched_bootstrap_views(left, right)
    matched = {}
    for endpoint in ALL_ENDPOINTS:
        pairs = []
        undefined = {}
        for seed in sorted(paired):
            lhs, rhs = by_left[seed][endpoint], by_right[seed][endpoint]
            if lhs["value"] is None or rhs["value"] is None:
                undefined[str(seed)] = {left_label: lhs["reason"], right_label: rhs["reason"]}
            else:
                pairs.append((lhs["value"], rhs["value"]))
        estimate = mean(lhs - rhs for lhs, rhs in pairs) if pairs and not undefined else None
        for summary in views.values():
            value = summary["endpoints"][endpoint]["estimate"]
            if (value is None) != (estimate is None) or (
                value is not None and not math.isclose(value, estimate, abs_tol=1e-12)
            ):
                raise ValueError(f"Bootstrap point estimate disagrees with the per-run evaluation for {endpoint}")
        matched[endpoint] = {
            "matched_pairs": len(left), "metric_valid_pairs": len(pairs),
            "undefined_pair_reasons": undefined, "estimate": estimate,
            left_mean: mean(lhs for lhs, _ in pairs) if pairs else None,
            right_mean: mean(rhs for _, rhs in pairs) if pairs else None,
        }
    return matched, views


def system_summary(runs, observed, family, *, seed_evidence=None):
    """Single-system intervals use all completed runs, including unmatched seeds."""
    distinct_scores = len({np.asarray(r.scores, dtype=np.float64).tobytes() for r in runs})
    distinct_decisions = len({np.asarray(r.decisions, dtype=np.int8).tobytes() for r in runs})
    verified_lr = family == "LR" and len(runs) == 30 and distinct_scores == distinct_decisions == 1
    stability = {"training_seeds_observed": len(runs), "distinct_score_vectors": distinct_scores,
                 "distinct_decision_vectors": distinct_decisions,
                 "training_seed_insensitivity_verified": verified_lr}
    if family == "LR":
        stability["path_evidence"] = (
            "On the fixed split, preprocessing and class-by-group reweighing are deterministic. "
            "The registered logistic recipe uses sklearn LogisticRegression with lbfgs. "
            "In the pinned sklearn _logistic_regression_path the lbfgs branch initializes at zero "
            "and calls scipy.optimize.minimize without a random draw. The classical adapter uses "
            "fitted outcome probabilities and fixed-threshold decisions. Deterministic replay copies "
            "the saved scores and labels at p0. The counts above check equality across saved test outputs."
        )
        stability["sources"] = ["research/registry.py", "research/methods/classical.py", "research/frozen.py",
                                "research/campaign_stages.py", "sklearn/linear_model/_logistic.py"]
    if seed_evidence is not None:
        for field in ("training_seeds_observed", "distinct_score_vectors", "distinct_decision_vectors"):
            if seed_evidence[field] != stability[field]:
                raise ValueError(f"Seed evidence disagrees with saved test outputs for {field}")
        if seed_evidence["training_seed_insensitivity_verified"] and not (
            (family in ("eg-lr-b", "eg-lr-rw") or
             (family.endswith("-lr") and (family in c5_predictions.C5_ARMS or family in c6_predictions.C6_ARMS)))
            and len(runs) == 30 and distinct_scores == distinct_decisions == 1
            and seed_evidence["path_evidence"] and seed_evidence["sources"]
        ):
            raise ValueError("Training-seed insensitivity requires the verified LR path and all 30 identical outputs")
        stability = dict(seed_evidence)
    descriptives = {}
    for endpoint in ALL_ENDPOINTS:
        records = {seed: values[endpoint] for seed, values in observed.items()}
        valid = [r["value"] for r in records.values() if r["value"] is not None]
        undefined = {str(seed): r["reason"] for seed, r in records.items() if r["value"] is None}
        quantiles = np.quantile(valid, [.025, .5, .975]).tolist() if valid else [None] * 3
        descriptives[endpoint] = {
            "completed": len(records), "metric_valid": len(valid), "undefined_reasons": undefined,
            "mean_on_valid_runs": mean(valid) if valid else None, "sample_sd": stdev(valid) if len(valid) > 1 else None,
            "quantile_0.025": quantiles[0], "median": quantiles[1], "quantile_0.975": quantiles[2],
            "range": [min(valid), max(valid)] if valid else None,
        }
    views = {}
    if len(runs) >= 2:
        for view, endpoints in (("fixed_test", None), ("combined", HEADLINES)):
            views[view] = bootstrap_runs(runs, pairing="single", view=view, endpoints=endpoints,
                                         replicates=10_000, seed=4000)
    return {"seed_stability": stability, "descriptives": descriptives, "views": views}


def interval_cell(result):
    bounds = result["interval"]
    suffix = ""
    if bounds is None:
        bounds = result["valid_only_interval"]
        suffix = " (valid draws only)"
    return "Unavailable" if bounds is None else f"[{100 * bounds[0]:+.2f}, {100 * bounds[1]:+.2f}]{suffix}"


def excluded_pair_causes(counts):
    """Count each root attempt once, even when it prevented both arms from completing."""
    roots = {item["root_failure"]["run_id"]: item["root_failure"] for item in counts["inputs"] if "root_failure" in item}
    if not roots:
        raise ValueError("Missing postprocessor seed pairs without a recorded failure cause")
    causes = Counter((r["stage"], r["exception_type"], r["message"]) for r in roots.values())
    stage_names = {"postprocess_fit": "postprocessor fit", "fit": "parent fit"}
    return ". ".join(f"{n} failed {stage_names.get(stage, stage)} attempt{'s' if n != 1 else ''} ({kind}, {message})"
                     for (stage, kind, message), n in sorted(causes.items())) + "."


def render_table(report, evidence_file):
    counts = report["accounting"]
    dataset, family = report["dataset"], report["family"]
    contrast = report["contrast"]
    report_stages = contrast in ("C5", "C6", "C7")
    _, (left_mean, right_mean) = arm_labels(contrast, family)
    if contrast == "C7":
        left_name, right_name = c7_predictions.C7_ARMS[family]
        policy = counts["policy"]
        title = f"guard at threshold {policy['threshold']} versus {right_name}"
        support = (f"Both validation groups must have at least {policy['threshold']} observations."
                   if policy["threshold"] else "Threshold zero disables the minimum group size check.")
        comparison = (f"{support} The guard selects raw CEO(ADB) when its validation utility checks and any "
                      f"enabled group size check pass. Otherwise it selects RW-RF. Contrast C7 compares the "
                      f"guard with {right_name}")
        difference = f"{left_name} minus {right_name}"
        favored = "the guard"
        options = f"--contrast C7 --dataset {dataset} --comparison {family}"
    elif contrast == "C6":
        left_name, right_name = c6_predictions.C6_ARMS[family]
        parent = counts["shared_parent"]["system"]
        title = f"{left_name} versus {right_name}"
        comparison = (f"Contrast C6 compares Calibrated Equalized Odds (CEO) with ThresholdOptimizer (TO). "
                      f"For each training seed, both postprocessors use validation scores from the same "
                      f"fitted {parent} parent and are evaluated")
        difference = f"{left_name} minus {right_name}"
        favored = left_name
        options = f"--contrast C6 --dataset {dataset} --comparison {family}"
    elif contrast == "C5":
        left_name, right_name = c5_predictions.C5_ARMS[family]
        method = "Calibrated Equalized Odds" if family.startswith("ceo-") else "ThresholdOptimizer"
        title = f"{left_name} versus {right_name}"
        comparison = (f"{method} uses the validation scores of each fitted {right_name} parent. "
                      f"Contrast C5 pairs {left_name} with that same parent")
        difference = f"{left_name} minus {right_name}"
        favored = left_name
        options = f"--contrast C5 --dataset {dataset} --comparison {family}"
    elif contrast == "C4":
        left_name, right_name = c4_predictions.C4_ARMS[family]
        base = "logistic regression" if left_name == "EG-LR" else "random forest"
        comparator = "reweighted" if right_name.startswith("RW-") else "baseline"
        title = f"{left_name} versus {right_name}"
        comparison = (f"Contrast C4 compares the equalized-odds Exponentiated Gradient reduction "
                      f"({left_name}) with its {comparator} {base} comparator ({right_name})")
        difference = f"{left_name} minus {right_name}"
        favored = left_name
        options = f"--contrast C4 --dataset {dataset} --comparison {family}"
    elif contrast == "C3":
        left_name, right_name = c3_predictions.C3_ARMS[family]
        title = f"{left_name} versus {right_name}"
        comparison = ("RRS-ADB samples training rows with reweighing probabilities, URS-ADB samples "
                      "uniformly, and ADB uses the original rows. The two resampled fits use common "
                      "random draws at sampler seed 5000 and train with unit weights. "
                      f"Contrast C3 compares {left_name} with {right_name}")
        difference = f"{left_name} minus {right_name}"
        favored = left_name
        options = f"--contrast C3 --dataset {dataset} --comparison {family}"
    elif contrast == "C2":
        title = "adversarial debiasing versus the matched neural network"
        comparison = ("Both neural networks trained for 50 epochs. Contrast C2 compares adversarial "
                      "debiasing (ADB, adversary loss weight 0.1) with the matched neural network (NN)")
        difference = "ADB minus NN"
        favored = "adversarial debiasing"
        left_name, right_name = "ADB", "NN"
        options = f"--contrast C2 --dataset {dataset}"
    else:
        title = FAMILY_NAMES[family]
        comparison = f"Contrast C1 compares reweighted with baseline {title}"
        difference = "reweighted minus baseline"
        favored = "reweighting"
        left_name, right_name = "Reweighted", "Baseline"
        options = f"--dataset {dataset} --family {family}"
    single_value = all(system["seed_stability"]["training_seed_insensitivity_verified"]
                       for system in report["systems"].values())
    population = (f"The registered test set has {counts['test_rows']} held-out observations." if report_stages
                  else f"Both arms use the same {counts['test_rows']} held-out observations.")
    lines = [
        f"# {DATASET_NAMES[dataset]} {title}, Experiment A", "",
        f"{comparison} on split `s0` at "
        f"prediction seed 3000. {population}",
    ]
    available = counts["paired_seeds"]
    if available or not report_stages:
        lines.extend(["", f"Differences are {difference}, in percentage points. Higher balanced "
                      f"accuracy and a lower equalized-odds gap favor {favored}.", "",
                      f"| Endpoint | {right_name} mean (%) | {left_name} mean (%) | Difference (pp) | Fixed-test 95% interval (pp) | Combined 95% interval (pp) | Metric-valid / matched pairs | Valid draws (fixed / combined) |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for key, label in (HEADLINES.items() if available or not report_stages else ()):
        h = report["headline"][key]
        cells = [label]
        for field in (right_mean, left_mean, "estimate"):
            value = h[field]
            fmt = "+.2f" if field == "estimate" else ".2f"
            cells.append(format(100 * value, fmt) if value is not None else "Undefined")
        draws = []
        for view in ("fixed_test", "combined"):
            if view in report["views"]:
                metric = report["views"][view]["endpoints"][key]
                if single_value and view == "fixed_test" and h["estimate"] is not None:
                    cells.append(f"{100 * h['estimate']:+.2f} (single conditional value)")
                else:
                    cells.append(interval_cell(metric))
                draws.append(f"{metric['valid_replicates']:,}")
            else:
                cells.append("Unavailable")
        cells.extend([f"{h['metric_valid_pairs']} / {h['matched_pairs']}", " / ".join(draws) or "—"])
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", f"Both arms produced predictions for {len(counts['paired_seeds'])} of the "
                  "30 planned seed pairs."])
    if counts["excluded_seeds"] and not report_stages:
        lines.append("Estimates use the available matched pairs only. The evidence file identifies the exclusions.")
    if report_stages:
        if not available:
            lines.extend(["", report["unavailable_reason"]])
        elif counts["excluded_seeds"]:
            lines.extend(["", "These valid-only estimates use the available matched pairs. " + report["exclusion_causes"]])
            if len(available) == 1:
                lines.append("The single matched pair supplies the observed difference. An interval requires at least two pairs.")
        lines.extend(["", "| Stage | Planned | Attempted | Completed | Failed | Dependency-blocked |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for label in (left_name, right_name):
            arm = counts["arms"][label]
            if contrast == "C7" and label == left_name:
                lines.append(f"| {label} policy decisions | {arm['planned']} | {arm['attempted']} | {arm['completed']} | "
                             f"{arm['failed']} | {arm['blocked']} |")
                continue
            fits_attempted = arm["planned"] - arm["blocked_fits"]
            lines.append(f"| {label} fits | {arm['planned']} | {fits_attempted} | "
                         f"{fits_attempted - arm['failed_fits']} | {arm['failed_fits']} | {arm['blocked_fits']} |")
            lines.append(f"| {label} predictions | {arm['planned']} | {arm['attempted']} | {arm['completed']} | "
                         f"{arm['failed']} | {arm['blocked']} |")
        if contrast == "C7":
            lines.extend(["", f"Across {policy['decisions']} recorded validation decisions, the guard selected "
                          f"CEO(ADB) {policy['candidate_selected']} times and RW-RF {policy['fallback_selected']} times. "
                          f"Raw candidate failures totaled {policy['failed_candidates']}. Selected-source failures "
                          f"totaled {policy['selected_failures']}. Each arm's marginal summary uses every completed "
                          "prediction for that arm."])
            if policy["structural_support_rejection"]:
                lines.append("The smaller validation group fell below the support threshold on every seed.")
            if policy["trigger_counts"]:
                triggers = ", ".join(f"{name.replace('_', ' ')} ({n})" for name, n in sorted(policy["trigger_counts"].items()))
                lines.extend(["", f"Recorded fallback triggers were {triggers}. A decision can have multiple triggers."])
        elif contrast == "C6":
            lines.extend(["", "The linked single-arm summaries use every completed prediction for each postprocessor. "
                          "CEO returns sampled outcome scores. TO returns the probability of a favorable "
                          "decision. CEO's Brier score uses its returned scores, while TO's Brier score and the "
                          "paired Brier difference are undefined."])
        elif family.startswith("to-"):
            lines.extend(["", "ThresholdOptimizer supplies favorable-decision probabilities. Its Brier score "
                          "and the paired Brier difference are undefined because Brier scoring requires outcome probabilities."])
        else:
            lines.extend(["", "CEO reports sampled postprocessed outcome scores. Its Brier score uses those returned scores."])
    if contrast == "C4":
        design_note = ("The two arms use the same training-seed assignments and fixed prediction seed."
                       if left_name == "EG-LR" else "The reduction and comparator share the forest seed within each pair.")
        lines.extend(["", design_note + " The reduction score is the probability of a favorable decision. "
                      "Its Brier scores and the paired Brier differences are undefined because Brier scoring "
                      "requires an outcome probability."])
    if report["views"]:
        design = report["views"]["combined"]["test_resampling"]
        unit = "whole identical-record blocks" if design["unit"] == "entity" else "test rows"
        stratification = " within group and outcome" if design["stratification"] == "A_x_y" else ""
        lines.extend(["", "Each view uses 10,000 matched bootstrap draws with seed 4000 and pointwise "
                      "95% percentile intervals. The fixed-test view resamples paired training seeds. "
                      f"The combined view also resamples {unit}{stratification}, using the "
                      "same test draw for every arm and seed."])
    lines.extend(["", "Regenerate from the repository root using the reference Python environment.", "",
                  "```powershell", r".\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce"
                  f" {options}", "```",
                  "", f"[Full-precision estimates, input checksums and run accounting]({evidence_file})", ""])
    return "\n".join(lines)


def atomic_write(path, data):
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(data)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def existing_evidence(output_dir, stem, binding):
    """Reuse a complete current report only after verifying the new input accounting and code identity."""
    for path in sorted(output_dir.glob(f"{stem}-*.json")):
        content = path.read_bytes()
        expected_name = f"{stem}-{hashlib.sha256(content).hexdigest()[:16]}.json"
        if path.name != expected_name:
            continue
        record = json.loads(content)
        if all(record.get(key) == value for key, value in binding.items()):
            return record, path.name
    return None, None


def reproduce_comparisons(store, output_dir, datasets, families=(), *, contrast="C1", comparison=None, recompute=False):
    _, registration = verified_ledger(FROZEN, require_frozen=True)
    sources = ["scripts/reproduce.py", "scripts/campaign_predictions.py", "scripts/run_bootstrap_pilot.py",
               "scripts/check_campaign_progress.py", "scripts/review_split_inputs.py"]
    if contrast in COMPARISON_ARMS:
        sources.append("scripts/c3_predictions.py")
    if contrast in {"C4", "C5", "C6", "C7"}:
        sources.append("scripts/c4_predictions.py")
    if contrast in {"C5", "C6", "C7"}:
        sources.extend(["scripts/c5_predictions.py", "scripts/controlled_campaign.py", "scripts/verify_analysis_snapshot.py",
                        "scripts/paired_statistics.py", "scripts/bootstrap_metrics.py"])
    if contrast == "C6":
        sources.append("scripts/c6_predictions.py")
    if contrast == "C7":
        sources.append("scripts/c7_predictions.py")
    code = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources}
    if comparison is not None and comparison not in COMPARISON_ARMS.get(contrast, {}):
        raise ValueError(f"Comparison {comparison} is outside contrast {contrast}")
    output_dir.mkdir(parents=True, exist_ok=True)
    if contrast in COMPARISON_ARMS and not families:
        if contrast in {"C4", "C5", "C6", "C7"}:
            tags = (comparison,) if comparison is not None else None
            read = {"C4": c4_predictions.iter_c4_pairs, "C5": c5_predictions.iter_c5_pairs,
                    "C6": c6_predictions.iter_c6_pairs, "C7": c7_predictions.iter_c7_pairs}[contrast]
            comparisons = read(store, datasets, tags=tags)
        else:
            comparisons = c3_predictions.iter_c3_pairs(store, datasets)
    elif contrast == "C2" and not families:
        comparisons = campaign_predictions.iter_c2_pairs(store, datasets)
    elif contrast == "C1":
        comparisons = campaign_predictions.iter_c1_pairs(store, datasets, families)
    else:
        raise ValueError("Select model families only for C1")
    arm_summaries = {}
    guard_views = {}
    previous_dataset = None
    for dataset, family, left, right, accounting in comparisons:
        if dataset != previous_dataset:
            guard_views.clear()
            previous_dataset = dataset
        if comparison is not None and family != comparison:
            continue
        stem = f"{dataset}-a-{contrast.lower()}"
        if contrast != "C2":
            stem += f"-{family.lower()}"
        (left_label, right_label), _ = arm_labels(contrast, family)
        binding = {
            "report_version": 2, "experiment": "A", "contrast": contrast, "dataset": dataset, "family": family,
            "split": "s0", "left": left_label, "right": right_label, "prediction_seed": 3000,
            "analysis_version": registration["plan"]["version"], "analysis_snapshot": registration["snapshot"],
            "report_code_sha256": code, "accounting": accounting,
            "valid_only_due_to_run_failures": bool(accounting["excluded_seeds"]),
        }
        if contrast in {"C5", "C6", "C7"} and accounting["excluded_seeds"]:
            binding["exclusion_causes"] = excluded_pair_causes(accounting)
            if not accounting["paired_seeds"]:
                binding["unavailable_reason"] = "No training seed produced predictions for both arms. " + binding["exclusion_causes"]
        report, evidence = (None, None) if recompute else existing_evidence(output_dir, stem, binding)
        if report is None:
            by_left, by_right = observed_endpoints(left), observed_endpoints(right)
            paired = by_left.keys() & by_right.keys()
            if sorted(paired) != accounting["paired_seeds"]:
                raise ValueError(f"{dataset} {family}: completed runs disagree with the paired seed inventory")
            paired_left = [run for run in left if run.block_id in paired]
            paired_right = [run for run in right if run.block_id in paired]
            views = None
            if contrast == "C7":
                views = guard_bootstrap_views(guard_views, dataset, (left_label, right_label), accounting,
                                              paired_left, paired_right)
            matched, views = analyze(paired_left, paired_right, by_left, by_right, family, contrast, views=views)
            systems = {}
            for label, runs, observed in ((left_label, left, by_left), (right_label, right, by_right)):
                # A shared arm has the same marginal inference across its pairwise comparisons.
                key = (dataset, label, tuple(run.run_id for run in runs))
                if key not in arm_summaries:
                    seed_evidence = accounting["seed_stability"][label] if contrast in {"C4", "C5", "C6", "C7"} else None
                    summary = system_summary(runs, observed, family, seed_evidence=seed_evidence)
                    if contrast in {"C4", "C5", "C6", "C7"}:
                        semantics = "decision_probability" if label.startswith(("EG-", "TO(")) else "outcome_probability"
                        if any(run.score_semantics != semantics for run in runs):
                            raise ValueError(f"{label}: incompatible saved score semantics")
                        summary["score_semantics"] = semantics
                    arm_summaries[key] = summary
                systems[label] = arm_summaries[key]
            report = {**binding, "headline": {key: matched[key] for key in HEADLINES}, "views": views,
                      "matched_endpoints": matched, "systems": systems}
            data = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
            evidence = f"{stem}-{hashlib.sha256(data).hexdigest()[:16]}.json"
            atomic_write(output_dir / evidence, data)
        table = output_dir / f"{stem}.md"
        atomic_write(table, render_table(report, evidence).encode("utf-8"))
        yield table


def reproduce(store, output_dir):
    return next(reproduce_comparisons(store, output_dir, ("german",), ("RF",)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-results", type=Path, default=ROOT / "artifacts/campaign",
                        help="Campaign store containing batch summaries and attempt directories")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/tables",
                        help="Destination for the table and its linked evidence")
    parser.add_argument("--dataset", choices=DATASET_NAMES, help="Defaults to German Credit")
    parser.add_argument("--family", choices=FAMILY_NAMES, help="Defaults to RF")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--contrast", choices=("C1", "C2", *COMPARISON_ARMS), help="Select a contrast family (default C1)")
    selection.add_argument("--all-c1", action="store_true", help="Reproduce all 20 Experiment A C1 comparisons")
    selection.add_argument("--all-c2", action="store_true", help="Reproduce all four Experiment A C2 comparisons")
    selection.add_argument("--all-c3", action="store_true", help="Reproduce all 12 Experiment A C3 comparisons")
    selection.add_argument("--all-c4", action="store_true", help="Reproduce all 16 Experiment A C4 comparisons")
    selection.add_argument("--all-c5", action="store_true", help="Reproduce all 48 Experiment A C5 comparisons")
    selection.add_argument("--all-c6", action="store_true", help="Reproduce all 24 Experiment A C6 comparisons")
    selection.add_argument("--all-c7", action="store_true", help="Reproduce all 32 Experiment A C7 comparisons")
    parser.add_argument("--comparison", choices=[tag for arms in COMPARISON_ARMS.values() for tag in arms],
                        help="Select one comparison within C3–C7")
    parser.add_argument("--recompute", action="store_true", help="Recalculate even when current evidence is available")
    args = parser.parse_args(argv)
    all_datasets = any((args.all_c1, args.all_c2, args.all_c3, args.all_c4, args.all_c5, args.all_c6, args.all_c7))
    if all_datasets and (args.dataset or args.family or args.comparison):
        parser.error("Select all comparisons or one dataset and contrast")
    contrast = args.contrast or "C1"
    if args.all_c2:
        contrast = "C2"
    elif args.all_c3:
        contrast = "C3"
    elif args.all_c4:
        contrast = "C4"
    elif args.all_c5:
        contrast = "C5"
    elif args.all_c6:
        contrast = "C6"
    elif args.all_c7:
        contrast = "C7"
    if contrast != "C1" and args.family:
        parser.error("--family applies only to C1")
    if args.comparison and args.comparison not in COMPARISON_ARMS.get(contrast, {}):
        parser.error("Choose a comparison registered for the selected contrast")
    datasets = tuple(DATASET_NAMES) if all_datasets else (args.dataset or "german",)
    families = ()
    if contrast == "C1":
        families = tuple(FAMILY_NAMES) if all_datasets else (args.family or "RF",)
    try:
        for table in reproduce_comparisons(args.from_results, args.output_dir, datasets, families,
                                           contrast=contrast, comparison=args.comparison, recompute=args.recompute):
            print(table.resolve(), flush=True)
        if args.all_c1:
            from scripts.c1_overview import write_c1_overview
            write_c1_overview(args.output_dir)
        elif args.all_c2:
            from scripts.c1_overview import write_c2_overview
            print(write_c2_overview(args.output_dir).resolve(), flush=True)
        elif args.all_c3:
            from scripts.c1_overview import write_c3_overview
            print(write_c3_overview(args.output_dir).resolve(), flush=True)
        elif args.all_c4:
            from scripts.c1_overview import write_c4_overview
            print(write_c4_overview(args.output_dir).resolve(), flush=True)
        elif args.all_c5:
            from scripts.c1_overview import write_c5_overview
            print(write_c5_overview(args.output_dir).resolve(), flush=True)
        elif args.all_c6:
            from scripts.c1_overview import write_c6_overview
            print(write_c6_overview(args.output_dir).resolve(), flush=True)
        elif args.all_c7:
            from scripts.c1_overview import write_c7_overview
            print(write_c7_overview(args.output_dir).resolve(), flush=True)
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Comparison failed: {exc}\n")


if __name__ == "__main__":
    main()
