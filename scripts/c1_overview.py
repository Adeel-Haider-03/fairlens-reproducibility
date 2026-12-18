"""Build Experiment A overviews from the evidence linked by each comparison table."""
import argparse
import hashlib
import json
from pathlib import Path
import re


DATASET_NAMES = {
    "german": "German Credit", "compas": "COMPAS",
    "taiwan": "Taiwan Credit", "adult": "Adult Census",
}
MODEL_NAMES = {
    "LR": "Logistic regression", "RF": "Random forest", "XGBoost": "XGBoost",
    "LightGBM": "LightGBM", "TabNet": "TabNet",
}
ROOT = Path(__file__).resolve().parents[1]


def _linked_evidence(directory, stem, expected):
    """A prior immutable version may coexist with the current table's evidence."""
    table = directory / f"{stem}.md"
    links = re.findall(rf"\]\(({re.escape(stem)}-[0-9a-f]{{16}}\.json)\)", table.read_text(encoding="utf-8"))
    if len(links) != 1:
        raise ValueError(f"{table}: expected one link to a versioned evidence file")
    evidence = directory / links[0]
    raw = evidence.read_bytes()
    if evidence.name != f"{stem}-{hashlib.sha256(raw).hexdigest()[:16]}.json":
        raise ValueError(f"{evidence}: evidence checksum differs")
    report = json.loads(raw)
    expected = {"experiment": "A", "split": "s0", "prediction_seed": 3000, **expected}
    if any(report.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{evidence}: comparison identity differs")
    return table, report


def linked_evidence(directory, dataset, family):
    return _linked_evidence(directory, f"{dataset}-a-c1-{family.lower()}", {
        "contrast": "C1", "dataset": dataset, "left": f"RW-{family}", "right": f"B-{family}"})


def _checked_binding(table, report, previous):
    counts = report["accounting"]
    current = (counts["manifest_id"], counts["gates_sha256"], report["analysis_snapshot"]["sha256"],
               report["report_version"], report["report_code_sha256"])
    if previous is not None and current != previous:
        raise ValueError(f"{table}: campaign, analysis snapshot or reporting code differs across comparisons")
    return current


def format_endpoint(report, endpoint):
    observed = report["headline"][endpoint]
    point = observed["estimate"]
    estimate = f"{100 * point:+.2f}" if point is not None else "Undefined"
    if "combined" not in report["views"]:
        return f"{estimate} (interval unavailable)"
    result = report["views"]["combined"]["endpoints"][endpoint]
    bounds = result["interval"]
    label = ""
    if bounds is None:
        bounds = result["valid_only_interval"]
        label = " (valid draws only)"
    if bounds is None:
        return f"{estimate} (interval unavailable)"
    return f"{estimate} [{100 * bounds[0]:+.2f}, {100 * bounds[1]:+.2f}]{label}"


def write_c1_overview(output_dir):
    from scripts.reproduce import atomic_write

    directory = Path(output_dir)
    lines = [
        "# Reweighing versus baseline across four datasets", "",
        "Experiment A compares each reweighted model with its baseline on split `s0`, "
        "at prediction seed 3000, across 30 planned training seeds. Each estimate is the mean "
        "paired difference in percentage points. Positive balanced accuracy and negative "
        "equalized-odds gap favor reweighing.", "",
        "Brackets show pointwise 95% combined bootstrap intervals across paired seeds and a common "
        "resample of the held-out observations. Each model links to both the combined and fixed-test "
        "results, replicate counts and full-precision evidence. The fixed-test view holds the test "
        "observations constant.", "",
    ]
    binding = None
    for dataset, title in DATASET_NAMES.items():
        rows = []
        population = None
        for family, display in MODEL_NAMES.items():
            table, report = linked_evidence(directory, dataset, family)
            counts = report["accounting"]
            binding = _checked_binding(table, report, binding)
            sample = (counts["test_rows"], counts["test_entities"], counts["split_manifest_id"])
            if population is not None and population != sample:
                raise ValueError(f"{table}: model families use different test populations")
            population = sample
            n_pairs = len(counts["paired_seeds"])
            ba = format_endpoint(report, "balanced_accuracy")
            gap = format_endpoint(report, "equalized_odds_gap")
            rows.append(f"| [{display}]({table.name}) | {n_pairs} / 30 | {ba} | {gap} |")
        lines.extend([f"## {title}", "", f"{population[0]:,} held-out observations."])
        if population[0] != population[1]:
            lines[-1] += f" The combined view resamples {population[1]:,} entities, keeping duplicate records together."
        lines.extend(["", "| Model | Matched seeds | Balanced accuracy Δ (pp) | Equalized-odds gap Δ (pp) |",
                      "| --- | ---: | ---: | ---: |", *rows, ""])
    lines.extend(["Regenerate all comparisons in the reference environment from the repository root.", "",
                  "```powershell", r".\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --all-c1",
                  "```", ""])
    path = directory / "experiment-a-c1.md"
    atomic_write(path, "\n".join(lines).encode("utf-8"))
    return path


def write_c2_overview(output_dir):
    from scripts.reproduce import atomic_write

    directory = Path(output_dir)
    lines = [
        "# Adversarial debiasing versus the matched neural network", "",
        "Experiment A contrast C2 compares adversarial debiasing (ADB, adversary loss weight 0.1) "
        "with the matched neural network (NN). Both use 50 epochs, split `s0`, prediction seed 3000 "
        "and the same 30 planned training seeds. Differences are ADB minus NN in percentage points. "
        "Higher balanced accuracy and a lower equalized-odds gap favor ADB.", "",
        "Brackets give pointwise 95% combined bootstrap intervals. Each draw resamples matched training "
        "seeds and uses a common resample of the held-out observations for both arms and all seeds. "
        "The linked dataset tables also report fixed-test intervals, which resample paired seeds "
        "on the original test observations.", "",
        "| Dataset | Test rows | Matched seeds | Balanced accuracy Δ (pp) | Equalized-odds gap Δ (pp) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    binding = None
    notes = []
    for dataset, title in DATASET_NAMES.items():
        table, report = _linked_evidence(directory, f"{dataset}-a-c2", {
            "dataset": dataset, "contrast": "C2", "family": "NN", "left": "ADB", "right": "NN"})
        binding = _checked_binding(table, report, binding)
        counts = report["accounting"]
        n_pairs = len(counts["paired_seeds"])
        ba = format_endpoint(report, "balanced_accuracy")
        gap = format_endpoint(report, "equalized_odds_gap")
        lines.append(f"| [{title}]({table.name}) | {counts['test_rows']:,} | {n_pairs} / 30 | {ba} | {gap} |")
        if counts["test_entities"] != counts["test_rows"]:
            notes.append(f"The {title} combined interval resamples {counts['test_entities']:,} entities, "
                         "keeping identical records together.")
    lines.extend(["", *notes, "", "Regenerate all four comparisons from the repository root.", "",
                  "```powershell", r".\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce --all-c2",
                  "```", ""])
    path = directory / "experiment-a-c2.md"
    atomic_write(path, "\n".join(lines).encode("utf-8"))
    return path


def _check_shared_inputs(table, inputs, arms, previous):
    """A system reused across comparisons must refer to the same per-seed attempts."""
    receipts = {arm: {} for arm in arms}
    for receipt in inputs:
        arm, seed = receipt["system"], receipt["training_seed"]
        if arm not in receipts or seed in receipts[arm]:
            raise ValueError(f"{table}: unexpected arm or duplicate training seed in input receipts")
        receipts[arm][seed] = receipt
    for arm, records in receipts.items():
        if set(records) != set(range(1000, 1030)):
            raise ValueError(f"{table}: incomplete {arm} input receipts")
        if arm in previous and previous[arm] != records:
            raise ValueError(f"{table}: {arm} inputs differ across comparisons")
        previous[arm] = records


def write_c3_overview(output_dir):
    from scripts.c3_predictions import C3_ARMS

    lines = [
        "# Weighted and uniform resampling for adversarial debiasing", "",
        "Experiment A contrast C3 compares three ways to train adversarial debiasing. RRS-ADB samples "
        "rows with probabilities proportional to their reweighing weights. URS-ADB samples uniformly. "
        "ADB uses the original training rows. "
        "The two resampling methods draw with replacement using the same random uniforms at sampler "
        "seed 5000. The training draw for each method stays fixed across the 30 training seeds. "
        "All three methods use split `s0` and prediction seed 3000.", "",
        "Differences are the first method minus the second in percentage points. Higher balanced "
        "accuracy and a lower equalized-odds gap favor the first method. Brackets show pointwise "
        "95% combined bootstrap intervals from matched training seeds and a shared test resample. "
        "Each comparison links to its fixed-test interval, secondary endpoints and input evidence.", "",
    ]
    return _write_pair_overview(output_dir, "C3", C3_ARMS, lines)


def write_c4_overview(output_dir):
    from scripts.c4_predictions import C4_ARMS

    lines = [
        "# Exponentiated Gradient versus baseline and reweighted classifiers", "",
        "Experiment A contrast C4 compares the equalized-odds Exponentiated Gradient reduction (EG) "
        "with baseline (B) and reweighted (RW) classifiers in the same family. LR denotes logistic "
        "regression and RF denotes a random forest. All comparisons use split `s0` and prediction seed "
        "3000. The EG forest and its comparator share a forest seed within each matched pair.", "",
        "Differences are EG minus its comparator in percentage points. Higher balanced accuracy "
        "and a lower equalized-odds gap favor EG. Brackets give pointwise 95% combined bootstrap "
        "intervals across paired training seeds and a common resample of the held-out observations. "
        "The linked tables give fixed-test results and the evidence for training-seed invariance. "
        "When both arms are invariant, the fixed-test difference is a single conditional value.", "",
        "EG scores give the probability of a favorable decision. The Brier-score endpoint requires "
        "outcome probabilities, so its EG comparisons are undefined.", "",
    ]
    return _write_pair_overview(output_dir, "C4", C4_ARMS, lines)


def write_c5_overview(output_dir):
    from scripts.c5_predictions import C5_ARMS

    lines = [
        "# Postprocessing versus the fitted parent", "",
        "Experiment A contrast C5 measures how predictions changed after calibrated equalized odds (CEO) "
        "or threshold optimization (TO). Each postprocessor was fitted on its parent's validation scores. "
        "Each comparison uses that same fitted parent's held-out predictions on split `s0`, at prediction "
        "seed 3000. B and RW denote baseline and reweighted models, LR is logistic regression, RF is a "
        "random forest, NN is the neural-network control, and ADB is adversarial debiasing.", "",
        "Differences are postprocessor minus parent in percentage points. Higher balanced accuracy and a "
        "lower equalized-odds gap favor postprocessing. Brackets show pointwise 95% combined bootstrap "
        "intervals using paired training seeds and a shared test resample. A valid-only row uses the "
        "seeds for which both methods produced predictions. Each link includes the fixed-test results, "
        "secondary endpoints and counts by stage.", "",
        "CEO returns sampled outcome scores. TO returns probabilities of a favorable decision, so its "
        "Brier-score differences are undefined.", "",
    ]
    return _write_pair_overview(output_dir, "C5", C5_ARMS, lines)


def write_c6_overview(output_dir):
    from scripts.c6_predictions import C6_ARMS

    lines = [
        "# Calibrated equalized odds versus threshold optimization", "",
        "Experiment A contrast C6 compares calibrated equalized odds (CEO) with threshold optimization "
        "(TO). Within each training seed, both postprocessors used the same fitted parent's validation "
        "scores. Their decisions are compared on the same held-out observations from split `s0` at "
        "prediction seed 3000. B and RW denote baseline and reweighted models, LR is logistic regression, "
        "RF is a random forest, NN is the neural-network control, and ADB is adversarial debiasing.", "",
        "Each difference is CEO minus TO, in percentage points. Positive balanced accuracy favors CEO. "
        "A positive equalized-odds gap means TO had the smaller gap. Brackets give pointwise 95% "
        "combined bootstrap intervals from resampling paired seeds and a shared set of test observations. "
        "Rows marked valid-only summarize the seeds where both postprocessors produced predictions.", "",
        "Each comparison links to fixed-test intervals, secondary endpoints, the shared parent records "
        "and failure counts for both arms. TO returns favorable-decision probabilities, so paired "
        "Brier-score differences are undefined.", "",
    ]
    return _write_pair_overview(output_dir, "C6", C6_ARMS, lines)


def write_c7_overview(output_dir):
    from scripts.c7_predictions import C7_ARMS

    lines = [
        "# Validation guard versus its candidate and fallback", "",
        "The Experiment A guard can use calibrated equalized odds after adversarial debiasing "
        "(CEO(ADB)) or fall back to a reweighted random forest (RW-RF). It accepts the candidate "
        "when its validation accuracy reaches the majority-class rate, its balanced accuracy is at "
        "least 55%, its positive prediction rate is between 2% and 98% inclusive, and both validation "
        "groups meet the minimum size τ. At τ = 0 the three performance checks still apply.", "",
        "The tables compare the selected predictions with each source on the same training seed "
        "and held-out observations from split `s0`, at prediction seed 3000. Differences are guard "
        "minus comparator, in percentage points. Higher balanced accuracy and a lower equalized-odds "
        "gap favor the guard. Brackets give pointwise 95% combined bootstrap intervals. Valid-only "
        "rows use the seeds where both the guard and its comparator produced predictions.", "",
    ]
    return _write_pair_overview(output_dir, "C7", C7_ARMS, lines)


def _guard_selection(table, counts, arms, receipts):
    from scripts.c7_predictions import CANDIDATE, FALLBACK

    guard, comparator = arms
    policy = counts["policy"]
    threshold = policy["threshold"]
    roles = {"candidate": CANDIDATE, "fallback": FALLBACK}
    if guard != f"Guard[{threshold}]" or any(policy[role] != label for role, label in roles.items()):
        raise ValueError(f"{table}: guard recipe disagrees with its comparison")
    for label in roles.values():
        _check_shared_inputs(table, counts["policy_sources"][label], (label,), receipts)
    paired, accepted, supports = [], 0, set()
    for seed, decision in receipts[guard].items():
        role = decision["selected_role"]
        if role not in roles:
            raise ValueError(f"{table}: unknown policy choice for seed {seed}")
        for key, label in (*roles.items(), ("selected", roles[role])):
            source = receipts[label][seed]
            for field in ("node_id", "run_id"):
                if decision[f"{key}_{field}"] != source[f"prediction_{field}"]:
                    raise ValueError(f"{table}: {key} prediction disagrees with guard source for seed {seed}")
        selected = receipts[roles[role]][seed]
        if (decision["prediction_status"] == "completed") != (selected["prediction_status"] == "completed"):
            raise ValueError(f"{table}: policy outcome disagrees with its selection")
        if decision["prediction_status"] == receipts[comparator][seed]["prediction_status"] == "completed":
            paired.append(seed)
        support = decision["gates"]["support"]["value"]
        if support is not None:
            supports.add(support)
        accepted += role == "candidate"
    n = len(receipts[guard])
    if (sorted(paired) != counts["paired_seeds"]
            or sorted(set(receipts[guard]) - set(paired)) != counts["excluded_seeds"]):
        raise ValueError(f"{table}: matched seed counts disagree with guard and comparator predictions")
    if (n, accepted, n - accepted) != (policy["decisions"], policy["candidate_selected"], policy["fallback_selected"]):
        raise ValueError(f"{table}: selection counts disagree with policy decisions")
    if len(supports) > 1:
        raise ValueError(f"{table}: validation group size differs across seeds on the same split")
    return threshold, (next(iter(supports), None), accepted, n - accepted)


def _check_postprocessor_pairs(table, counts, arms, receipts, parent):
    left, right = (receipts[arm] for arm in arms)
    children = [receipts[arm] for arm in arms if arm != parent]
    paired = []
    for seed in left:
        for child in children:
            for field in ("fit_node_id", "fit_run_id", "prediction_node_id", "prediction_run_id"):
                if child[seed]["parent_" + field] != receipts[parent][seed][field]:
                    raise ValueError(f"{table}: child references a different parent for seed {seed}")
        if left[seed]["prediction_status"] == right[seed]["prediction_status"] == "completed":
            paired.append(seed)
    if (sorted(paired) != counts["paired_seeds"]
            or sorted(set(left) - set(paired)) != counts["excluded_seeds"]):
        raise ValueError(f"{table}: paired seed counts disagree with the completed predictions")


def _write_pair_overview(output_dir, contrast, comparisons, lines):
    from scripts.reproduce import atomic_write

    directory = Path(output_dir)
    slug = contrast.lower()
    binding = None
    intro_length = len(lines)
    selection_rows = []
    for dataset, title in DATASET_NAMES.items():
        population = None
        sampling = None
        previous_inputs = {}
        decisions = {}
        rows = []
        post_fits_attempted = post_fits_failed = predictions_blocked = 0
        for tag, arms in comparisons.items():
            left, right = arms
            table, report = _linked_evidence(directory, f"{dataset}-a-{slug}-{tag}", {
                "dataset": dataset, "contrast": contrast, "family": tag, "left": left, "right": right})
            binding = _checked_binding(table, report, binding)
            counts = report["accounting"]
            sample = (counts["test_rows"], counts["test_entities"], counts["split_manifest_id"], counts["split_sha256"])
            if population is not None and population != sample:
                raise ValueError(f"{table}: comparisons use different test populations")
            population = sample
            if contrast == "C3":
                draw = counts["sampling"]
                if draw["sampler_seed"] != 5000 or (sampling is not None and sampling != draw):
                    raise ValueError(f"{table}: D17 training draw differs across comparisons or uses the wrong seed")
                sampling = draw
            _check_shared_inputs(table, counts["inputs"], arms, previous_inputs)
            if contrast == "C7":
                threshold, outcome = _guard_selection(table, counts, arms, previous_inputs)
                if decisions.setdefault(threshold, outcome) != outcome:
                    raise ValueError(f"{table}: policy selection differs across comparators")
            if contrast == "C4":
                for seed in counts["paired_seeds"]:
                    if previous_inputs[left][seed]["estimator_sha256"] != previous_inputs[right][seed]["estimator_sha256"]:
                        raise ValueError(f"{table}: estimator settings differ for matched seed {seed}")
            if contrast in {"C5", "C6"}:
                parent = right
                if contrast == "C6":
                    parent = tag.upper()
                    shared = counts["shared_parent"]
                    if shared["system"] != parent:
                        raise ValueError(f"{table}: unexpected shared parent")
                    _check_shared_inputs(table, shared["inputs"], (parent,), previous_inputs)
                _check_postprocessor_pairs(table, counts, arms, previous_inputs, parent)
                for arm in arms:
                    if arm != parent:
                        child = counts["arms"][arm]
                        post_fits_attempted += child["planned"] - child["blocked_fits"]
                        post_fits_failed += child["failed_fits"]
                        predictions_blocked += child["blocked"]
            paired = len(counts["paired_seeds"])
            denominator = f"{paired} / 30"
            if contrast in {"C5", "C6", "C7"} and counts["excluded_seeds"]:
                denominator += " (valid-only)" if paired else " (none evaluable)"
            ba = format_endpoint(report, "balanced_accuracy")
            gap = format_endpoint(report, "equalized_odds_gap")
            rows.append(f"| [{left} − {right}]({table.name}) | {denominator} | {ba} | {gap} |")
        test_rows, entities, _, _ = population
        sample_note = f"{test_rows:,} held-out observations."
        if test_rows != entities:
            sample_note += f" The combined view resamples {entities:,} entities, keeping identical records together."
        if contrast in {"C5", "C6"}:
            sample_note += (f" Of {post_fits_attempted} attempted postprocessor fits, {post_fits_failed} failed. "
                            f"Blocked postprocessor prediction requests at seed 3000 totaled {predictions_blocked}.")
        if contrast == "C7":
            from scripts.c7_predictions import CANDIDATE, FALLBACK, THRESHOLDS

            support_sizes = {s for s, _, _ in decisions.values() if s is not None}
            if set(decisions) != set(THRESHOLDS) or len(support_sizes) > 1:
                raise ValueError(f"{title}: incomplete guard thresholds or inconsistent validation group size")
            support = next(iter(support_sizes), "Unknown")
            cells = [f"{decisions[t][1]} / {decisions[t][2]}" for t in THRESHOLDS]
            selection_rows.append(" | ".join([f"| {title}", str(support), *cells]) + " |")
            for label in (CANDIDATE, FALLBACK):
                missing = sum(item["prediction_status"] != "completed" for item in previous_inputs[label].values())
                if missing:
                    sample_note += (f" {label} lacked a test prediction on {missing} of 30 training seeds. "
                                    "The same source attempts are used at all four thresholds.")
        lines.extend([f"## {title}", "", sample_note, "",
                      "| Comparison | Matched seeds | Balanced accuracy Δ (pp) | Equalized-odds gap Δ (pp) |",
                      "| --- | ---: | ---: | ---: |", *rows, ""])
    if selection_rows:
        lines[intro_length:intro_length] = [
            "## Which model the guard selected", "",
            "Each cell gives candidate selections / fallback selections for the same 30 training seeds. "
            "When the smaller validation group has fewer observations than τ, the support rule requires "
            "the fallback for every seed.", "",
            "| Dataset | Smaller validation group | τ = 0 | τ = 25 | τ = 50 | τ = 100 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |", *selection_rows, "",
        ]
    lines.extend([f"Regenerate all {len(comparisons) * len(DATASET_NAMES)} comparisons from the repository root.",
                  "", "```powershell",
                  r".\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reproduce" + f" --all-{slug}", "```", ""])
    path = directory / f"experiment-a-{slug}.md"
    atomic_write(path, "\n".join(lines).encode("utf-8"))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/tables")
    args = parser.parse_args()
    print(write_c1_overview(args.output_dir))
