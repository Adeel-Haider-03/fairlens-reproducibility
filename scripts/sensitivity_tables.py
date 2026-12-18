"""Markdown tables for the two registered Experiment A policy sensitivities."""
from scripts.reproduce import DATASET_NAMES, HEADLINES, interval_cell


TITLES = {"S1": "Changing the validation guard’s fallback", "S2": "Adaptive versus fixed calibrated equalized odds"}
DESIGN = {
    "S1": (
        "Both guards evaluate the same weighted calibrated equalized odds candidate after adversarial "
        "debiasing, CEO(ADB). They require validation accuracy at least as high as the majority-class "
        "rate, balanced accuracy of at least 55%, a favorable prediction rate of 2%–98% inclusive "
        "and at least τ observations in each validation group. At τ = 0 only the size check is off. "
        "On rejection or candidate failure the first guard uses reweighted logistic regression (RW-LR) "
        "and the second uses a reweighted random forest (RW-RF). Differences are the LR guard minus the RF guard."
    ),
    "S2": (
        "Differences are the legacy adaptive policy minus raw weighted calibrated equalized odds, CEO(ADB). "
        "Both use the same fitted adversarial debiasing model. The adaptive policy clips its scores "
        "to [0.001, 0.999] and fits three CEO variants on validation rows. It requires at least 50 "
        "observations in each validation group, accuracy at least as high as the majority-class rate "
        "(tolerance 10⁻⁹), balanced accuracy of at least 55% and a favorable prediction rate of "
        "2%–98% inclusive. Among eligible variants it minimizes the absolute validation "
        "statistical parity difference after rounding to four decimals. Ties favor false-negative rate "
        "(FNR), then false-positive rate (FPR), then weighted cost. If none qualify it uses the "
        "reweighted random forest (RW-RF). The raw comparator uses unclipped scores and strict mixing-rate checks."
    ),
}
INTERPRETATION = {
    "S1": (
        "Each threshold reuses the same training seeds. The fallback can change the selected predictions "
        "only on rejection. When both guards accept every candidate, zero observed differences tell us "
        "nothing about how the two fallback models would compare if used."
    ),
    "S2": (
        "The legacy implementation compares uniform draws directly with fitted mixing rates, even "
        "when those rates fall outside the probability domain. The tables flag these fits and selections "
        "separately from execution failures. This comparison measures the entire policy on controlled "
        "parents. It cannot isolate the effect of choosing a cost function."
    ),
}
SCALES = ("Changes are percentage points. Higher balanced accuracy and a smaller equalized-odds gap "
          "favor the first system. All intervals are pointwise 95% intervals.")


def _command(contrast, dataset=None):
    option = f" --dataset {dataset}" if dataset else ""
    return ["Regenerate from the repository root in the reference environment.", "", "```powershell",
            r".\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.sensitivity_a"
            f" --contrast {contrast}{option}", "```", ""]


def _number(value, *, signed=False):
    return "Undefined" if value is None else format(100 * value, "+.2f" if signed else ".2f")


def _bounds(report, kind, key):
    view = report["views"].get(kind)
    return interval_cell(view["endpoints"][key]) if view else "Unavailable"


def _event(event):
    n = event["evaluable"]
    if not n:
        return "—"
    count = f"{event['numerator']}/{n}"
    if event["structural_reason"]:
        return count + " (fixed)"
    lo, hi = event["wilson95"]
    return f"{count} [{100*lo:.1f}, {100*hi:.1f}]"


def _deterioration_counts(event):
    if not event["evaluable"]:
        return ["—"] * 3
    triggers = event["triggered_by_seed"].values()
    lower = sum("lower_balanced_accuracy" in hit for hit in triggers)
    wider = sum("higher_equalized_odds_gap" in hit for hit in triggers)
    return [f"{k}/{event['evaluable']}" for k in (lower, wider, event["numerator"])]


def _policy_rows(report):
    account = report["accounting"]
    rows = ["## Validation choices and test outcomes", "",
            "The first two counts use all decisions. Deterioration means the accepted candidate had "
            "lower test balanced accuracy or a wider test gap than its declared fallback. The denominator "
            "requires both test results. The last column counts failures among selected fallbacks. "
            "Brackets give Wilson intervals in percent. Fixed choices have no interval. A dash means "
            "there were no evaluable trials.", "",
            "| Policy | Accepted | Fallback | Deterioration after acceptance | Selected fallback failures |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for label in (report["left"], report["right"]):
        if label in account["guard_events"]:
            guard = account["guard_events"][label]
            cells = [_event(guard[k]) for k in ("acceptance", "fallback", "deterioration", "selected_fallback_failure")]
            rows.append(f"| {label} | " + " | ".join(cells) + " |")
    policy = account["policy"] if report["contrast"] == "S2" else account["policies"][report["left"]]
    if policy["structural_support_rejection"]:
        rows.extend(["", "The smaller validation group falls below the required size. The support rule "
                     "forces fallback selection for every seed on this split."])
    if any(g["deterioration"]["evaluable"] for g in account["guard_events"].values()):
        rows.extend(["", "A single acceptance can worsen both metrics. The last column counts it once.", "",
                     "| Policy vs its fallback | Lower balanced accuracy | Wider gap | Either |",
                     "| --- | ---: | ---: | ---: |"])
        for label in (report["left"], report["right"]):
            if label in account["guard_events"]:
                event = account["guard_events"][label]["deterioration"]
                rows.append(f"| {label} | " + " | ".join(_deterioration_counts(event)) + " |")
    if report["contrast"] == "S1":
        if policy["fallback_selected"]:
            rows.extend(["", f"Both guards rejected the same {policy['fallback_selected']} candidates. "
                         f"Raw candidate failures occurred on {policy['failed_candidates']} of those seeds. "
                         "The source records retain these failures."])
        else:
            rows.extend(["", "Both guards accepted every candidate, so neither fallback supplied a test prediction."])
        if report["systems"][report["left"]]["seed_stability"]["training_seed_insensitivity_verified"]:
            rows.extend(["", "The forced RW-LR path has one fixed-test outcome across all training seeds. "
                         "The forest still varies, so the paired contrast retains training-seed uncertainty."])
    else:
        rows.extend(["", "| Adaptive cost | Attempted fits | Failed fits | Blocked predictions | Completed | "
                     "Invalid rates | Selected | Selected with invalid rates |",
                     "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for name in ("fnr", "fpr", "weighted"):
            c = policy["candidate_counts"][name]
            rows.append(f"| {name.upper() if name != 'weighted' else 'Weighted'} | {c['planned'] - c['blocked_fits']} "
                        f"| {c['failed_fits']} | {c['blocked']} | {c['completed']} | {c['invalid_rates']} "
                        f"| {policy['selected_constraints'][name]} | {c['selected_with_invalid_rates']} |")
    return rows


def render_detail(report, evidence):
    ds, contrast = report["dataset"], report["contrast"]
    account = report["accounting"]
    tag = f", τ = {account['policies'][report['left']]['threshold']}" if contrast == "S1" else ""
    lines = [f"# {DATASET_NAMES[ds]} · Experiment A {contrast}{tag}", "",
             f"[All four datasets](experiment-a-{contrast.lower()}.md) · "
             f"[All endpoints, policy decisions and source receipts]({evidence})", "",
             DESIGN[contrast], "", INTERPRETATION[contrast], "",
             f"On split `s0` at prediction seed 3000, {len(account['paired_seeds'])} of 30 planned seed pairs "
             f"were evaluable on {account['test_rows']:,} test rows. The systems differed on at least "
             f"one test decision in {len(report['different_test_decisions_seeds'])} matched pairs.", ""]
    if account["excluded_seeds"]:
        excluded = ", ".join(map(str, account["excluded_seeds"]))
        cause = ("A failed raw CEO fit blocked its prediction. The policy still returned its selected output."
                 if contrast == "S2" and account["arms"][report["right"]]["failed_fits"] == 1
                 and len(account["excluded_seeds"]) == 1 and account["arms"][report["left"]]["completed"] == 30
                 else "The evidence file records each failure and its upstream cause.")
        lines.extend([f"**Valid-only comparison.** The analysis excludes training seed"
                      f"{'s' if len(account['excluded_seeds']) > 1 else ''} {excluded}. "
                      f"{cause} Each system’s marginal summary uses all its completed runs.", ""])
    if account["paired_seeds"]:
        lines.extend([SCALES + " Both means use matched seeds.", "",
                      f"| Endpoint | {report['left']} (%) | {report['right']} (%) | Change | "
                      "Fixed-test interval | Combined interval | Valid draws (fixed / combined) |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for key, title in HEADLINES.items():
            h = report["headline"][key]
            valid = " / ".join(f"{report['views'][kind]['endpoints'][key]['valid_replicates']:,}"
                               for kind in ("fixed_test", "combined") if kind in report["views"])
            lines.append(f"| {title} | {_number(h['left_mean_on_valid_pairs'])} | {_number(h['right_mean_on_valid_pairs'])} "
                         f"| {_number(h['estimate'], signed=True)} | {_bounds(report, 'fixed_test', key)} "
                         f"| {_bounds(report, 'combined', key)} | {valid or '—'} |")
    else:
        lines.append("No training seed had completed predictions from both systems.")
    lines.extend(["", *_policy_rows(report), "", "## Run accounting", "",
                  "| Stage | Planned | Attempted | Completed | Failed | Blocked |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for arm in (report["left"], report["right"]):
        info = account["arms"][arm]
        raw = arm == "CEO(ADB)"
        if raw:
            attempted = info["planned"] - info["blocked_fits"]
            lines.append(f"| {arm} fits | {info['planned']} | {attempted} | {attempted - info['failed_fits']} "
                         f"| {info['failed_fits']} | {info['blocked_fits']} |")
        stage = "predictions" if raw else "policy decisions"
        lines.append(f"| {arm} {stage} | {info['planned']} | {info['attempted']} | {info['completed']} "
                     f"| {info['failed']} | {info['blocked']} |")
    unit = "whole identical-record blocks" if account["test_entities"] < account["test_rows"] else "rows"
    lines.extend(["", "The fixed-test bootstrap resamples matched training seeds for all 80 endpoints. "
                  f"The combined view also resamples {unit} within group and outcome for the two endpoints above. "
                  "Every paired run shares the same test draw. Each view uses 10,000 draws at bootstrap "
                  "seed 4000 when at least two pairs are available.", "", *_command(contrast, ds)])
    return "\n".join(lines)


def render_overview(contrast, reports):
    lines = [f"# Experiment A {contrast} · {TITLES[contrast]}", "", DESIGN[contrast], "",
             "Each comparison uses split `s0`, training seeds 1000–1029 and prediction seed 3000. "
             + SCALES + " Brackets show combined bootstrap intervals over matched training seeds and "
             "test observations, keeping identical Adult records together. Each dataset link gives "
             "fixed-test intervals, policy decisions and full-precision evidence.", "", INTERPRETATION[contrast], ""]
    if contrast == "S1":
        lines.extend(["The fallback column counts selections per guard. The next column counts pairs "
                      "with at least one different test decision.", "",
                      "| Dataset | τ | Matched pairs | Fallback | Different decisions | Balanced accuracy Δ | Equalized-odds gap Δ |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    else:
        lines.extend(["| Dataset | Matched pairs | Balanced accuracy Δ | Equalized-odds gap Δ |",
                      "| --- | ---: | ---: | ---: |"])
    for report in reports:
        ds, account = report["dataset"], report["accounting"]
        name = f"{ds}-a-{contrast.lower()}-{report['family']}.md"
        cells = [f"[{DATASET_NAMES[ds]}]({name})"]
        if contrast == "S1":
            policy = account["policies"][report["left"]]
            cells.append(str(policy["threshold"]))
        cells.append(f"{len(account['paired_seeds'])}/30" + (" (valid-only)" if account["excluded_seeds"] else ""))
        if contrast == "S1":
            cells.extend([str(policy["fallback_selected"]), str(len(report["different_test_decisions_seeds"]))])
        for key in HEADLINES:
            estimate = _number(report["headline"][key]["estimate"], signed=True)
            cells.append(f"{estimate} {_bounds(report, 'combined', key)}")
        lines.append("| " + " | ".join(cells) + " |")
    if contrast == "S2":
        lines.extend(["", "## What the adaptive policy selected", "",
                      "FNR, FPR, weighted and RW-RF count selections over all decisions. Each seed contributes "
                      "three candidate fits. A dataset with only fallback decisions evaluates the forest against raw CEO.", "",
                      "| Dataset | FNR | FPR | Weighted | RW-RF | Fits with invalid rates | Selected with invalid rates |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for report in reports:
            account = report["accounting"]
            policy = account["policy"]
            costs = policy["selected_constraints"]
            fits = sum(v["planned"] - v["blocked_fits"] for v in policy["candidate_counts"].values())
            lines.append(f"| {DATASET_NAMES[report['dataset']]} | {costs['fnr']} | {costs['fpr']} | "
                         f"{costs['weighted']} | {policy['fallback_selected']} | {policy['invalid_rates']}/{fits} "
                         f"| {policy['selected_with_invalid_rates']} |")
        lines.extend(["", "## Accepted candidates versus the forest fallback", "",
                      "The comparator here is RW-RF. A candidate can outperform raw CEO and still lose "
                      "balanced accuracy or widen the gap relative to RW-RF. The last column counts each "
                      "affected acceptance once. A dash means there were no evaluable acceptances.", "",
                      "| Dataset | Lower balanced accuracy | Wider gap | Either |", "| --- | ---: | ---: | ---: |"])
        for report in reports:
            event = report["accounting"]["guard_events"][report["left"]]["deterioration"]
            lines.append(f"| {DATASET_NAMES[report['dataset']]} | " + " | ".join(_deterioration_counts(event)) + " |")
    return "\n".join([*lines, "", *_command(contrast)])
