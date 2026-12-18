"""Markdown summaries of Experiment A's registered reliability events."""

from scripts.reproduce import DATASET_NAMES


DESIGN = (
    "Experiment A varies the training seed (1000–1029) on split `s0` with prediction seed 3000. "
    "The two resampling methods also hold their training draws fixed at sampler seed 5000. "
    "All frequencies are conditional on these choices and the observed test set."
)
PAIRS = (
    "Each row compares the first system with the comparator on matched seeds. "
    "**Joint improvement** requires a strictly smaller equalized-odds gap and a loss of at most "
    "2 percentage points in balanced accuracy. **Recall deterioration** means favorable-class "
    "recall fell by more than 2 points in either group. Both events can occur on the same seed."
)
SYSTEM_NAMES = (
    "B and RW denote baseline and reweighted models. LR is logistic regression, RF a random forest, "
    "NN the neural-network control and ADB adversarial debiasing. RRS and URS use weighted and uniform "
    "resampling, respectively. EG denotes Exponentiated Gradient, CEO calibrated equalized odds "
    "and TO threshold optimization."
)
COUNTS = (
    "Counts show events / evaluable seeds. A dagger (†) marks a valid-only result with missing "
    "predictions or undefined required metrics. **Fixed** gives the single outcome implied by the "
    "verified training path or the validation support rule. Its counts document repeated checks. "
    "A dash means no evaluable trials. An observed count of zero still gets an interval when "
    "the event can vary across training seeds."
)
GUARD = (
    "The guard accepts CEO(ADB) only when the validation checks pass. Otherwise it selects RW-RF. "
    "The threshold τ is the minimum validation size for each group. Acceptance and fallback use "
    "all decisions. Among accepted candidates with both test results available, a **deterioration** "
    "means any lower balanced accuracy or higher equalized-odds gap than RW-RF. A fallback failure "
    "counts only when the guard selects that fallback. Thresholds reuse the same training seeds, "
    "so their counts cannot be pooled as independent trials."
)
COMMAND = [
    "Regenerate all reliability tables from the repository root in the reference environment.", "",
    "```powershell", r".\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.reliability_a",
    "```", "",
]


def _cell(event, *, intervals=True, mark_missing=False):
    n, k = event["evaluable"], event["numerator"]
    if not n:
        return "—"
    count = f"{k}/{n}"
    if event["structural_reason"]:
        if k not in (0, n):
            raise ValueError("A structurally fixed event cannot vary across seeds")
        value = "Yes" if k else "No"
        cell = f"{value} (fixed, {count})"
    elif intervals:
        lo, hi = event["wilson95"]
        cell = f"{count} · {event['rate']:.1%} [{100*lo:.1f}, {100*hi:.1f}]"
    else:
        cell = count
    return cell + ("†" if mark_missing and event["excluded"] else "")


def _guard_rows(report, *, overview=False):
    for guard in report["guards"]:
        cells = [str(guard["threshold"])]
        if overview:
            cells.insert(0, DATASET_NAMES[report["dataset"]])
        cells += [_cell(guard[key], intervals=not overview)
                  for key in ("acceptance", "fallback", "deterioration", "selected_fallback_failure")]
        yield "| " + " | ".join(cells) + " |"


def render_dataset(report, evidence_filename):
    dataset = report["dataset"]
    rows, entities = report["test_rows"], report["test_entities"]
    population = f"{rows:,} held-out rows" + (f" from {entities:,} entities" if rows != entities else "")
    lines = [
        f"# Training-seed reliability on {DATASET_NAMES[dataset]}", "",
        f"[Experiment A overview](experiment-a-reliability.md) · "
        f"[Full-precision results, seed exclusions and evidence]({evidence_filename})", "",
        f"The test set contains {population}. {DESIGN}", "",
        COUNTS + " Brackets show pointwise 95% Wilson intervals in percent. Fixed events have no interval.", "",
        "## Validation guard", "", GUARD, "",
        "| τ | Accepted | Fallback | Deterioration after acceptance | Failure after fallback selection |",
        "| ---: | ---: | ---: | ---: | ---: |", *_guard_rows(report), "",
    ]
    forced = [str(g["threshold"]) for g in report["guards"] if g["structural_support_rejection"]]
    if forced:
        lines.extend([f"At τ = {', '.join(forced)}, the smaller validation group fell below the minimum. "
                      "Every decision therefore used RW-RF, leaving no accepted candidates to evaluate.", ""])
    lines.extend([
        "## Matched comparisons", "", PAIRS, "",
        "The linked evidence identifies which group lost recall on each affected seed and which "
        "test metric deteriorated after each affected guard acceptance. Group 1 is the reference group.", "",
        SYSTEM_NAMES, "",
        "| Family | First system | Comparator | Joint improvement | Recall deterioration |",
        "| --- | --- | --- | ---: | ---: |",
    ])
    for row in report["comparisons"]:
        lines.append(f"| {row['contrast']} | {row['left']} | {row['right']} | "
                     f"{_cell(row['joint_improvement'], mark_missing=True)} | "
                     f"{_cell(row['recall_deterioration'], mark_missing=True)} |")
    lines.extend([
        "", "## Fit and prediction failures", "",
        "Each stage uses its own attempted count. A failed upstream fit can block a prediction request. "
        "Blocked requests are counted separately and excluded from prediction attempts. Each system "
        "appears once across comparisons. Guard choices are reported above.", "",
        "| System | Failed fits / attempted | Failed predictions / attempted | Blocked predictions | Completed predictions |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for arm, system in report["systems"].items():
        if system["fit_failure"] is not None:
            lines.append(f"| {arm} | {_cell(system['fit_failure'])} | {_cell(system['prediction_failure'])} | "
                         f"{system['blocked']} | {system['completed']} |")
    lines.extend([
        "", "## Constant and near-constant decisions", "",
        "Each system uses all its completed predictions, even when its comparator failed. A constant run "
        "predicts one class for every test row. Near-constant runs predict the less frequent class on "
        "strictly fewer than 2% of test rows and include constant runs.", "",
        "| System | Constant | Near-constant |", "| --- | ---: | ---: |",
    ])
    for arm, system in report["systems"].items():
        lines.append(f"| {arm} | {_cell(system['constant_predictions'], mark_missing=True)} | "
                     f"{_cell(system['near_constant_predictions'], mark_missing=True)} |")
    return "\n".join([*lines, "", *COMMAND])


def _comparison_index(reports):
    if reports.keys() != DATASET_NAMES.keys():
        raise ValueError("Expected one reliability report per dataset")
    index = {}
    for dataset in DATASET_NAMES:
        report = reports[dataset]
        rows = report["comparisons"]
        by_id = {(r["contrast"], r["tag"], r["left"], r["right"]): r for r in rows}
        if (report["dataset"] != dataset or len(by_id) != len(rows)
                or (index and by_id.keys() != next(iter(index.values())).keys())):
            raise ValueError(f"Inconsistent reliability comparisons for {dataset}")
        index[dataset] = by_id
    return index


def render_overview(reports):
    index = _comparison_index(reports)
    lines = [
        "# Experiment A reliability across training seeds", "", DESIGN, "",
        "Each dataset links to its event counts, pointwise 95% Wilson intervals, exclusions and "
        "prediction evidence. The last two columns count systems with at least one such run, "
        "including guard outputs. Near-constant decisions include constant decisions and require "
        "a minority prediction share below 2%.", "",
        "| Dataset | Test rows | Failed fits | Blocked predictions | Systems ever constant | Systems ever near-constant |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for dataset, title in DATASET_NAMES.items():
        report = reports[dataset]
        systems = report["systems"].values()
        raw = [s for s in systems if s["fit_failure"] is not None]
        failed = sum(s["fit_failure"]["numerator"] for s in raw)
        blocked = sum(s["blocked"] for s in raw)
        constant, near = (sum(s[key]["numerator"] > 0 for s in systems)
                          for key in ("constant_predictions", "near_constant_predictions"))
        lines.append(f"| [{title}]({dataset}-a-reliability.md) | {report['test_rows']:,} | {failed} | "
                     f"{blocked} | {constant} | {near} |")
    lines.extend([
        "", COUNTS, "", "## Validation guard", "", GUARD, "",
        "| Dataset | τ | Accepted | Fallback | Deterioration after acceptance | Failure after fallback selection |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for dataset in DATASET_NAMES:
        lines.extend(_guard_rows(reports[dataset], overview=True))
    lines.extend(["", "## Matched comparisons", "", PAIRS, "", SYSTEM_NAMES, ""])
    for key, title in (("joint_improvement", "Joint improvement"), ("recall_deterioration", "Recall deterioration")):
        lines.extend([
            f"### {title}", "",
            "| Family | First system | Comparator | " + " | ".join(DATASET_NAMES.values()) + " |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: |",
        ])
        for identity in next(iter(index.values())):
            contrast, _, left, right = identity
            cells = [_cell(rows[identity][key], intervals=False, mark_missing=True) for rows in index.values()]
            lines.append(f"| {contrast} | {left} | {right} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join([*lines, *COMMAND])
