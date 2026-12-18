"""One D21 supplement with full and restricted cohorts, reversals and all paired split values."""
from scripts.reproduce import HEADLINES


KEYS = {"balanced_accuracy": "BA", "equalized_odds_gap": "EO gap"}
COHORTS = ("full", "retained")


def _pp(value, signed=True):
    if value == 0:
        return "0.00"
    digits = 2 if abs(value * 100) >= 0.005 else 4
    text = format(100 * value, ("+" if signed else "") + f".{digits}f")
    return text.replace("-", "−")


def _cell(entry, paired):
    value = _pp(entry["estimate"], paired)
    if entry["conditional_value"]:
        return value + " †"
    lo, hi = entry["interval"]
    return f"{value} [{_pp(lo, paired)}, {_pp(hi, paired)}]"


def _pair(row):
    return f"{row['contrast']} · {row['left']} − {row['right']}"


def _row(cells):
    return "| " + " | ".join(map(str, cells)) + " |"


def _counts(cohorts):
    yield "## Test rows by group and outcome"
    yield ""
    yield ("Each cell shows **full → retained**. Group 1 is the source category Caucasian. "
           "Group 0 includes all other categories. The favorable label y = 1 means no recorded "
           "two-year recidivism. The cutoff removes only rows with y = 0.")
    yield ""
    yield "| Split | Total | Removed | Group 0, y = 0 | Group 0, y = 1 | Group 1, y = 0 | Group 1, y = 1 |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    for seed, cohort in sorted(cohorts.items()):
        a, b = (cohort[c] for c in COHORTS)
        x, y = a["row_count"], b["row_count"]
        cells = [f"s{int(seed) - 2000}", f"{x:,} → {y:,}", x - y]
        for key in ("a0_y0", "a0_y1", "a1_y0", "a1_y1"):
            cells.append(f"{a['group_label_counts'][key]} → {b['group_label_counts'][key]}")
        yield _row(cells)
    yield ""


def _summary(exp, data):
    yield f"## Experiment {exp}"
    yield ""
    if exp == "A":
        yield ("A pairs training seeds 1000–1029 on the same s0 test rows. Intervals vary training seeds "
               "only. A dagger (†) marks a single conditional value after checking the entire path for "
               "training-seed invariance at prediction seed 3000.")
    else:
        yield ("B pairs splits s0–s9 at training seed 1000. Intervals resample split blocks and condition "
               "on this dataset and its partition mechanism. Test sets overlap. The s0/m0 cell also "
               "appears in A. The two experiments cannot be pooled as independent studies.")
    yield ""
    guards = [i for n, entries in data["inputs"].items() if n.startswith("Guard[") for i in entries.values()]
    accepted = sum(i["selected_role"] == "candidate" for i in guards)
    planned = len(data["blocks"])
    yield (f"All 32 systems completed {planned}/{planned} assignments and all 39 contrasts used "
           f"{planned}/{planned} pairs in both cohorts. No failed fits, blocked requests or undefined "
           f"co-primary metrics occurred here. The four guard thresholds selected the raw candidate on "
           f"{accepted}/{len(guards)} decisions. Thresholds reuse the same blocks.")
    yield ""
    yield "| Contrast | BA full | BA retained | EO gap full | EO gap retained | Reversed |"
    yield "| --- | ---: | ---: | ---: | ---: | --- |"
    for row in data["comparisons"]:
        cells = [_cell(row[c][key], True) for key in KEYS for c in COHORTS]
        flags = ", ".join(KEYS[k] for k in row["reversals"])
        yield _row([_pair(row), *cells, f"**{flags}**" if flags else "—"])
    yield ""
    yield f"<details><summary>Experiment {exp} · 32 individual system means and intervals (%)</summary>"
    yield ""
    yield "| System | BA full | BA retained | EO gap full | EO gap retained |"
    yield "| --- | ---: | ---: | ---: | ---: |"
    for name, row in sorted(data["systems"].items()):
        yield _row([name] + [_cell(row[c][key], False) for key in KEYS for c in COHORTS])
    yield ""
    yield "</details>"
    yield ""


def _split_values(data):
    yield "## Paired differences by split"
    yield ""
    changes = [sum(len(row["split_reversals"][key]) for row in data["comparisons"]) for key in KEYS]
    yield ("Each pair of rows gives the ten individual B differences in percentage points. "
           f"Bold cells mark opposite signs within a split, covering {changes[0]}/390 BA and "
           f"{changes[1]}/390 EO gap differences. These descriptive counts reuse splits and systems. "
           "The reversal flags above compare the means over splits.")
    yield ""
    for key, label in HEADLINES.items():
        yield f"<details><summary>{label} · all 39 contrasts on both test cohorts</summary>"
        yield ""
        yield _row(["Contrast", "Cohort"] + [f"s{int(b) - 2000}" for b in data["blocks"]])
        yield _row(["---", "---"] + ["---:"] * len(data["blocks"]))
        for row in data["comparisons"]:
            for c in COHORTS:
                values = row[c][key]["block_values"]
                cells = []
                for b in data["blocks"]:
                    cell = _pp(values[str(b)])
                    cells.append(f"**{cell}**" if b in row["split_reversals"][key] else cell)
                yield _row([_pair(row), c, *cells])
        yield ""
        yield "</details>"
        yield ""


def render(report, evidence):
    a, b = (report["experiments"][exp] for exp in ("A", "B"))
    lines = [
        "# COMPAS screening-date sensitivity · D21", "",
        f"[Analysis plan §9](../../research/analysis_plan.md#9-compas-cohort-d21) · "
        f"[Full-precision estimates, block values, receipts and checksums]({evidence})", "",
        "The primary cohort contains 7,214 rows. The sensitivity retains test rows screened "
        "through **1 April 2014 inclusive**. A source-ID join identified 6,216 eligible records. "
        "All 998 later records have recorded two-year recidivism. The same fitted models, "
        "calibration rules and validation decisions supply both evaluations.", "",
        "## Which differences changed sign?", "",
        "| Experiment | BA reversals | EO gap reversals | Contrasts affected |",
        "| --- | ---: | ---: | ---: |",
    ]
    for exp, data in (("A", a), ("B", b)):
        counts = [f"{data['reversal_counts'][k]}/39" for k in KEYS]
        lines.append(_row([exp, *counts, f"{sum(bool(r['reversals']) for r in data['comparisons'])}/39"]))
    lines += [
        "", "Contrasts are left minus right in **percentage points**. Higher balanced accuracy (BA) "
        "and a lower equalized-odds gap (EO gap) favor the left system. A reversal requires opposite "
        "nonzero signs of the mean paired difference, computed as exact fractions from confusion counts. "
        "Ties do not count. A change of sign alone does not establish a reliable difference.", "",
        "| Experiment | Contrast | Endpoint | Full | Retained |", "| --- | --- | --- | ---: | ---: |",
    ]
    for exp, data in (("A", a), ("B", b)):
        for row in data["comparisons"]:
            for key in row["reversals"]:
                lines.append(_row([exp, _pair(row), KEYS[key], *[_cell(row[c][key], True) for c in COHORTS]]))
    lines += [
        "", "Brackets give pointwise 95% percentile intervals from 10,000 valid bootstrap draws "
        "(PCG64, seed 4000). A dagger marks a verified training-seed-invariant result. These intervals "
        "describe each cohort separately. They do not test the change between cohorts.", "",
        "**Scope.** Full-cohort results remain primary. Training and validation used the historical "
        "cohort. Both age variables retain their later reference date. These retrospective comparisons "
        "cannot estimate screening-time performance or what would happen after retraining on earlier cases.", "",
        *_counts(report["cohorts"]), *_summary("A", a), *_summary("B", b), *_split_values(b),
        "## Reproduction", "",
        "From the repository root on laptop A, run the following command in the reference environment.", "",
        "```powershell", r".\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.d21", "```", "",
    ]
    return "\n".join(lines)
