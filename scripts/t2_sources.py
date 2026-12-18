"""Compare the historical rung with the archived FYP cache and IEEE Table II.

The two sources have different aggregation evidence. Numerical agreement at
four decimal places is distinct from reproducing the training procedure.
"""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from statistics import mean, pstdev
from zipfile import ZipFile

from research.registry import DATASETS, LEGACY_FAMILIES
from scripts.legacy_accounting import ARCHIVE_HASH, ARCHIVE_NAME, require
from scripts.legacy_partition_accounting import SEEDS, SOURCES
from scripts.run_measured_pilot import ROOT, sha


ARCHIVE = ROOT.parent / "FairLearn-archives" / ARCHIVE_NAME
TABLE = ROOT / "docs/phase2/t2_table_ii_2026-12-14.tsv"
TABLE_HASH = "74dd5d2085fd00fbb300add9127ebd28e7007aebe04e133e47680d3f1d725d65"
ENDPOINTS = ("accuracy", "balanced_accuracy", "spd", "di", "aod", "eod")
FYP = {"original": "baseline", "reweigh": "reweighing", "reweigh_adb": "adb",
       "reweigh_adb_ceo": "historical_guard"}
PAPER = {"Original": "baseline", "SMOTE": "smote", "Reweigh": "reweighing",
         "Reweigh + ADB": "adb", "Reweigh + ADB + CEO": "historical_guard"}


def _archive():
    """Read only aggregate mitigation results. The top-level baseline is a label base rate."""
    require(sha(ARCHIVE) == ARCHIVE_HASH, "FYP preservation ZIP differs")
    caches, evidence = {}, {}
    targets = {spec[1:]: d for d, spec in SOURCES.items()}
    with ZipFile(ARCHIVE) as archive:
        for name in sorted(archive.namelist()):
            if not (name.startswith("working-copy/backend/cache/") and name.endswith("/results.json")):
                continue
            raw = archive.read(name)
            obj = json.loads(raw)
            cfg = obj["config"]
            dataset = targets.get((cfg["target_column"], cfg["protected_attribute"], cfg["privileged_value"]))
            require(dataset in DATASETS and dataset not in caches and cfg["favorable_value"] is None
                    and tuple(obj["seeds"]) == SEEDS and obj["n_seeds"] == cfg["n_seeds"] == len(SEEDS),
                    "Unexpected historical cache identity or assignment")
            cache = obj["mitigation_results"]
            require(set(cache) == set(LEGACY_FAMILIES) and all(set(cache[f]) == set(FYP) for f in cache),
                    "Incomplete FYP family or mitigation stage")
            caches[dataset] = cache
            evidence[dataset] = {"member": name, "sha256": sha256(raw).hexdigest()}
    require(set(caches) == set(DATASETS), "Missing FYP aggregate cache")
    return caches, evidence


def _paper():
    require(sha(TABLE) == TABLE_HASH, "IEEE Table II transcription differs")
    with TABLE.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        require(reader.fieldnames == ["family", "method", *ENDPOINTS], "Unexpected paper endpoints")
        rows = list(reader)
    require([(r["family"], r["method"]) for r in rows] ==
            [(f, m) for f in LEGACY_FAMILIES for m in PAPER], "Unexpected Table II layout")
    return {(r["family"], r["method"]): {k: float(r[k]) for k in ENDPOINTS} for r in rows}


def _historical(records):
    by_cell = defaultdict(dict)
    for r in records:
        if r["rung"] != "historical" or r["stage"] not in FYP.values():
            continue
        key = (r["dataset"], r["family"], r["stage"])
        seed = r["legacy_seed"]
        expected = "favorable" if r["dataset"] == "adult" else "adverse"
        require(r["positive_outcome"] == expected, "Historical outcome polarity changed")
        allowed = {"ceo_fnr", "ceo_fpr", "ceo_weighted", "reweighing"} if r["stage"] == "historical_guard" else {r["stage"]}
        require(r["source_stage"] in allowed and seed not in by_cell[key], "Invalid source or duplicate historical seed")
        by_cell[key][seed] = r
    require(set(by_cell) == {(d, f, s) for d in DATASETS for f in LEGACY_FAMILIES for s in FYP.values()}
            and all(set(cell) == set(SEEDS) for cell in by_cell.values()), "Incomplete historical comparison grid")
    return {key: [cell[s] for s in SEEDS] for key, cell in by_cell.items()}


def _numbers(source, values, target, target_sd):
    valid = [v for v in values if v is not None]
    raw_mean = mean(valid) if valid else None
    once = round(raw_mean, 4) if valid else None
    estimate, sd = once, None
    if source == "fyp" and valid:
        # Archived fairness_engine._compute_metrics then main.aggregate_seed_results.
        rounded = [round(v, 4) for v in valid]
        estimate = round(sum(rounded) / len(rounded), 4)
        sd = round(pstdev(rounded), 4)
    # A different or unknown denominator cannot establish a five-index match.
    comparable = len(valid) == len(SEEDS) and target is not None
    difference = round(estimate - target, 4) if comparable else None
    status = "unavailable" if not comparable else ("match" if difference == 0 else "discrepancy")
    return {"source_value": target, "decimal_places": 4, "valid_seeds": len(valid),
            "reconstructed_mean": raw_mean, "rounded_once": once, "reconstructed_at_precision": estimate,
            "difference": difference, "status": status, "source_population_sd": target_sd,
            "reconstructed_population_sd_at_precision": sd,
            "population_sd_matches": sd == target_sd if comparable and target_sd is not None else None}


def _compare(source, dataset, family, method, stage, cell, targets):
    selected = [r["source_stage"] for r in cell]
    caveats = []
    if source == "paper":
        caveats.append("Run count, seeds, aggregation, split ratio and balancing procedure unspecified.")
        if stage == "smote":
            caveats.append("No Track L SMOTE arm. Table II gives no variant. D18 resamples existing rows.")
        if stage in ("adb", "historical_guard"):
            caveats.append("ADB integration unspecified.")
        if stage == "historical_guard":
            caveats.append("CEO fitting data and constraint unspecified.")
    else:
        caveats.append("Archive stores aggregate mitigation metrics without individual seed metrics.")
    if stage == "adb":
        caveats.append("The reconstructed ADB trains its own classifier and ignores instance weights.")
    if stage == "historical_guard":
        caveats.append(f"Historical policy selected reweighing on {selected.count('reweighing')}/{len(cell)} indices.")
    for k in ENDPOINTS:
        values = []
        reasons = []
        for r in cell:
            m = r["metrics"]
            item = (m["overall"]["metrics"] if k in ("accuracy", "balanced_accuracy") else m["fairness"])[k]
            values.append(item["value"])
            if item["value"] is None:
                reasons.append(f"Seed {r['legacy_seed']} undefined ({item['reason']}).")
        if targets[k] is None:
            reasons.append("Undefined source value.")
        yield {"source": source, "dataset": dataset, "family": family, "stage": stage,
               "source_method": method, "endpoint": k,
               "positive_outcome": cell[0]["positive_outcome"] if cell else "favorable",
               "sources_42_to_46": ",".join(selected),
               "aggregation": "five rounded seed values averaged and rounded" if source == "fyp" else "unspecified",
               "comparability": "no matching arm" if not cell else
                   ("archived aggregate" if source == "fyp" else "descriptive only"),
               **_numbers(source, values, targets[k], targets.get(k + "_std")),
               "caveat": " ".join(caveats + reasons)}


def compare_sources(records):
    """Return flat per-endpoint comparison rows and aggregate provenance."""
    cells = _historical(records)
    caches, cache_evidence = _archive()
    paper = _paper()
    rows = []
    for d in DATASETS:
        for f in LEGACY_FAMILIES:
            for method, stage in FYP.items():
                rows.extend(_compare("fyp", d, f, method, stage, cells[d, f, stage], caches[d][f][method]))
    for (f, method), targets in paper.items():
        stage = PAPER[method]
        cell = [] if stage == "smote" else cells["adult", f, stage]
        rows.extend(_compare("paper", "adult", f, method, stage, cell, targets))
    counts = {}
    for source in ("fyp", "paper"):
        totals = Counter(r["status"] for r in rows if r["source"] == source)
        counts[source] = {k: totals[k] for k in ("match", "discrepancy", "unavailable")}
    evidence = {
        "counts": counts,
        "comparison": "Reconstructed historical test estimate minus source at four decimals. Status refers to "
                      "numerical agreement of the mean. EOD is the signed TPR gap per paper equation 3.",
        "fyp": {"archive": ARCHIVE_NAME, "sha256": ARCHIVE_HASH, "caches": cache_evidence,
                "stages": FYP, "seeds": list(SEEDS),
                "aggregation": "Archived backend/fairness_engine.py lines 349-414 rounds each seed to four decimals. "
                               "backend/main.py lines 47-84, 440-441 and 496-508 averages defined values and reports "
                               "the population SD, both rounded to four decimals. Rounded_once shows the alternative "
                               "of rounding only the full-precision mean.",
                "rounding_changes": sum(r["rounded_once"] != r["reconstructed_at_precision"] for r in rows
                                       if r["source"] == "fyp")},
        "paper": {"doi": "10.1109/TENSYMP63728.2025.11145004", "table": "II", "pdf_page": 6,
                  "pdf_sha256": "b3e7c26db4ec3f731c0a02aa229fbfe2c18c6060497e9384f4372ce976f6ce52",
                  "transcription": TABLE.relative_to(ROOT).as_posix(), "sha256": TABLE_HASH,
                  "scope": "Table II Adult. The RF row printed as '4 Original' is indexed as Original. "
                           "The source aggregation is unspecified. Compare the five-index mean rounded once. "
                           "No numerical match establishes procedural identity or the cause of a discrepancy.",
                  "stages": PAPER},
    }
    return rows, evidence
