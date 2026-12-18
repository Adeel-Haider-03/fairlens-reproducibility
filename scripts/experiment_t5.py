"""Table T5 and Figure F4. Match C4–C6 within each of the two registered experiments."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean

from research.run import configure_cpu

if __name__ == "__main__":
    configure_cpu(1)

from scripts import b_statistics, c5_predictions, experiment_a_f1 as f1, f1_tables, paired_statistics as stats
from scripts import reliability_events as events
from scripts.experiment_a_f1 import BA, GAP, DATASETS, SEEDS, _content, _linked
from scripts.reproduce import atomic_write
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


PAIRS = {key: pair for key, pair in f1.PAIRS.items() if key[0] in ("C4", "C5", "C6")}
SYSTEMS = sorted({n for pair in PAIRS.values() for n in pair})
BLOCKS = {"A": SEEDS, "B": b_statistics.SPLITS}
VIEWS = {"A": ("fixed_test", "combined"), "B": ("split",)}
EVENTS = ("joint_improvement", "recall_deterioration")
RECALL = ("group_0.recall", "group_1.recall")
BOOT_FIELDS = ("estimate", "interval", "valid_only_interval", "valid_replicates", "undefined_replicates")


def _registration(prior):
    paths = ["scripts/experiment_t5.py", "scripts/t5_lineage.py", "scripts/f1_tables.py",
             "scripts/b_statistics.py", "research/methods/postprocessing.py"]
    code = {**prior["report_code_sha256"], **{p: sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}}
    reg = {k: prior[k] for k in ("analysis_snapshot", "analysis_version", "manifest_id", "gates_sha256",
                                 "encoding", "include_protected", "prediction_seed")}
    return {**reg, "table": "T5", "figure": "F4", "report_version": 1, "report_code_sha256": code,
            "experiments": {"A": {"training_seeds": list(SEEDS), "split_seed": 2000},
                            "B": {"split_seeds": list(BLOCKS["B"]), "training_seed": 1000}},
            "bootstrap": {**prior["bootstrap"], "resampling_unit": {"A": "matched training seed", "B": "split"},
                          "conditioning": {"A": "s0, original fits at p0", "B": "Finite dataset and partition mechanism, overlapping test sets"}},
            "event_margin": float(events.MARGIN), "contrast": "left_minus_right"}


def _close(x, y):
    return x == y or (x is not None and y is not None and isclose(x, y, abs_tol=1e-14, rel_tol=0))


def _split_metrics(b, name, s):
    """Check B against integer confusion counts, including the exact two-point event threshold."""
    receipt = b["inputs"][name][str(s)]
    columns = b["systems"][name]["endpoints"]

    def value(key):
        return columns[key]["block_values"][str(s)]

    if receipt["prediction_status"] != "completed":
        if any(value(k) is not None for k in (BA, GAP, *RECALL)):
            raise ValueError("A missing prediction has a split value")
        return events.unavailable(receipt)
    counts = []
    for prefix in ("group_0.", "group_1."):
        tp, fp, pos, neg = [value(prefix+k) for k in ("true_positive", "false_positive", "actual_favorable", "actual_adverse")]
        if (not all(isinstance(x, (float, int)) and int(x) == x for x in (tp, fp, pos, neg))
                or not (0 <= tp <= pos and 0 <= fp <= neg and min(pos, neg) > 0)):
            raise ValueError("Invalid group confusion counts")
        counts.append(tuple(map(int, (tp, fp, pos, neg))))
    tp, fp, pos, neg = map(sum, zip(*counts))
    t0, t1 = [Fraction(t, p) for t, _, p, _ in counts]
    f0, f1 = [Fraction(f, n) for _, f, _, n in counts]
    ba = (Fraction(tp, pos) + Fraction(neg-fp, neg))/2
    gap = max(abs(t0-t1), abs(f0-f1))
    if (pos + neg != b["splits"][str(s)]["test_rows"]
            or any(not _close(value(k), float(v)) for k, v in zip((BA, GAP, *RECALL), (ba, gap, t0, t1)))):
        raise ValueError(f"{name} {s}: B metrics differ from confusion counts")
    return dict(zip((BA, GAP, *events.RECALL), (ba, gap, t0, t1)))


def _coverage(prior, experiment, names, row):
    """Attempted predictions exclude dependency blocks. Failed fits have separate denominators."""
    arms, excluded = {}, {}
    for name in names:
        items = prior["inputs"][name]
        counts = c5_predictions._counts(list(items.values()))
        recorded = row["arms"][name] if experiment == "A" else prior["systems"][name]["accounting"]
        if (set(items) != set(map(str, BLOCKS[experiment])) or any(counts[k] != x for k, x in recorded.items())
                or counts["attempted"] + counts["blocked"] != counts["planned"]):
            raise ValueError(f"{name}: inconsistent coverage")
        arms[name] = {**counts, "attempted_fits": counts["planned"] - counts["blocked_fits"]}
        for s, item in items.items():
            if item["prediction_status"] != "completed":
                excluded.setdefault(s, {})[name] = events.unavailable(item)
    paired = [s for s in BLOCKS[experiment] if str(s) not in excluded]
    paired_key = "paired_seeds" if experiment == "A" else "paired_splits"
    if (paired != row[paired_key] or excluded != row["excluded"]
            or bool(excluded) != row["valid_only_due_to_run_failures"]):
        raise ValueError(f"{names}: paired inventory disagrees with receipts")
    return {"paired": paired, "excluded": excluded, "arms": arms, "valid_only": bool(excluded)}


def _a_endpoint(key, paired, entry, original):
    summary = original["headline"][key]
    x = {s: entry["block_values"][str(s)] for s in paired}
    if (summary != original["matched_endpoints"][key] or summary["metric_valid_pairs"] != len(paired)
            or summary["estimate"] != entry["estimate"] or not _close(summary["estimate"],
                summary["left_mean_on_valid_pairs"] - summary["right_mean_on_valid_pairs"])
            or any(entry[v] != original["views"][v]["endpoints"][key] for v in VIEWS["A"])):
        raise ValueError("A matched estimates or intervals differ from the C4–C6 source")
    # The frozen paired aggregate averages (left - right) in each draw.
    # Its original block differences permit a replay with a zero right arm.
    replay = stats.bootstrap_scalar_runs(x, dict.fromkeys(paired, 0.), pairing="matched")
    if any(entry["fixed_test"][k] != replay[k] for k in BOOT_FIELDS):
        raise ValueError("A training-seed bootstrap disagrees with F1")
    return {**entry, "left_mean": summary["left_mean_on_valid_pairs"],
            "right_mean": summary["right_mean_on_valid_pairs"]}


def _a_events(verified, row, original):
    paired, excluded = verified["paired"], verified["excluded"]
    structural = row["structural_evidence"]
    if bool(structural) != row["verified_fixed"]:
        raise ValueError("A event scope differs from the seed-invariance evidence")
    result = {}
    for kind in EVENTS:
        e = original[kind]
        hits = set(e["positive_seeds"])
        outcomes = {s: s in hits if s in paired else " / ".join(excluded[str(s)][n] for n in
                    (row["left"], row["right"]) if n in excluded[str(s)]) for s in SEEDS}
        expected = json.loads(_content(events.event(outcomes, structural)))
        if any(e[k] != x for k, x in expected.items()):
            raise ValueError("A reliability denominators or intervals disagree with the matched pairs")
        if kind == "joint_improvement":
            for s in paired:
                ba = row["endpoints"][BA]["block_values"][str(s)]
                gap = row["endpoints"][GAP]["direction"][str(s)]
                # Use the original exact confusion-ratio decision at the BA boundary.
                if (gap >= 0 and s in hits) or (gap < 0 and not _close(ba, -.02) and (ba >= -.02) != (s in hits)):
                    raise ValueError("Joint event differs from F1")
        elif (set(e["triggered_by_seed"]) != set(map(str, hits))
              or any(not v or set(v) - set(events.RECALL) for v in e["triggered_by_seed"].values())):
            raise ValueError("Recall loss is missing its group")
        result[kind] = e
    return result


def _training(key, ds, prior_dir, a, event_row, row, reg):
    original, src = _linked(prior_dir, f1.stem(ds, *key))
    account = original["accounting"]
    f1._check_prior(ds, key, original, account, a, reg)
    plan = _coverage(a, "A", PAIRS[key], row)
    paired = plan["paired"]
    if (src != row["source"] or paired != account["paired_seeds"] or row["arms"] != account["arms"]
            or f1._fixed(*PAIRS[key], original, paired) != row["fixed_reason"]):
        raise ValueError("A evidence differs from F1")
    ids = [[a["inputs"][name][str(s)]["prediction_run_id"] for s in paired] for name in PAIRS[key]]
    if f1._check_views(original, reg, paired, ids) != row["test_resampling"]:
        raise ValueError("A interval design differs from F1")
    recall = {k: original["matched_endpoints"][k] for k in RECALL}
    if any(e["metric_valid_pairs"] != len(paired) or not _close(e["estimate"],
           e["left_mean_on_valid_pairs"] - e["right_mean_on_valid_pairs"]) for e in recall.values()):
        raise ValueError("A recall is not measured on the matched pairs")
    return {**plan, "source": src, "verified_fixed": row["verified_fixed"],
            "endpoints": {k: _a_endpoint(k, paired, row["endpoints"][k], original) for k in (BA, GAP)},
            "events": _a_events(plan, row, event_row), "recall": {k: e["estimate"] for k, e in recall.items()}}


def _splits(key, b, row, exact):
    names = PAIRS[key]
    plan = _coverage(b, "B", names, row)
    paired = plan["paired"]
    expected = b_statistics.paired_events(*(exact[n] for n in names))
    if row["pairing"] != "matched" or json.loads(_content(expected)) != row["events"]:
        raise ValueError("B events differ from exact confusion counts")
    endpoints, recall = {}, {}
    for k in (BA, GAP, *RECALL):
        entry = row["endpoints"][k]
        vals = [b["systems"][n]["endpoints"][k]["block_values"] for n in names]
        x, y = [{s: v[str(s)] for s in paired} for v in vals]
        blocks = {str(s): x[s]-y[s] if s in paired else None for s in BLOCKS["B"]}
        if (blocks != entry["block_values"] or entry["descriptives"]["metric_valid"] != len(paired)
                or entry["undefined_reasons"] or entry["valid_only"] != plan["valid_only"]
                or not _close(entry["estimate"], mean(x[s]-y[s] for s in paired))):
            raise ValueError(f"B {key} {k}: values differ from matched predictions")
        if k in RECALL:
            recall[k] = entry["estimate"]
            continue
        replay = stats.bootstrap_split_differences(x, y)
        if any(entry[field] != replay[field] for field in BOOT_FIELDS):
            raise ValueError("B split bootstrap disagrees with its source")
        endpoints[k] = {"estimate": entry["estimate"], "left_mean": mean(x.values()), "right_mean": mean(y.values()),
                        "block_values": blocks, "split": {field: entry[field] for field in BOOT_FIELDS}}
    return {**plan, "verified_fixed": False, "endpoints": endpoints, "events": row["events"], "recall": recall}


def _shared(a, b):
    for k in (BA, GAP):
        if a["endpoints"][k]["block_values"]["1000"] != b["endpoints"][k]["block_values"]["2000"]:
            raise ValueError("Shared difference differs at s0/m0")
    if a["excluded"].get("1000") != b["excluded"].get("2000"):
        raise ValueError("Shared failure differs at s0/m0")
    for kind in EVENTS:
        x, y = a["events"][kind], b["events"][kind]
        if (1000 in x["positive_seeds"]) != (2000 in y["positive_splits"]):
            raise ValueError("Shared event differs at s0/m0")
    x, y = a["events"]["recall_deterioration"], b["events"]["recall_deterioration"]
    if x["triggered_by_seed"].get("1000") != y["groups_by_split"].get("2000"):
        raise ValueError("Shared recall group differs at s0/m0")


def _common_parent(ceo, to, direct):
    """Check the C6 identity on each common block before any averaging."""
    shared = sorted(set(ceo["paired"]) & set(to["paired"]))
    if shared != direct["paired"] or not shared:
        raise ValueError("C6 requires the C5 common successful pairs")
    result = {}
    for k in (BA, GAP):
        x, y, z = [row["endpoints"][k] for row in (ceo, to, direct)]
        vals = [(x["block_values"][str(s)], y["block_values"][str(s)], z["block_values"][str(s)]) for s in shared]
        if any(not _close(a-b, c) for a, b, c in vals):
            raise ValueError("C6 difference disagrees with C5 on a shared block")
        m, n = mean(v[0] for v in vals), mean(v[1] for v in vals)
        if not _close(m-n, z["estimate"]):
            raise ValueError("C6 mean disagrees with C5 on the intersection")
        result[k] = {"ceo_minus_parent": m, "to_minus_parent": n}
    return result


def _dataset(ds, folder, registration, prior):
    from scripts.t5_lineage import check
    a, b, ap, bp, sources = f1._priors(folder, ds, prior)
    report, src = _linked(folder, ds+"-a-f1")
    _, ledger = verified_ledger(FROZEN, require_frozen=True)
    f1_tables._validate(ds, report, ledger)
    if (report["overlap"] != sources or a["margin"] != registration["event_margin"]
            or any(report[k] != v for k, v in prior.items())
            or any(b["bootstrap"][k] != prior["bootstrap"][k] for k in
                   ("replicates", "seed", "rng", "confidence_level", "interval_method"))
            or b["resampling_unit"] != "split" or b["conditioning"] != registration["bootstrap"]["conditioning"]["B"]):
        raise ValueError(f"{ds}: incompatible A or B design or sources")
    lineage = check(ds, a, b)
    fp = f1._comparisons(report)
    exact = {name: {s: _split_metrics(b, name, s) for s in BLOCKS["B"]} for name in SYSTEMS}
    rows = {}
    for key, (left, right) in PAIRS.items():
        family, tag = key
        training = _training(key, ds, folder, a, ap[key], fp[key], prior)
        splits = _splits(key, b, bp[key], exact)
        _shared(training, splits)
        rows[key] = {"contrast": family, "tag": tag, "left": left, "right": right, "A": training, "B": splits}
        if family == "C6":
            for exp in BLOCKS:
                direct = rows[key][exp]
                direct["common_parent"] = _common_parent(rows["C5", "ceo-"+tag][exp], rows["C5", "to-"+tag][exp], direct)
    for exp in BLOCKS:
        counts = {c: sum(len(row[exp]["paired"]) for (family, _), row in rows.items() if family == c)
                  for c in ("C4", "C5", "C6")}
        if counts != lineage[exp]["matched_pairs"]:
            raise ValueError("T5 paired counts disagree with verified lineage")
    return {**registration, "dataset": ds, "sources": {**sources, "F1": src},
            "lineage": lineage, "comparisons": list(rows.values())}


def generate(prior_dir, output_dir):
    prior = f1._registration()
    registration = _registration(prior)
    reports = {}
    for ds in DATASETS:
        r = _dataset(ds, prior_dir, registration, prior)
        data = _content(r)
        reports[ds] = (json.loads(data), f"{ds}-t5-{sha256(data).hexdigest()[:16]}.json")
        print(ds, "22 comparisons checked across both designs", flush=True)
    if registration != _registration(f1._registration()):
        raise ValueError("T5 sources changed during analysis")
    output_dir.mkdir(parents=True, exist_ok=True)
    for report, name in reports.values():
        atomic_write(output_dir / name, _content(report))
    return reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-dir", type=Path, default=ROOT / "paper/tables")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/tables")
    args = parser.parse_args(argv)
    try:
        from scripts.t5_tables import publish
        reports = generate(args.prior_dir, args.output_dir)
        print(publish(reports, args.output_dir).resolve())
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"T5 analysis failed: {exc}\n")


if __name__ == "__main__":
    main()
