"""Recheck C1–C3 predictions, both A interval views, B split draws and D17's common training samples."""
from hashlib import sha256
import json
from statistics import mean

from scripts import b_statistics, experiment_a_f1 as f1, f1_tables, paired_statistics as stats
from scripts import reliability_events as events, t3_scores, t5_lineage
from scripts.experiment_a_f1 import BA, GAP, SEEDS, _linked, _content
from scripts.verify_analysis_snapshot import FROZEN, verified_ledger


SPLITS = b_statistics.SPLITS
PAIRS = {k: pair for k, pair in f1.PAIRS.items() if k[0] in ("C1", "C2", "C3")}
CONDITIONS = ("onehot-in", "onehot-out", "ordinal-in", "ordinal-out")
FIELDS = ("estimate", "interval", "valid_only_interval", "valid_replicates", "undefined_replicates")


def _representation_draws(store, folder, ds, b, source):
    """D17 reuses the same row order across encodings and access conditions, with different X."""
    d, ref = _linked(folder, ds+"-d")
    if (d["experiment"] != "D" or d["dataset"] != ds or d["experiment_b"] != source or d["splits"] != b["splits"]
            or (d["training_seed"], d["prediction_seed"], d["sampler_seed"]) != (1000, 3000, 5000)
            or set(d["inputs"]) != set(CONDITIONS)):
        raise ValueError("Incompatible D reference or seed design")
    seen = set()
    for name in ("RRS-ADB", "URS-ADB"):
        for split, expected in b["inputs"][name].items():
            if d["inputs"]["onehot-in"][name][split] != expected:
                raise ValueError("D17 reference differs from B")
            for condition in CONDITIONS:
                record = d["inputs"][condition][name][split]
                run = t3_scores._run_id(record["fit_run_id"])
                if (run in seen or record["system"] != name or record["split_seed"] != int(split)
                        or record["training_seed"] != 1000 or record["fit_status"] != "success"
                        or record["fit_training_sha256"] != expected["fit_training_sha256"]
                        or sha256((store/run/"training.npz").read_bytes()).hexdigest() != expected["fit_training_sha256"]):
                    raise ValueError("D17 training arrays changed across conditions")
                seen.add(run)
    return {"source": ref, "conditions": list(CONDITIONS), "checked_training_files": len(seen)}


def _training(folder, ds, key, a, values, event_row, row, counterpart, reg):
    report, source = _linked(folder, f1.stem(ds, *key))
    account = report["accounting"]
    f1._check_prior(ds, key, report, account, a, reg)
    left, right = PAIRS[key]
    reason = f1._fixed(left, right, report, list(SEEDS))
    ids = [[a["inputs"][n][str(s)]["prediction_run_id"] for s in SEEDS] for n in PAIRS[key]]
    if (source != row["source"] or row["paired_seeds"] != list(SEEDS) or row["fixed_reason"] != reason
            or account["paired_seeds"] != list(SEEDS) or account["excluded_seeds"] or row["excluded"]
            or f1._check_views(report, reg, list(SEEDS), ids) != row["test_resampling"]):
        raise ValueError("C1–C3 training seed evidence differs from F1")
    x, y, lx, ly = ({s: values[arm][s][i] for s in SEEDS} for i in (0, 1) for arm in (left, right))
    for k in (BA, GAP):
        result = f1._endpoint(k, list(SEEDS), x, y, lx, ly, report, counterpart, reason)
        if json.loads(_content(result)) != row["endpoints"][k]:
            raise ValueError(f"{ds} {key} {k}: A endpoint differs from saved predictions")
    ev = json.loads(_content(events.paired_events(lx, ly, row["structural_evidence"])))
    if bool(reason) != bool(row["structural_evidence"]) or any(event_row[k] != v for k, v in ev.items()):
        raise ValueError(f"{ds} {key}: A events differ")
    return {"source": source, "verified_fixed": bool(reason), "events": ev, "endpoints": row["endpoints"]}


def _splits(key, values, row):
    if row["pairing"] != "matched" or row["paired_splits"] != list(SPLITS) or row["excluded"]:
        raise ValueError("Expected complete C1–C3 split coverage")
    left, right = PAIRS[key]
    exact = [{s: values[arm][s][1] for s in SPLITS} for arm in (left, right)]
    ev = json.loads(_content(b_statistics.paired_events(*exact)))
    if ev != row["events"]:
        raise ValueError("B events differ from held-out decisions")
    endpoints = {}
    for k in (BA, GAP):
        x, y = [{s: values[arm][s][0][k] for s in SPLITS} for arm in (left, right)]
        e = row["endpoints"][k]
        result = stats.bootstrap_split_differences(x, y)
        if (e["block_values"] != {str(s): x[s]-y[s] for s in SPLITS}
                or e["descriptives"]["mean"] != mean(x[s]-y[s] for s in SPLITS)
                or e["descriptives"]["metric_valid"] != len(SPLITS) or e["valid_only"]
                or any(result[field] != e[field] for field in FIELDS)):
            raise ValueError("B split estimates differ from held-out predictions")
        endpoints[k] = {"estimate": e["estimate"], "block_values": e["block_values"],
                        "split": {f: e[f] for f in FIELDS}}
    return {"verified_fixed": False, "endpoints": endpoints, "events": ev}


def _check_identities(rows):
    """RRS − URS equals (RRS − ADB) − (URS − ADB) for each shared block, before averaging."""
    for k in (BA, GAP):
        for exp, roster in (("A", SEEDS), ("B", SPLITS)):
            x, y, z = [rows["C3", tag][exp]["endpoints"][k]["block_values"]
                       for tag in ("rrs-urs", "rrs-adb", "urs-adb")]
            if any(abs(x[str(s)] - (y[str(s)]-z[str(s)])) > 1e-15 for s in roster):
                raise ValueError("C3 paired differences do not agree on every block")
        for row in rows.values():
            if row["A"]["endpoints"][k]["block_values"]["1000"] != row["B"]["endpoints"][k]["block_values"]["2000"]:
                raise ValueError("A and B disagree at s0/m0")


def verify(store, folder, ds, prior, reg):
    a, b, ap, bp, sources = prior
    report, src = _linked(folder, ds+"-a-f1")
    _, ledger = verified_ledger(FROZEN, require_frozen=True)
    f1_tables._validate(ds, report, ledger)
    if (any(report[k] != v for k, v in reg.items()) or report["overlap"] != sources
            or b["sampler_seed"] != 5000 or any(b["bootstrap"][k] != reg["bootstrap"][k]
               for k in ("seed", "replicates", "rng", "interval_method", "confidence_level"))):
        raise ValueError("T3 source registration or resampling design changed")
    frows = f1._comparisons(report)
    lineage = t5_lineage.check(ds, a, b)
    links, values, combined = t3_scores.collect(store, ds, a, b)
    if (len(links) != 234 or sum(x["CEO"]["prediction_status"] == "blocked" for x in links)
            != lineage["distinct_failed_fits"]):
        raise ValueError("Missing or duplicate T3 postprocessor evidence")
    pairs = {}
    for key, (left, right) in PAIRS.items():
        pairs[key] = {"contrast": key[0], "tag": key[1], "left": left, "right": right,
                      "A": _training(folder, ds, key, a, values["A"], ap[key], frows[key], bp[key], reg),
                      "B": _splits(key, values["B"], bp[key])}
    _check_identities(pairs)
    combined.check([frows[k] for k in PAIRS])
    d = _representation_draws(store, folder, ds, b, sources["B"])
    return {"sources": {**sources, "F1": src, "D": d.pop("source")}, "comparisons": list(pairs.values()),
            "parent_links": links, "representation_draws": d}
