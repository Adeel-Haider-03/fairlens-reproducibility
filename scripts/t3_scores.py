"""T3 verifies actual parent scores on both partitions and reads the C1–C3 outputs once per run."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import re

import numpy as np

from research.data import load_dataset
from research.registry import CORE, PARENTS
from research.splits import split_indices
from scripts import c5_predictions as c5, experiment_a_f1 as f1
from scripts import reliability_events as events
from scripts.b_statistics import SPLITS
from scripts.verify_analysis_snapshot import ROOT


DIRECT = tuple(n for n in PARENTS if not n.startswith("EG-"))
PARTS = ("validation", "test")


def _population(data, s, binding):
    raw = (ROOT / f"data/prepared/foundation-smoke/splits/{data.dataset_id}/s{s-2000}.json").read_bytes()
    split = json.loads(raw)
    if (sha256(raw).hexdigest() != binding["split_sha256"] or split["manifest_id"] != binding["split_manifest_id"]
            or split["split_seed"] != s):
        raise ValueError("T3 split binding changed")
    indices = split_indices(split, data)
    vectors = (data.sample_ids, data.labels, data.groups, data.entity_ids)
    out = {p: tuple(np.asarray(v)[indices[p]] for v in vectors) for p in PARTS}
    if len(out["test"][0]) != binding["test_rows"] or len(set(out["test"][3])) != binding["test_entities"]:
        raise ValueError("Incorrect T3 test population")
    return out


def _run_id(value):
    if not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("Malformed attempt ID")
    return value


def _post_rows(store, item):
    """Check linked SHA-256s as well as status receipts for the p0 replay."""
    rows = []
    for stage in ("fit", "prediction"):
        run = _run_id(item[stage+"_run_id"])
        path = store / run
        payload = (path / "status.json").read_bytes()
        status = json.loads(payload)
        if ((path / "status.sha256").read_text("ascii").strip() != sha256(payload).hexdigest()
                or status["run_id"] != run or status["status"] != item["fit_status"]):
            raise ValueError(f"{run}: inconsistent postprocessor status")
        rows.append(status)
    fit, prediction = rows
    if fit["status"] == "success":
        if item["prediction_status"] != "completed" or any(
                fit["checksums"][path] != item[f"fit_{key}_sha256"] for path, key in
                (("training.npz", "training"), ("diagnostics.json", "diagnostics"), ("resolved_params.json", "resolved_params"))):
            raise ValueError("Postprocessor inputs differ from linked evidence")
        if prediction["checksums"]["predictions.npz"] != item["predictions_sha256"]:
            raise ValueError("Postprocessor output digest differs")
    else:
        if (fit["checksums"]["failure.json"] != item["fit_failure_sha256"]
                or prediction["checksums"]["failure.json"] != item["failure_sha256"]):
            raise ValueError("Unexpected postprocessor failure digest")
    return fit, prediction


def _child(store, method, source, parent, population, item):
    if item["system"] != f"{method}({source['system']})" or any(
            item["parent_"+k] != source[k] for k in ("fit_node_id", "fit_run_id", "prediction_node_id", "prediction_run_id")):
        raise ValueError("T3 child uses a different fitted parent")
    fit, pred = _post_rows(store, item)
    info = {k: item[k] for k in ("fit_run_id", "prediction_run_id", "prediction_status")}
    if fit["status"] == "failed":
        bad, blocked = (c5._checked_json(store, row, "failure.json")["diagnostics"] for row in (fit, pred))
        if (method != "CEO" or bad["failure_class"] != "numerical" or max(bad["mix_rates"].values()) <= 1
                or blocked["failure_class"] != "dependency" or item["prediction_status"] != "blocked"
                or item["root_failure"]["run_id"] != fit["run_id"]):
            raise ValueError("Unexplained failed postprocessor or blocked request")
        return {**info, "mix_rates": bad["mix_rates"], "failure_sha256": item["fit_failure_sha256"]}
    # Recompute the fitted validation input hash, check validation IDs and no refit,
    # then replay each fitted rule using only the scores supplied by this parent.
    receipt = {}
    out = c5._child_output(store, method, fit, pred, source, parent, population, receipt)
    if any(item[k] != value for k, value in receipt.items()):
        raise ValueError("Postprocessor validation input or fitted rule differs")
    return {**info, **receipt, "predictions_sha256": item["predictions_sha256"],
            "changed_test_labels": int(np.count_nonzero(out["test"]["labels"] != parent["test"]["labels"]))}


def _direct(store, records, population, seed, name):
    item = records[name]
    if (item["training_seed"] != seed or item["system"] != name or item["fit_status"] != "success"
            or item["prediction_status"] != "completed"):
        raise ValueError(f"{name}: missing or misaligned T3 prediction")
    row = {"run_id": _run_id(item["prediction_run_id"]), "checksums": {"predictions.npz": item["predictions_sha256"]}}
    out = c5._part_arrays(store, row, population)
    if any(not np.array_equal(v["labels"], v["scores"] >= .5) for v in out.values()):
        raise ValueError("Unexpected outcome-probability decision threshold")
    run = c5._run(item, out["test"], population["test"], None)
    lineage = None
    if name in CORE:
        lineage = {k: item[k] for k in ("fit_run_id", "prediction_run_id", "predictions_sha256")}
        for method in ("CEO", "TO"):
            lineage[method] = _child(store, method, item, out, population, records[f"{method}({name})"])
    return run, f1._metrics(run), events.evaluate_run(run), lineage


def collect(store, ds, a, b):
    """Shared s0/m0 contributes once to the distinct inventory and once to each design."""
    data = load_dataset(ds, root=ROOT)
    values = {exp: {n: {} for n in DIRECT} for exp in ("A", "B")}
    links = []
    combined = f1.CombinedCheck()
    cells = [(2000, m, a, str(m)) for m in f1.SEEDS] + [(s, 1000, b, str(s)) for s in SPLITS[1:]]
    with ThreadPoolExecutor(max_workers=4) as pool:
        previous = None
        for split, seed, report, key in cells:
            if split != previous:
                population = _population(data, split, b["splits"][str(split)])
                previous = split
            records = {n: rows[key] for n, rows in report["inputs"].items()}
            jobs = {n: pool.submit(_direct, store, records, population, seed, n) for n in DIRECT}
            for name, job in jobs.items():
                run, metrics, exact, lineage = job.result()
                if split == 2000:
                    combined.add(name, [run])
                    values["A"][name][seed] = metrics, exact
                if seed == 1000:
                    if any(b["systems"][name]["endpoints"][k]["block_values"][str(split)] != v for k, v in metrics.items()):
                        raise ValueError(f"{ds} {name}: B endpoint differs from campaign output")
                    values["B"][name][split] = metrics, exact
                if lineage is not None:
                    links.append({"split_seed": split, "training_seed": seed, "parent": name, **lineage})
    if len(links) != len(CORE)*len(cells):
        raise ValueError("Missing T3 parent")
    return links, values, combined
