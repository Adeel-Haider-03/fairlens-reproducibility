"""Verify the public, privacy-screened stage results against the registered design."""
from __future__ import annotations

import collections
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "paper/runs"
PHASE = ROOT / "docs/phase2"
MANIFEST = ROOT / "data/prepared/campaign/manifest-0b2a403dd197c243.json"
LEGACY = PHASE / "legacy_completion_2026-12-14.json"
FIXTURE = ROOT / "docs/phase1/full-recipes-61453c34ec464939.json"
METRICS = ("accuracy", "balanced_accuracy", "auroc", "average_precision", "f1")
SCORES = tuple(f"{part}_{metric}" for part in ("validation", "test") for metric in METRICS)
STAGES = ("baseline", "reweighing", "adb", "ceo_fnr", "ceo_fpr", "ceo_weighted", "historical_guard")
D18 = ("d18_baseline",)
FIELDS = {
    "controlled": ("node_id", "run_id", "dataset", "experiments", "stage", "system",
                   "split_seed", "training_seed", "prediction_seed", "repeat_id",
                   "status", "failed_parent_id", "evidence_sha256"),
    "historical": ("node_id", "attempt_id", "stage_run_id", "dataset", "family",
                   "rung", "legacy_seed", "split_seed", "training_seed", "prediction_seed",
                   "adb_training_seed", "sampler_seed", "stage", "origin", "status",
                   "selected_stage", "status_sha256", "metrics_sha256"),
    "fixture": ("run_id", "system", "epochs", "weight", "nonunit_audit", "status", "metrics_sha256"),
}

FIELDS["repeatability"] = FIELDS["controlled"]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                          allow_nan=False).encode("utf-8"))


def read(path, expected=None):
    data = path.read_bytes()
    if expected is not None:
        require(sha(data) == expected, f"Checksum mismatch in {path.name}")
    return json.loads(data)


def digest(value):
    require(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value), "Invalid digest")
    return value


def text(value):
    return "" if value is None else str(value)


def labels(node, nodes):
    spec, context = node["spec"], node["context"]
    stage = node["kind"]
    model = nodes[spec["fitted_id"]] if stage == "prediction" else node
    recipe = model["spec"]
    system = recipe.get("system") or recipe.get("policy") or recipe["method"]
    if "parent_fit_id" in recipe:
        system += "(" + nodes[recipe["parent_fit_id"]]["spec"]["system"] + ")"
    split = int(Path(context["split_path"]).stem[1:])
    return (context["dataset"], ",".join(node["experiments"]), stage, system, 2000 + split,
            context["training_seed"], spec.get("prediction_seed", spec.get("fit_prediction_seed")),
            context["repeat_id"])


def controlled_id(node, manifest, runs):
    """Reconstruct the saved identity using only public inputs and dependency IDs."""
    return canonical({
        "schema_version": 1, "purpose": "campaign_stage",
        "scientific_id": node["scientific_id"], "node_id": node["node_id"],
        "kind": node["kind"], "spec": node["spec"], "context": node["context"],
        "provenance_id": manifest["provenance_id"], "environment_id": manifest["environment_id"],
        "parent_ids": [runs[p] for p in node["dependencies"]], "retry": None,
    })


def historical_labels(task):
    seeds = task["seed_roles"]
    return (task["dataset"], task["family"], task["rung"], task["legacy_seed"],
            seeds["split_seed"], seeds["training_seed"], seeds.get("prediction_seed"),
            seeds.get("adb_training_seed"), seeds.get("sampler_seed"))


def registered():
    """Use the same public records for extraction and independent structural checks."""
    manifest = read(MANIFEST, "c26db2024a4925ed2780a890931f6f5b1c61987a094d00657744d8ad956be293")
    completion = read(LEGACY, "e13ee1f3f204c4e5a1042b760ef2fa5d7961b3edbc4221cff9626c5a04e79c90")
    bindings = read(PHASE / "legacy_bindings_2026-12-13.json", completion["bindings"]["sha256"])
    fixture = read(FIXTURE, "040aab58f313a4b64838a193af1a531470ebfd170a833d7d064c3ccec06bd397")
    nodes = {n["node_id"]: n for n in manifest["nodes"] if not n["blocked_by"]}
    tasks = {t["node_id"]: t for t in bindings["tasks"]}
    require(len(nodes) == 32468 and len(tasks) == 600 and len(fixture["runs"]) == 37,
            "Unexpected registered inventory")
    require(set(nodes).isdisjoint(tasks) and set(nodes) | set(tasks) ==
            {n["node_id"] for n in manifest["nodes"]}, "Incomplete design")
    return manifest, nodes, tasks, completion, fixture["runs"]


def check_score(number):
    require(type(number) in (int, float) and math.isfinite(number) and 0 <= number <= 1,
            "Expected a finite whole-partition score in [0, 1]")


def encode(name, rows):
    output = io.StringIO(newline="")
    writer = csv.writer(output, delimiter="\t", lineterminator="\n")
    writer.writerow(FIELDS[name] + SCORES)
    for row in sorted(rows):
        require(len(row) == len(FIELDS[name]) + len(SCORES), "Unexpected record width")
        writer.writerow(row)
    raw = output.getvalue().encode("ascii")
    # A blank filename and a zero timestamp make output independent of checkout and time.
    package = io.BytesIO()
    with gzip.GzipFile(fileobj=package, mode="wb", mtime=0, filename="", compresslevel=6) as f:
        f.write(raw)
    return package.getvalue()


# Each hash pins the compressed file including the header, column order and record order.
CHECKSUMS = {
    "repeatability": "2900f7e14dab2b908b50c7be77dabf175599053727df652a7f4eba2b4f655c9c",
    "controlled": "27f0edf0ddee9ff3cc68e6d48a5701642da8b34d0ee80662385435ea73a663c0",
    "historical": "54b2d8b099dda2fc0c0586802ef9583879c092d5f7dbea11858eec659484290e",
    "fixture": "ddf171399f32b46c887e1dfd2e2a1c0a4403429e0d10b8f968212f1f9a76f34c",
}


def verified_rows(name, directory=OUTPUT):
    """Return the checksummed stage table as a list of string dictionaries."""
    package = (directory / f"{name}.tsv.gz").read_bytes()
    require(sha(package) == CHECKSUMS[name], f"{name} package checksum mismatch")
    data = gzip.decompress(package).decode("ascii")
    reader = csv.DictReader(io.StringIO(data), delimiter="\t")
    require(tuple(reader.fieldnames) == FIELDS[name] + SCORES, "Unexpected stage columns")
    result = list(reader)
    for row in result:
        require(None not in row and None not in row.values(), "Unexpected stage width")
        for key in FIELDS[name]:
            if key.endswith(("_id", "_sha256")) and key not in ("repeat_id", "failed_parent_id"):
                digest(row[key])
        expected = row["status"] == "success" and not (name == "fixture" and row["epochs"])
        for key in SCORES:
            value = row[key]
            if expected:
                check_score(float(value))
                require(value == str(float(value)), "Unexpected score format")
            else:
                require(not value, "Unexpected score for failed or unscored stage")
    return result


def _same(row, keys, expected):
    require(tuple(row[k] for k in keys) == tuple(map(text, expected)), "Configuration mismatch")


def _controlled(rows, manifest, nodes):
    table = {r["node_id"]: r for r in rows}
    runs = {k: row["run_id"] for k, row in table.items()}
    require(table.keys() == nodes.keys() and len(set(runs.values())) == len(rows) == len(nodes),
            "Duplicate or missing controlled stage")
    counts = collections.defaultdict(collections.Counter)
    for key, row in table.items():
        node = nodes[key]
        require(row["run_id"] == controlled_id(node, manifest, runs), "Controlled attempt mismatch")
        _same(row, FIELDS["controlled"][2:10], labels(node, nodes))
        counts[row["dataset"]][row["status"]] += 1
        if row["status"] == "blocked":
            failed = [runs[p] for p in node["dependencies"] if table[p]["status"] != "success"]
            require(row["failed_parent_id"] in failed, "Missing failed dependency")
        else:
            require(not row["failed_parent_id"], "Unexpected failed dependency")
    record = read(PHASE / "campaign_completion_2026-12-06.json",
                  "4e5aaafbba3e190d61e02f87501c8b3a973b323d4b547ff46043ecc45d25e3df")
    for dataset, expected in record["datasets"].items():
        require(counts[dataset] == collections.Counter(
            success=expected["success"], numerical=expected["numerical_failures"],
            blocked=expected["blocked_by_numerical_failures"]), "Dataset outcome counts changed")
    return table


def repeatability_report():
    return read(PHASE / "four_dataset_repeatability_eg_contract_2026-11-20.json",
                "942e7720a1d846a9368aab6baf02c145a1038a201906e82a2a0fd6e0705e4acf")


def _repeatability(rows, table, nodes):
    audited = repeatability_report()["verified_runs"]
    by_id = {r["node_id"]: r for r in rows}
    require(len(by_id) == len(rows) == len(audited) == 732, "Unexpected repeatability size")
    require({r["node_id"] for r in audited} == {k for k, n in nodes.items() if "G" in n["experiments"]},
            "Repeatability coverage mismatch")
    for audit in audited:
        row = by_id[audit["node_id"]]
        campaign = table[audit["node_id"]]
        require(all(row[k] == campaign[k] for k in FIELDS["controlled"][:-1]),
                "Repeatability and campaign configuration or status differs")
        success = row["status"] == "success"
        name = "metrics.json" if success else "failure.json"
        require(row["run_id"] == audit["run_id"] and success == (audit["status"] == "success")
                and row["evidence_sha256"] == audit["checksums"][name], "Repeatability evidence changed")

    return compare_scores(rows, table)


def compare_scores(rows, table):
    """Report G versus campaign differences. A shared configuration is not an execution ID."""
    pairs = [(a, table[a["node_id"]]) for a in rows]
    different = [(a, b) for a, b in pairs if any(a[k] != b[k] for k in SCORES)]
    require(all(a["evidence_sha256"] != b["evidence_sha256"] for a, b in different),
            "Same source digest produced different metrics")
    return {
        "different_source_files": sum(a["evidence_sha256"] != b["evidence_sha256"] for a, b in pairs),
        "different_projected_rows": len(different),
        "largest_absolute_changes": {
            k: max((abs(float(a[k]) - float(b[k])) for a, b in different), default=0)
            for k in SCORES if any(a[k] != b[k] for a, b in different)
        },
    }


def _historical(rows, tasks, completion):
    retry = completion["recovery"]
    initial, restored, hashes = {}, {}, {}
    for row in rows:
        key, stage = row["node_id"], row["stage"]
        task = tasks[key]
        _same(row, FIELDS["historical"][3:12], historical_labels(task))
        attempt = row["attempt_id"]
        if row["origin"] == "initial":
            require(hashes.setdefault(attempt, row["status_sha256"]) == row["status_sha256"],
                    "Conflicting historical status digests")
            target = initial
        else:
            require(row["origin"] == "recovery" and attempt == retry["recovery_attempt_id"]
                    and row["status_sha256"] == retry["status_sha256"]
                    and task["binding_id"] == retry["binding_id"], "Unexpected recovery")
            target = restored
        require((key, stage) not in target, "Duplicate historical stage")
        target[key, stage] = row
    require(canonical(hashes) == completion["initial_execution"]["status_inventory_sha256"],
            "Historical status inventory mismatch")
    require(collections.Counter(r["status"] for r in initial.values()) ==
            completion["attempt_history"]["initial_stage_statuses"], "Historical attempt counts changed")
    expected = {(k, stage) for k, t in tasks.items() for stage in (D18 if t["rung"] == "d18" else STAGES)}
    require(initial.keys() == expected and restored.keys() ==
            {k for k in initial if initial[k]["status"] != "success"}, "Incomplete historical coverage")
    final = initial | restored
    for key, task in tasks.items():
        stages = D18 if task["rung"] == "d18" else STAGES
        first = initial[key, stages[0]]
        for stage in stages:
            row, saved = final[key, stage], initial[key, stage]
            require(row["status"] == "success" and saved["attempt_id"] == first["attempt_id"]
                    and saved["metrics_sha256"] == first["metrics_sha256"],
                    "Inconsistent historical task")
            if task["binding_id"] == retry["binding_id"]:
                require(row["attempt_id"] == retry["stage_attempt_ids"][stage], "Wrong stage source")
            for item in (row, saved):
                if stage == "historical_guard" and item["status"] == "success":
                    require(item["selected_stage"] in STAGES[:-1], "Unknown guard selection")
                    selected = final[key, item["selected_stage"]]
                    require(all(item[k] == selected[k] for k in SCORES), "Guard scores differ")
                else:
                    require(not item["selected_stage"], "Unexpected guard selection")


def _fixture(rows, fixture):
    expected = {r["run_id"]: r for r in fixture}
    require(len(rows) == len(expected) and {r["run_id"] for r in rows} == expected.keys(),
            "Incomplete fixture coverage")
    for row in rows:
        stage = expected[row["run_id"]]
        _same(row, FIELDS["fixture"], (stage["run_id"], stage["system"], stage.get("epochs"),
                                      stage.get("weight"), stage.get("nonunit_audit"), stage["status"],
                                      stage["checksums"]["metrics.json"]))


def verify(directory=OUTPUT):
    manifest, nodes, tasks, completion, fixture = registered()
    table = _controlled(verified_rows("controlled", directory), manifest, nodes)
    changes = _repeatability(verified_rows("repeatability", directory), table, nodes)
    _historical(verified_rows("historical", directory), tasks, completion)
    _fixture(verified_rows("fixture", directory), fixture)
    return changes


if __name__ == "__main__":
    summary = verify()
    print("Verified 32,468 controlled stages, 732 separate G audit records, "
          "4,080 historical stages and five recovery records, and 37 synthetic checks.")
    print("G audit compared with the later campaign")
    print(json.dumps(summary, indent=2))
