"""Internal export from saved, checksummed metrics. This never opens prediction arrays."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.run_results import (
    CHECKSUMS, METRICS, SCORES, STAGES, D18, canonical, check_score, controlled_id,
    digest, encode, historical_labels, labels, read, registered, repeatability_report, require, sha,
)


def scores(report):
    """Explicit allowlist. Ignore every diagnostic, group, count and per-person field."""
    result = []
    for part in ("validation", "test"):
        overall = report[part]["overall"]
        n = overall["counts"]["n"]
        require(type(n) is int and n >= 100, "Partition too small")
        for key in METRICS:
            value = overall["metrics"][key]["value"]
            check_score(value)
            result.append(value)
    return tuple(result)


def _failure(record, kind):
    """Classify from fixed codes only. Never copy text, traces or arbitrary diagnostics."""
    details = record["diagnostics"]
    category = details["failure_class"]
    if category == "numerical":
        return "numerical", None
    if category == "dependency":
        return "blocked", digest(details["parent_id"])
    if (category == "implementation_or_input" and kind == "policy"
            and record["exception_type"] == "research.apply_policies.PolicySelectionError"
            and details["selected_status"] == "failed"):
        return "blocked", digest(details["selected_run_id"])
    raise ValueError("Unknown failure category")


def controlled(root, manifest, nodes):
    receipts = {}
    files = sorted(root.glob("summary-*.json"))
    require(len(files) == 41, "Expected 41 campaign receipts")
    for file in files:
        batch = read(file)
        require(batch["manifest_id"] == manifest["manifest_id"] and batch["purpose"] == "campaign"
                and file.name == "summary-" + canonical(batch)[:16] + ".json", "Receipt mismatch")
        for row in batch["runs"]:
            require(receipts.setdefault(row["node_id"], row) == row, "Conflicting receipts")
    require(receipts.keys() == nodes.keys(), "Incomplete controlled coverage")
    runs = {k: digest(r["run_id"]) for k, r in receipts.items()}

    for key, node in nodes.items():
        require(runs[key] == controlled_id(node, manifest, runs), "Attempt identity changed")
    return _project(root, nodes, receipts)


def repeatability(root, nodes):
    audited = repeatability_report()["verified_runs"]
    return _project(root, nodes, {v["node_id"]: v for v in audited})


def _project(root, nodes, receipts):
    def collect(key):
        node, brief = nodes[key], receipts[key]
        run_id = digest(brief["run_id"])
        success = brief["status"] == "success"
        require(success or brief["status"] == "failed", "Unfinished attempt")
        name = "metrics.json" if success else "failure.json"
        checksum = digest(brief["checksums"][name])
        record = read(root / run_id / name, checksum)
        if success:
            status, parent, values = "success", None, scores(record)
        else:
            status, parent = _failure(record, node["kind"])
            values = (None,) * len(SCORES)
        return (key, run_id, *labels(node, nodes), status, parent, checksum, *values)

    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(collect, sorted(receipts)))


def historical(root, tasks, completion):
    result, originals = [], {}
    recovery = completion["recovery"]
    for origin, store in (("initial", "track-l-v1"), ("recovery", "track-l-recovery-v1")):
        inventory = {}
        for folder in sorted((root / store).iterdir()):
            attempt = digest(folder.name)
            status = folder / "status.json"
            inventory[attempt] = sha(status.read_bytes())
            info = read(status, inventory[attempt])
            require(info["status"] == "success" and info["run_id"] == attempt, "Attempt mismatch")
            checksums = info["checksums"]
            config = read(folder / "config.json", checksums["config.json"])
            key = config["task"]["node_id"]
            task = tasks[key]
            require(canonical(config) == attempt and config["task"] == task, "Task binding mismatch")
            stages = read(folder / "stages.json", checksums["stages.json"])["stages"]
            metric_hash = digest(checksums["metrics.json"])
            metrics = read(folder / "metrics.json", metric_hash)
            names = D18 if task["rung"] == "d18" else STAGES
            require(set(stages) == set(names), "Unexpected historical stage set")
            for name in names:
                stage = stages[name]
                status = stage["status"]
                require(status in ("success", "failed", "blocked"), "Unknown historical outcome")
                selection = None
                values = (None,) * len(SCORES)
                if status == "success":
                    target = name
                    if name == "historical_guard":
                        target = selection = stage["selected_stage"]
                        require(target in STAGES[:-1] and
                                stage["selected_run_id"] == stages[target]["run_id"],
                                "Unbound guard selection")
                    values = scores(metrics[target])
                row = (key, attempt, digest(stage["run_id"]), *historical_labels(task),
                       name, origin, status, selection, inventory[attempt], metric_hash, *values)
                if origin == "initial":
                    originals[key, name] = row
                elif recovery["stage_attempt_ids"][name] != attempt:
                    # The resumed job copied two successful stages from its interrupted parent.
                    old = originals[key, name]
                    require(old[2] == row[2] and old[-len(SCORES):] == values,
                            "Reused result differs from original")
                    continue
                result.append(row)
        if origin == "initial":
            require(canonical(inventory) == completion["initial_execution"]["status_inventory_sha256"],
                    "Historical attempt inventory changed")
        else:
            require(inventory == {recovery["recovery_attempt_id"]: recovery["status_sha256"]},
                    "Recovery inventory changed")
    return result


def synthetic(root, fixture):
    for stage in fixture:
        attempt = digest(stage["run_id"])
        checksum = digest(stage["checksums"]["metrics.json"])
        metric = read(root / attempt / "metrics.json", checksum)
        if "epochs" in stage:
            require(metric == {}, "Synthetic base fixture should have no recorded scalar metrics")
            values = (None,) * len(SCORES)
        else:
            values = scores(metric)
        yield (attempt, stage["system"], stage.get("epochs"), stage.get("weight"),
               stage.get("nonunit_audit"), "success", checksum, *values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path, help="Private artifact root, read only")
    parser.add_argument("--output", type=Path, help="Optionally write verified files to a new directory")
    args = parser.parse_args()
    manifest, nodes, tasks, completion, fixture = registered()
    root = args.artifacts.resolve(strict=True)
    out = args.output.resolve() if args.output else None
    if out is not None:
        require(not out.is_relative_to(root) and not out.exists(), "Choose an unused, separate output path")
    package = {
        "controlled": controlled(root / "campaign", manifest, nodes),
        "repeatability": repeatability(root / "phase2-eg-contract", nodes),
        "historical": historical(root, tasks, completion),
        "fixture": list(synthetic(root / "full-recipes-eg-contract", fixture)),
    }
    write_package(out, package)


def write_package(out, package):
    """Refuse to save a changed or incomplete projection, even in a private directory."""
    require(package.keys() == CHECKSUMS.keys(), "Incomplete export")
    encoded = {name: encode(name, rows) for name, rows in package.items()}
    require(all(sha(data) == CHECKSUMS[name] for name, data in encoded.items()),
            "Export differs from the reviewed stage summaries")
    if out is not None:
        out.mkdir(parents=True)
    for name, data in encoded.items():
        if out is not None:
            (out / f"{name}.tsv.gz").write_bytes(data)
        print(f"{name} {len(package[name])} rows  SHA-256 {sha(data)}")


if __name__ == "__main__":
    main()
