"""Check recorded FairLens campaign coverage and failure evidence without running stages."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sys

from scripts import controlled_campaign
from scripts.run_controlled_batch import DATASETS, SPLITS, select_batch
from research.artifacts import canonical_hash
from research.campaign import _attempt_identity
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


STORE = ROOT / "artifacts/campaign"
DIGEST = re.compile(r"[0-9a-f]{64}")


def require(condition, path, message):
    if not condition:
        raise ValueError(f"{path}: {message}")


def read_json(path):
    try:
        return json.loads(path.read_bytes())
    except (ValueError, UnicodeError) as exc:
        raise ValueError(f"{path}: invalid JSON ({exc})") from exc


def summary_rows(store, manifest_id, gates_sha, controlled, wanted, exact):
    """Validate receipts before combining them. An identical shared attempt counts once."""
    rows = {}
    recorded = set()
    matches = []
    for path in sorted(store.glob("summary-*.json")):
        summary = read_json(path)
        require(path.name == f"summary-{canonical_hash(summary)[:16]}.json", path, "summary checksum mismatch")
        require(isinstance(summary, dict) and summary.get("schema_version") == 1 and summary.get("purpose") == "campaign"
                and summary.get("manifest_id") == manifest_id and summary.get("gates_sha256") == gates_sha,
                path, "summary belongs to a different manifest, ledger or execution mode")
        requested = summary.get("requested")
        runs = summary.get("runs")
        require(isinstance(requested, list) and requested and all(isinstance(k, str) for k in requested)
                and isinstance(runs, list) and all(isinstance(r, dict) and isinstance(r.get("node_id"), str)
                and isinstance(r.get("run_id"), str) and isinstance(r.get("status"), str) for r in runs),
                path, "invalid stage list or run records")
        stage_ids = set(requested)
        require(len(runs) == len(requested) == len(stage_ids) and stage_ids <= controlled.keys()
                and {r["node_id"] for r in runs} == stage_ids, path, "requested stages and run records disagree")
        if exact and stage_ids == wanted:
            matches.append(path)
        for row in runs:
            key, run_id = row["node_id"], row["run_id"]
            require(isinstance(run_id, str) and DIGEST.fullmatch(run_id)
                    and row["status"] in {"success", "failed"}, path, f"invalid attempt or unfinished stage {key}")
            recorded.add(run_id)
            if key in wanted:
                if key in rows:
                    old = rows[key]
                    require(old == row, path, f"conflicting attempts or records for {key}: "
                            f"{store / old['run_id']} and {store / run_id}")
                rows[key] = row
    return rows, recorded, matches


def read_attempt(store, row, node, manifest, rows):
    """Verify small identity, status and failure files. Only inventory large output files."""
    run_id = row["run_id"]
    folder = store / run_id
    require(Path(row["path"]).name == run_id, folder, "summary attempt path differs")
    status_path = folder / "status.json"
    status_bytes = status_path.read_bytes()
    require(hashlib.sha256(status_bytes).hexdigest() == (folder / "status.sha256").read_text("ascii").strip(),
            status_path, "status checksum mismatch")
    status = json.loads(status_bytes)
    require(status == {k: v for k, v in row.items() if k not in {"path", "node_id"}},
            status_path, "summary differs from saved status")
    sums = status["checksums"]
    files = set()
    with os.scandir(folder) as entries:
        for entry in entries:
            require(entry.is_file(follow_symlinks=False), entry.path, "unexpected non-file in attempt")
            files.add(entry.name)
    require(files == set(sums) | {"status.json", "status.sha256"}, folder, "attempt file inventory differs")
    config_path = folder / "config.json"
    config_bytes = config_path.read_bytes()
    require(hashlib.sha256(config_bytes).hexdigest() == sums["config.json"], config_path, "config checksum mismatch")
    config = json.loads(config_bytes)
    require(canonical_hash(config) == run_id, config_path, "attempt identity checksum mismatch")
    parents = config["parent_ids"]
    require(isinstance(parents, list) and len(parents) == len(node["dependencies"])
            and all(isinstance(p, str) and DIGEST.fullmatch(p) for p in parents), config_path, "invalid parents")
    dependencies = dict(zip(node["dependencies"], ({"run_id": p} for p in parents)))
    require(config == _attempt_identity(node, manifest, dependencies, retry=config["retry"]),
            config_path, "attempt differs from the frozen stage")
    for key, parent in dependencies.items():
        require(key not in rows or parent["run_id"] == rows[key]["run_id"], config_path,
                f"dependency attempt conflicts with recorded stage {key}")
    if status["status"] == "success":
        expected = {"resolved_params.json", "diagnostics.json", "predictions.npz", "metrics.json", "logs.txt"}
        require("failure.json" not in sums and expected <= sums.keys(), folder,
                "successful attempt has an incomplete or conflicting file inventory")
        return None
    failure_path = folder / "failure.json"
    content = failure_path.read_bytes()
    require(hashlib.sha256(content).hexdigest() == sums.get("failure.json"), failure_path, "failure checksum mismatch")
    return json.loads(content)


def failure_types(failures, rows, controlled, store):
    """Only allow numerical roots and children with matching saved parent failures."""
    failed_nodes = {r["run_id"]: key for key, r in rows.items() if r["status"] == "failed"}
    resolved = {}
    def resolve(run_id, visiting):
        if run_id in resolved:
            return
        path = store / run_id / "failure.json"
        require(run_id not in visiting, path, "cycle in failure dependency chain")
        failure = failures[run_id]
        require(isinstance(failure, dict) and isinstance(failure.get("diagnostics"), dict), path,
                "failure diagnostics missing")
        diagnostics = failure["diagnostics"]
        kind = diagnostics.get("failure_class")
        node = controlled[failed_nodes[run_id]]
        if (kind == "implementation_or_input" and node["kind"] == "policy"
                and failure.get("exception_type") == "research.apply_policies.PolicySelectionError"
                and diagnostics.get("selected_status") == "failed"):
            kind, parent, saved = "dependency", diagnostics.get("selected_run_id"), diagnostics.get("selected_failure")
        else:
            parent, saved = diagnostics.get("parent_id"), diagnostics.get("parent_failure")
        require(kind in {"numerical", "dependency"}, path,
                f"{kind or 'unclassified'} failure: {failure.get('message', '')}")
        if kind == "dependency":
            allowed = {rows[p]["run_id"] for p in node["dependencies"] if p in rows}
            require(isinstance(parent, str) and parent in allowed and parent in failures and saved == failures[parent],
                    path, f"dependency has no matching recorded failed parent {parent}")
            resolve(parent, visiting | {run_id})
        resolved[run_id] = kind
    for run_id in failures:
        resolve(run_id, set())
    return resolved


def reconcile(manifest, store, gates_sha, targets=None):
    """Return 0 for complete, 2 for incomplete, and raise on conflicting or unsafe evidence."""
    controlled = {n["node_id"]: n for n in manifest["nodes"] if not n["blocked_by"]}
    wanted = set(controlled if targets is None else targets)
    rows, recorded, matches = summary_rows(store, manifest["manifest_id"], gates_sha,
                                          controlled, wanted, targets is not None)
    print(f"Coverage: {len(rows)} of {len(wanted)} unique controlled stages have terminal summary records.")
    require(not (store / ".executor-lease").exists(), store / ".executor-lease",
            "executor lease present; wait for the active runner or investigate an interruption")
    unreported = []
    for folder in store.iterdir() if store.exists() else ():
        if DIGEST.fullmatch(folder.name) and folder.name not in recorded:
            config_path = folder / "config.json"
            config = read_json(config_path)
            require(isinstance(config, dict) and canonical_hash(config) == folder.name
                    and config.get("node_id") in controlled, config_path, "unreported attempt has an invalid identity")
            if config["node_id"] in wanted:
                require(config["node_id"] not in rows, folder,
                        f"unreported attempt conflicts with terminal stage {config['node_id']}")
                unreported.append(folder)
    failures = {}
    for key, row in rows.items():
        try:
            failure = read_attempt(store, row, controlled[key], manifest, rows)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{store / row['run_id']}: {exc}") from exc
        if failure is not None:
            failures[row["run_id"]] = failure

    counts = Counter()
    for run_id, kind in failure_types(failures, rows, controlled, store).items():
        counts[kind] += 1
        if targets is not None and counts[kind] <= 3:
            print(f"Recorded {kind} failure: {store / run_id / 'failure.json'}")
    print(f"Success: {len(rows) - len(failures)}. Numerical failures: {counts['numerical']}. "
          f"Blocked by numerical failures: {counts['dependency']}.")
    if unreported:
        print(f"INCOMPLETE. Found {len(unreported)} attempt(s) with no completed batch summary. First: {unreported[0]}")
        return 2
    if targets is not None and not matches:
        print(f"INCOMPLETE. No summary records this exact batch in {store}.")
        return 2
    if len(rows) != len(wanted):
        print(f"INCOMPLETE. {len(wanted) - len(rows)} stages still need recorded batch outcomes in {store}.")
        return 2
    for path in matches:
        print(f"Batch summary: {path}")
    print("CONTINUE. Every requested stage is accounted for.")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--first", action="store_true", help="Check the first German Credit batch")
    group.add_argument("--dataset", choices=DATASETS)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--split", choices=SPLITS)
    scope.add_argument("--all-splits", action="store_true")
    args = parser.parse_args(argv)
    if bool(args.dataset) != bool(args.split or args.all_splits):
        parser.error("--dataset requires either --split or --all-splits")
    print("Checking batch summaries, stage metadata, file inventories and failure evidence. "
          "Prediction and training payload contents are outside this check.")
    try:
        ledger, report = verified_ledger(FROZEN, require_frozen=True)
        manifest = read_json(controlled_campaign.MANIFEST)
        require(manifest["manifest_id"] == report["manifest_id"] ==
                canonical_hash({k: v for k, v in manifest.items() if k != "manifest_id"}),
                controlled_campaign.MANIFEST, "manifest differs from the frozen registration")
        # The signed launcher gives the executor these exact ledger bytes.
        gates_sha = hashlib.sha256((json.dumps(ledger, sort_keys=True, indent=2, allow_nan=False)
                                    + "\n").encode("utf-8")).hexdigest()
        targets = select_batch(manifest, args.dataset, args.split)[0] if args.first or args.dataset else None
        return reconcile(manifest, STORE, gates_sha, targets)
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        print(f"STOP. {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
