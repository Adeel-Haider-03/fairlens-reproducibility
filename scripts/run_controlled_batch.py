"""Preview or run a named batch from the frozen FairLens campaign on laptop A."""
import argparse
from collections import Counter
import json
from pathlib import Path

from scripts import controlled_campaign
from research.campaign import dependency_closure, gate_blockers, verify_manifest
from scripts.verify_analysis_snapshot import FROZEN, verified_ledger


DATASETS = {"german": "German Credit", "compas": "COMPAS", "taiwan": "Taiwan credit", "adult": "Adult"}
SPLITS = tuple(f"s{index}" for index in range(10))


def select_batch(manifest, dataset=None, split=None):
    """Use a complete registered cell by default, or select a dataset's controlled work."""
    targets = []
    selected_dataset = dataset or "german"
    selected_split = split if dataset else "s0"
    for node in manifest["nodes"]:
        context = node["context"]
        if context is None or context["dataset"] != selected_dataset:
            continue
        if dataset is None and ("A" not in node["experiments"]
                                or context["training_seed"] != 1003 or context["repeat_id"] != 0):
            continue
        if selected_split and Path(context["split_path"]).stem != selected_split:
            continue
        targets.append(node["node_id"])
    if not targets:
        raise ValueError("This batch has no registered stages")
    ids = dependency_closure(manifest, targets)
    selected = set(ids)
    nodes = [node for node in manifest["nodes"] if node["node_id"] in selected]
    if any(node["blocked_by"] for node in nodes):
        raise ValueError("This batch contains blocked stages")
    if len(ids) != len(targets):
        raise ValueError("This batch has dependencies outside its selection")
    return ids, Counter(node["kind"] for node in nodes)


def preview(manifest):
    """Run the same admission checks as the signed launcher and fail the preview on a blocker."""
    ledger, report = verified_ledger(FROZEN, require_frozen=True)
    if report["manifest_id"] != manifest["manifest_id"]:
        raise ValueError("Analysis registration belongs to a different campaign manifest")
    verify_manifest(manifest)
    with controlled_campaign.engine_ledger(ledger, FROZEN) as staged:
        blockers = gate_blockers(manifest, staged)
    print(json.dumps({"manifest_id": manifest["manifest_id"], "execution_blockers": blockers}, indent=2))
    return int(bool(blockers))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, help="Switch from the first batch to this dataset")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--split", choices=SPLITS, help="Select every controlled stage for this dataset and split")
    scope.add_argument("--all-splits", action="store_true", help="Select every controlled stage for this dataset")
    parser.add_argument("--execute", action="store_true", help="Run the selection through the signed launcher")
    parser.add_argument("--check-outcome", action="store_true",
                        help="After execution, reconcile all saved outcomes including documented numerical failures")
    parser.add_argument("--retries", type=Path, metavar="FILE", help="Forward a reviewed retry directive to the executor")
    args = parser.parse_args(argv)
    if bool(args.dataset) != bool(args.split or args.all_splits):
        parser.error("Select both --dataset and either --split or --all-splits, or omit all three for the first batch")
    if args.retries and not args.execute:
        parser.error("--retries requires --execute")
    if args.check_outcome and not args.execute:
        parser.error("--check-outcome requires --execute")
    try:
        manifest = json.loads(controlled_campaign.MANIFEST.read_bytes())
        ids, counts = select_batch(manifest, args.dataset, args.split)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Batch selection failed: {exc}\n")
    if args.dataset:
        label = f"{DATASETS[args.dataset]}, {args.split or 'all splits'}, all controlled experiments"
    else:
        label = "German Credit, Experiment A, split s0, training seed 1003, repeat 0"
    print(f"Batch: {label}\nStages: {len(ids)} ({', '.join(f'{n} {k}' for k, n in sorted(counts.items()))})",
          flush=True)
    if not args.execute:
        print("Preview only. Checking the frozen campaign and laptop. Add --execute to run this batch.", flush=True)
        try:
            return preview(manifest)
        except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
            parser.exit(1, f"Controlled campaign admission failed: {exc}\n")
    del manifest  # The signed launcher loads the original manifest again before execution.
    launcher_args = ["--gates", str(FROZEN)]
    store = controlled_campaign.ROOT / "artifacts/campaign"
    print(f"Saving stage records and batch summaries in {store}", flush=True)
    if args.retries:
        launcher_args.extend(["--retries", str(args.retries)])
    # In-process dispatch avoids the Windows command-line length limit for thousands of IDs.
    status = controlled_campaign.main([*launcher_args, "--execute", "--nodes", *ids])
    if status == 0:
        print(f"Batch complete: all {len(ids)} requested stages succeeded.")
    else:
        print(f"Batch finished with failed stages. See the summary-*.json and failure.json records in {store}.")
    if args.check_outcome:
        from scripts.check_campaign_progress import main as check_progress
        selection = ["--first"] if args.dataset is None else ["--dataset", args.dataset]
        if args.dataset:
            selection.extend(["--split", args.split] if args.split else ["--all-splits"])
        return check_progress(selection)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
