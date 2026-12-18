"""Check or launch explicit controlled nodes against the registered FairLens protocol."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import tempfile

from research.campaign import dependency_closure, execute, gate_blockers, verify_manifest
from scripts.verify_analysis_snapshot import CANDIDATE, FROZEN, ROOT, stage_evidence, verified_ledger

MANIFEST = ROOT / "data/prepared/campaign/manifest-0b2a403dd197c243.json"


@contextmanager
def engine_ledger(ledger, path, root=ROOT):
    """Give the original executor the exact embedded ledger and checked evidence in isolation."""
    path = Path(path).resolve()
    with tempfile.TemporaryDirectory(prefix="fairlens-admission-") as temporary:
        staged = Path(temporary) / path.relative_to(Path(root).resolve())
        staged.parent.mkdir(parents=True, exist_ok=True)
        stage_evidence(ledger["evidence"], path.parent, staged.parent, root)
        staged.write_text(json.dumps(ledger, sort_keys=True, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8", newline="\n")
        yield staged


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--gates", type=Path, help="Registered pre-freeze ledger or signed controlled freeze")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--nodes", nargs="+", default=[])
    parser.add_argument("--with-dependencies", action="store_true")
    parser.add_argument("--store", type=Path, default=ROOT / "artifacts/campaign")
    parser.add_argument("--retries", type=Path)
    args = parser.parse_args(argv)
    if args.execute and not args.nodes:
        parser.error("Execution requires explicit --nodes")
    path = args.gates or (FROZEN if FROZEN.exists() or args.execute else CANDIDATE)
    try:
        ledger, report = verified_ledger(path, require_frozen=args.execute)
        manifest = json.loads(args.manifest.read_bytes())
        if report["manifest_id"] != manifest["manifest_id"]:
            raise ValueError("Analysis registration belongs to a different campaign manifest")
        blocked = sum(bool(node["blocked_by"]) for node in manifest["nodes"])
        with engine_ledger(ledger, path) as staged:
            if args.execute:
                targets = dependency_closure(manifest, args.nodes) if args.with_dependencies else args.nodes
                retries = json.loads(args.retries.read_bytes()) if args.retries else None
                result = execute(manifest, targets, store_root=args.store, gate_path=staged, retries=retries)
                return int(any(run["status"] != "success" for run in result["runs"]))
            verify_manifest(manifest)
            blockers = gate_blockers(manifest, staged)
            print(json.dumps({"manifest_id": manifest["manifest_id"], "analysis_version": report["plan"]["version"],
                              "controlled_nodes": len(manifest["nodes"]) - blocked, "blocked_historical_nodes": blocked,
                              "execution_blockers": blockers}, indent=2))
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Controlled campaign admission failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
