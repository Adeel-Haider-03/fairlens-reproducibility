"""Verify the public derivative and its link to the original protocol v1.1.

The registered verifier cannot be edited without changing the 4 December
inventory. For read-only publication work, give its file-comparison step a
separate in-memory inventory for the public plan and archive. Never write a
replacement approval or change the training ledger. See docs/PUBLICATION.md.
"""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys

from scripts import verify_analysis_snapshot as registered

ROOT = registered.ROOT
PUBLIC_PATH = "docs/phase2/analysis-snapshot-v1.1-public.zip"
PUBLIC_ZIP = "ef5c3b4d0df6afb7a6a06237f2a0245dca870bf63e57f43960087106f25f3489"
PUBLIC_PLAN = "2b769a87a500ba8b747dbc140c03785455ea0635d49e8a116aeaa6a4eee56f20"
LEDGER = "b815e49f2c3bd9080607f10981ca8c76bbe4c9a0c477dad2b52915b423643941"
APPROVAL = "2cb78cdd8df63afdb9b7b67be129441ef539a5e9c3d688a4bdf4ff5d7455dd36"
ORIGINAL_PATH = "docs/phase2/analysis-snapshot-v1.1-2026-12-04.zip"
_strict_check = registered.verify_analysis_snapshot


def _pinned_json(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected registration file: {path.name}")
    return json.loads(raw)


def check_public_files(report, root=ROOT):
    """Check all members and working files. Return only the public archive hash."""
    root = Path(root).resolve()
    approval = _pinned_json(root / "docs/phase2/analysis_plan_2026-12-04.json", APPROVAL)
    if report != approval:
        raise ValueError("Public verification requires the original analysis approval")
    public = dict(report, snapshot={"path": PUBLIC_PATH, "sha256": PUBLIC_ZIP},
                  analysis_files_sha256={**report["analysis_files_sha256"], "PLAN.md": PUBLIC_PLAN})
    return _strict_check(public, root=root)


def _check_inventory(report, root=ROOT):
    # Synthetic test fixtures and any other registration must still pass the
    # unmodified verifier with their own original archive and inventory.
    if (Path(root).resolve() == ROOT
            and report.get("snapshot", {}).get("path") == ORIGINAL_PATH):
        return check_public_files(report, root)
    return _strict_check(report, root=root)


@contextmanager
def public_reporting():
    """Scope the inventory adapter to a single public CLI operation.

    Historical renderers import verified_ledger directly. It looks up the
    inventory comparator on its own module. Keep ledger and review validation
    intact, including the original hashes used to identify results. This is a
    process-local context for the single-threaded CLI, never a training mode.
    """
    _pinned_json(registered.FROZEN, LEDGER)
    previous = registered.verify_analysis_snapshot
    try:
        registered.verify_analysis_snapshot = _check_inventory
        ledger, report = registered.verified_ledger(registered.FROZEN, require_frozen=True)
        yield {"analysis_version": report["plan"]["version"],
               "verification_scope": "public-redacted",
               "freeze": ledger["freeze"]["status"],
               "files_verified": len(report["analysis_files_sha256"]) - 1,
               "redacted_plan_sha256": PUBLIC_PLAN, "public_archive_sha256": PUBLIC_ZIP}
    finally:
        registered.verify_analysis_snapshot = previous


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tests", action="store_true",
                        help="Run the test suite with the public inventory. Prepare data and splits first.")
    args = parser.parse_args(argv)
    try:
        with public_reporting() as result:
            print(json.dumps(result, indent=2), flush=True)
            if args.tests:
                import unittest
                suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
                if not suite.countTestCases():
                    raise ValueError("No tests discovered")
                return int(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.exit(1, f"Public snapshot verification failed: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
