"""Build T2 from authenticated Track L predictions, or verify its aggregate-only release."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import re

from research.run import configure_cpu

if __name__ == "__main__":
    configure_cpu(6)
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"

from scripts import run_legacy, t2_inputs, t2_sources, t2_statistics
from scripts.reproduce import atomic_write
from scripts.run_measured_pilot import sha
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


PAGE = "experiment-t2.md"
FILES = {"systems": "experiment-t2.tsv", "changes": "experiment-t2-changes.tsv",
         "d18": "experiment-t2-d18.tsv", "sources": "experiment-t2-sources.tsv",
         "assignments": "experiment-t2-assignments.tsv"}
SIZES = dict(systems=900*80, changes=784*7, d18=4*80, sources=384+120, assignments=4500)
CODE = ("experiment_t2", "t2_inputs", "t2_statistics", "t2_sources", "seed_statistics", "reproduce",
        "verify_analysis_snapshot", "run_measured_pilot", "legacy_pilot_audit", "legacy_attempts",
        "legacy_partition_accounting", "legacy_accounting", "legacy_balancing", "run_legacy")


def registration():
    _, frozen = verified_ledger(FROZEN, require_frozen=True)
    return {"table": "T2", "report_version": 1, "analysis_version": frozen["plan"]["version"],
            "analysis_snapshot": frozen["snapshot"], "manifest_id": frozen["manifest_id"],
            "environment_id": frozen["environment_id"], "gates_sha256": sha(FROZEN),
            "report_code_sha256": {f"scripts/{m}.py": sha(ROOT / "scripts" / (m+".py")) for m in CODE},
            "reason": "First implementation of the registered Track L and D18 analyses for all datasets and families.",
            "bootstrap": {"replicates": 10000, "seed": 4000, "rng": "NumPy PCG64", "level": 0.95,
                          "interval": "exploratory pointwise percentile", "resampling_unit": "legacy index",
                          "conditioning": "finite datasets, specified partitions and training randomness",
                          "systems": "single", "changes": "matched", "d18": "matched",
                          "direction": "later minus earlier, D18 balanced minus unbalanced"}}


def _assignments(records):
    fields = ("dataset", "family", "rung", "stage", "legacy_seed", "positive_outcome", "alias",
              "status", "realized_method", "source_stage", "recovered", "out_of_range", "below_support",
              "binding_id", "comparator_binding_id", "partition_id", "test_ids_sha256", "attempt_id",
              "run_id", "source_run_id", "source_artifact_id", "test_scores_sha256", "test_labels_sha256")
    roles = ("split_seed", "training_seed", "adb_training_seed", "prediction_seed", "sampler_seed")
    rows = []
    for group in t2_statistics.index_records(records).values():
        for s in t2_statistics.SEEDS:
            r = group[s]
            rows.append({**{k: r[k] for k in fields}, "index": s-42,
                         **{k: r["seed_roles"].get(k) for k in roles}, "adb_parent_id": r.get("adb_parent_id")})
    return rows


def _tsv(rows):
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def build():
    reg = registration()
    print("Verifying laptop A, the archive, the 600 tasks and the recovery", flush=True)
    session, tasks = run_legacy.admit()
    records, inputs = t2_inputs.load_inputs()
    if session["binding_report_id"] != inputs["binding_report_id"] or len(tasks) != inputs["overall"]["tasks"]:
        raise ValueError("Live task bindings differ from saved evidence")
    print("Recomputed", inputs["test_metrics_recomputed"], "test outputs. Comparing sources.", flush=True)
    sources, comparison = t2_sources.compare_sources(records)
    systems, changes, d18 = t2_statistics.analyze(records)
    rows = dict(systems=systems, changes=changes, d18=d18, sources=sources, assignments=_assignments(records))
    if {k: len(v) for k, v in rows.items()} != SIZES:
        raise ValueError("T2 output coverage differs")
    files = {k: _tsv(v) for k, v in rows.items()}
    if registration() != reg:
        raise ValueError("T2 analysis sources changed during the build")
    return {**reg, "inputs": inputs, "comparison": comparison,
            "files": {k: {"path": FILES[k], "rows": SIZES[k], "sha256": sha256(v).hexdigest()}
                      for k, v in files.items()}}, files


def publish(report, files, folder):
    from scripts.t2_tables import render
    report = {**report, "renderer_sha256": sha(ROOT / "scripts/t2_tables.py")}
    data = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n").encode("utf-8")
    name = f"t2-evidence-{sha256(data).hexdigest()[:16]}.json"
    page = render(report, files, name)
    folder.mkdir(parents=True, exist_ok=True)
    for key, content in files.items():
        atomic_write(folder / FILES[key], content)
    atomic_write(folder / name, data)
    atomic_write(folder / PAGE, page)
    return folder / PAGE


def verify(folder):
    """Check the frozen snapshot and reproduce the page from the five row-free exports."""
    from scripts.t2_tables import render
    page = (folder / PAGE).read_bytes()
    name, = re.findall(r"\((t2-evidence-[0-9a-f]{16}\.json)\)", page.decode("utf-8"))
    data = (folder / name).read_bytes()
    ref = json.loads(data)
    if (name != f"t2-evidence-{sha256(data).hexdigest()[:16]}.json"
            or any(ref[k] != v for k, v in registration().items())
            or ref["renderer_sha256"] != sha(ROOT / "scripts/t2_tables.py")
            or ref["inputs"]["completion"]["sha256"] != sha(t2_inputs.DOCS / t2_inputs.COMPLETION)
            or ref["comparison"]["paper"]["sha256"] != sha(t2_sources.TABLE)):
        raise ValueError("T2 report, registration or implementation differs")
    files = {k: (folder / file).read_bytes() for k, file in FILES.items()}
    for k, content in files.items():
        if (ref["files"][k] != {"path": FILES[k], "rows": SIZES[k], "sha256": sha256(content).hexdigest()}
                or content.count(b"\n") != SIZES[k]+1):
            raise ValueError(f"Unexpected T2 export or coverage: {k}")
    if render(ref, files, name) != page:
        raise ValueError("T2 Markdown differs from its evidence")
    return ref


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/tables")
    parser.add_argument("--verify", action="store_true", help="Check the aggregate release without private inputs")
    args = parser.parse_args(argv)
    try:
        if not args.verify:
            print(publish(*build(), args.output_dir))
        report = verify(args.output_dir)
        print("T2 verified", SIZES, report["comparison"]["counts"])
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"T2 analysis failed: {exc}\n")


if __name__ == "__main__":
    main()
