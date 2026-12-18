"""Rebuild Table T1 from the reviewed sources and saved splits, without fitting models."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from scripts import t1_inputs, t1_tables
from scripts.reproduce import atomic_write
from scripts.verify_analysis_snapshot import ROOT


def _filename(content):
    return f"experiment-t1-{sha256(content).hexdigest()[:16]}.json"


def generate(output_dir, from_report=None):
    if from_report is None:
        content = (json.dumps(t1_inputs.build(), ensure_ascii=False, sort_keys=True,
                              indent=2, allow_nan=False) + "\n").encode()
    else:
        content = from_report.read_bytes()
        if from_report.name != _filename(content):
            raise ValueError("T1 aggregate report checksum differs from its filename")
        report = json.loads(content)
        binding, _ = t1_inputs.registration()
        if any(report[key] != value for key, value in binding.items()):
            raise ValueError("T1 aggregate report differs from this registration or analysis code")
    name = _filename(content)
    tables = t1_tables.render(json.loads(content), name)
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write(output_dir / name, content)
    for path, text in tables.items():
        atomic_write(output_dir / path, text.encode())
    return output_dir / "experiment-t1.md"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/tables")
    parser.add_argument("--from-report", type=Path, help="Render an existing aggregate JSON without re-auditing inputs")
    args = parser.parse_args(argv)
    try:
        print(generate(args.output_dir, args.from_report).resolve())
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"T1 analysis failed: {exc}\n")


if __name__ == "__main__":
    main()
