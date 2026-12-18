"""Check that every row of paper/claim_evidence.csv still matches its cited source.

Each row names its evidence and a check:
  text  every `` && ``-separated snippet occurs in the source (bold markers and runs of
        whitespace are ignored)
  json  every ``;``-separated ``path=value`` holds, where path uses dots and [index]
  glob  one or more ``pattern=count`` checks separated by ``;``
  aggregate  a named calculation on a table directory and all its expected
             values, e.g. ``boosting arms=16;observed_constant=16;verified_invariant=0``
  none  nothing to check yet; allowed only for open items

The checker reads files only. It cannot judge whether the claim's wording follows
from the evidence; that review is recorded in the status and note columns.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

from scripts.claim_aggregates import CHECKS

ROOT = Path(__file__).resolve().parents[1]
REGISTER = ROOT / "paper/claim_evidence.csv"
COLUMNS = ["claim_id", "rq", "output", "claim", "status", "source", "check", "evidence", "note"]
STATUSES = {"supported", "derived", "limitation", "open"}


def normalize(text):
    return re.sub(r"\s+", " ", text.replace("**", "")).strip()


def resolve(document, path):
    value = document
    for name, index in re.findall(r"([^.\[\]]+)|\[(\d+)\]", path):
        value = value[int(index)] if index else value[name]
    return value


def matches(value, expected):
    if isinstance(value, bool):
        return str(value).lower() == expected.lower()
    if isinstance(value, (int, float)):
        try:
            return value == float(expected)
        except ValueError:
            return False
    return str(value) == expected


def check_row(row, root=ROOT):
    """Return a list of problems for one register row (empty when it passes)."""
    problems = []
    if row["status"] not in STATUSES:
        problems.append(f"unknown status {row['status']!r}")
    kind, evidence = row["check"], row["evidence"]
    if kind == "none":
        if row["status"] != "open":
            problems.append("only open items may skip the evidence check")
        return problems
    if kind == "glob":
        for item in evidence.split(";"):
            pattern, _, expected = item.strip().rpartition("=")
            found = sum(1 for path in root.glob(pattern) if path.is_file())
            if str(found) != expected:
                problems.append(f"{pattern} matched {found} files, expected {expected}")
        return problems
    source = root / row["source"]
    if kind == "aggregate":
        name, _, items = evidence.partition(" ")
        if name not in CHECKS or not source.is_dir():
            return problems + [f"unknown calculation or missing aggregate directory: {name}, {source}"]
        try:
            expected = dict(item.strip().split("=") for item in items.split(";"))
            actual = CHECKS[name](source)
            if len(expected) != len(items.split(";")) or expected.keys() != actual.keys():
                return problems + [f"{name}: expected each field once: {', '.join(sorted(actual))}"]
            for key, value in actual.items():
                if not matches(value, expected[key]):
                    problems.append(f"{name}.{key} is {value}, expected {expected[key]}")
        except (KeyError, OSError, TypeError, ValueError) as exc:
            problems.append(f"{name}: {exc}")
        return problems
    if not source.is_file():
        return problems + [f"missing source {row['source']}"]
    if kind == "text":
        body = normalize(source.read_text(encoding="utf-8"))
        for snippet in evidence.split(" && "):
            if not normalize(snippet) or normalize(snippet) not in body:
                problems.append(f"text not found: {normalize(snippet)[:80]}")
    elif kind == "json":
        document = json.loads(source.read_text(encoding="utf-8"))
        for item in evidence.split(";"):
            path, _, expected = item.strip().rpartition("=")
            try:
                value = resolve(document, path)
            except (KeyError, IndexError, TypeError):
                problems.append(f"missing JSON path {path}")
                continue
            if not matches(value, expected):
                problems.append(f"{path} is {value!r}, expected {expected}")
    else:
        problems.append(f"unknown check {kind!r}")
    return problems


def load(register=REGISTER):
    with register.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"Expected columns {COLUMNS}, found {reader.fieldnames}")
        rows = list(reader)
    ids = [row["claim_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate claim_id in register")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--register", type=Path, default=REGISTER)
    args = parser.parse_args(argv)
    rows = load(args.register)
    failures = checked = 0
    for row in rows:
        if row["check"] == "none" and row["status"] == "open":
            continue
        checked += 1
        problems = check_row(row)
        failures += bool(problems)
        for problem in problems:
            print(f"{row['claim_id']}: {problem}")
    counts = {status: sum(row["status"] == status for row in rows) for status in sorted(STATUSES)}
    summary = ", ".join(f"{n} {status}{'s' if status == 'limitation' and n != 1 else ''}"
                        for status, n in counts.items())
    skipped = len(rows) - checked
    print(f"{checked - failures}/{checked} evidence checks passed. "
          f"{skipped} open item{'s' if skipped != 1 else ''} skipped. {len(rows)} register rows ({summary}).")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
