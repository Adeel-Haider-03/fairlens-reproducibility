"""Rebuild every paper table and figure in a separate folder and compare it with paper/.

This is the release entry point that PLAN.md section 10 calls ``research.reproduce``.
It lives under scripts/ because every .py file under research/ is part of the
training code identity (research/artifacts.py), so adding one there would change the
identity of all saved stages. See docs/phase2/change_control_2026-12-14_reproduce_entry_point.md.

Levels, from the repository root in the reference environment:
  --aggregate   check configurations, public stage metrics and selected calculations,
                verify 219 current JSON reports and five T2 exports, redraw
                238 Markdown pages, 37 TSVs, five supplementary exports and 27 figures without private inputs
  --prepare-t1  reconstruct the signed audit inputs from public data and splits,
                then check all four T1 files without running the other analyses
  --preflight   check the prerequisites for a full raw rebuild without running it
  (default)     every table from the raw campaign results, source data and Track L
                artifacts; a saved bootstrap estimate is reused only after its input
                accounting and code hashes match the raw results again
  --recompute   as the default, but every bootstrap is recomputed (several hours)

Nothing is trained and paper/ is never written. Figures, and the table files at
--aggregate, must match byte for byte. Rebuilt tables must match paper/tables file for file;
a JSON report may differ only in report_code_sha256 (the hash of the scripts that wrote it)
and in the file names and digests that follow from it (see compare_content). A failed step
prints the end of its log, and --keep then holds the partial rebuild.
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger

TABLES, FIGURES = ROOT / "paper/tables", ROOT / "paper/figures"
# Earlier report kept intact for provenance; no current table links to it, so a clean rebuild omits it.
SUPERSEDED = {"german-a-c1-rf-7013b505abb86eaa.json"}
FIGURE_MODULES = ("f1", "b", "c", "f4", "d", "f", "p", "calibration")


def table_steps(results, out, recompute):
    """Module invocations in dependency order. Later steps read earlier outputs from ``out``."""
    raw = ["--from-results", str(results)]
    dest = ["--output-dir", str(out)]
    prior = ["--prior-dir", str(out)]
    again = ["--recompute"] if recompute else []
    steps = [["experiment_t1", *dest], ["experiment_t2", *dest]]
    steps += [["reproduce", *raw, *dest, f"--all-c{n}", *again] for n in range(1, 8)]
    steps += [
        ["reliability_a", *raw, *dest],
        ["sensitivity_a", *raw, *dest, *again],
        ["experiment_b", *raw, *dest, *again],
        ["d21", *raw, *dest],
        ["experiment_a_f1", *raw, *prior, *dest],
        ["experiment_c", *raw, *prior, *dest],
        ["experiment_d", *raw, *prior, *dest, *again],
        ["experiment_f", *raw, *prior, *dest, *again],
        ["experiment_p", *raw, *prior, *dest, *again],
        ["calibration_a", *raw, *prior, *dest],
        ["experiment_t5", *prior, *dest],
        ["experiment_t3", *raw, *prior, *dest],
    ]
    return steps


# Reports each module reads from --prior-dir (A = the per-contrast reproduce reports).
# A module must run after these, or it links to cached evidence that a later step replaces.
DEPENDS = {
    "experiment_a_f1": {"reproduce", "reliability_a", "experiment_b"},
    "experiment_c": {"reliability_a", "experiment_b"},
    "experiment_d": {"experiment_b"},
    "experiment_f": {"reliability_a", "experiment_c"},
    "experiment_p": {"reliability_a", "experiment_b"},
    "calibration_a": {"reproduce", "reliability_a", "experiment_b", "experiment_p"},
    "experiment_t5": {"reproduce", "experiment_a_f1"},
    "experiment_t3": {"reproduce", "reliability_a", "experiment_b", "experiment_a_f1", "experiment_d"},
}


def run(step, log):
    started = time.perf_counter()
    print(f"-> scripts.{step[0]} {' '.join(step[1:])}", flush=True)
    with log.open("a", encoding="utf-8") as stream:
        stream.write(f"\n### scripts.{step[0]} {' '.join(step[1:])}\n")
        stream.flush()
        result = subprocess.run([sys.executable, "-B", "-m", f"scripts.{step[0]}", *step[1:]], cwd=ROOT,
                                stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"scripts.{step[0]} exited with {result.returncode}; see {log}")
    print(f"   done in {time.perf_counter() - started:.0f} s", flush=True)


def render_figures(tables, out):
    from importlib import import_module
    from scripts import figure_a_policies
    for module in FIGURE_MODULES:
        import_module("scripts.figure_" + module).main(["--tables", str(tables), "--output-dir", str(out)])
    (out / "experiment-a-policies.png").write_bytes(figure_a_policies.draw(figure_a_policies.collect(tables)))


def digest(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.is_file()}


def compare(rebuilt, reference, allowed_missing=frozenset()):
    """Return (problems, matched) between two flat folders."""
    new, old = digest(rebuilt), digest(reference)
    problems = [f"missing from rebuild: {n}" for n in sorted(old.keys() - new.keys() - allowed_missing)]
    problems += [f"not in paper/: {n}" for n in sorted(new.keys() - old.keys())]
    problems += [f"differs: {n}" for n in sorted(old.keys() & new.keys()) if old[n] != new[n]]
    return problems, len(old.keys() & new.keys())


EVIDENCE = re.compile(r"^(?P<stem>.+)-[0-9a-f]{16}\.json$")
PROVENANCE = "report_code_sha256"


def _without_provenance(value):
    if isinstance(value, dict):
        return {k: _without_provenance(v) for k, v in value.items() if k != PROVENANCE}
    if isinstance(value, list):
        return [_without_provenance(v) for v in value]
    return value


def _current_reports(folder, names):
    """Map each evidence stem to the report its <stem>.md links to (or its only report)."""
    stems = {}
    for name in names:
        if match := EVIDENCE.match(name):
            stems.setdefault(match["stem"], []).append(name)
    current, problems = {}, []
    for stem, candidates in sorted(stems.items()):
        md = folder / f"{stem}.md"
        if md.exists():
            text = md.read_text("utf-8")
            candidates = [n for n in candidates if f"]({n})" in text]
        if len(candidates) == 1:
            current[stem] = candidates[0]
        else:
            problems.append(f"no single current report for {stem}")
    return current, problems


def compare_content(rebuilt, reference, allowed_missing=frozenset()):
    """Compare results while allowing a changed code fingerprint.

    Each JSON report records the SHA-256 of the scripts that wrote it (``report_code_sha256``), and
    its filename carries the first 16 hex digits of its own digest. When a script changes without
    changing any result, every report gets a new fingerprint, a new digest and a new name, and
    downstream reports cite the new names and digests. This maps every reference report to the
    rebuilt report with the same stem, rewrites the old names and digests in the reference, drops
    ``report_code_sha256`` on both sides and requires everything else to be equal.
    The current report for a stem is the one its ``<stem>.md`` links to. Other reports with that
    stem are superseded: in the rebuild they are seeded cache copies that a step replaced, and in
    the reference they are kept only for provenance (``allowed_missing``).
    Returns (problems, identical, fingerprint_only).
    """
    new, old = digest(rebuilt), digest(reference)
    new_stems, problems = _current_reports(rebuilt, new)
    old_stems, old_problems = _current_reports(reference, old)
    problems += [p + " in paper/" for p in old_problems]
    stale = {n for n in new if EVIDENCE.match(n) and n not in new_stems.values()}
    retired = {o for o in old if EVIDENCE.match(o) and o not in old_stems.values()}
    problems += [f"not current in paper/: {o}" for o in sorted(retired - allowed_missing)]
    renamed = {o: new_stems[s] for s, o in old_stems.items() if s in new_stems and new_stems[s] != o}
    pairs = {o: renamed.get(o, o) for o in old if o not in retired}
    problems += [f"missing from rebuild: {o}" for o, n in sorted(pairs.items()) if n not in new]
    problems += [f"not in paper/: {n}" for n in sorted(set(new) - set(pairs.values()) - stale)]
    swaps = {**renamed, **{old[o]: new[n] for o, n in renamed.items()}}
    pattern = re.compile("|".join(map(re.escape, sorted(swaps, key=len, reverse=True)))) if swaps else None
    identical = fingerprint_only = 0
    for o, n in sorted(pairs.items()):
        if n not in new:
            continue
        text = (reference / o).read_text("utf-8")
        if pattern is not None:
            text, substitutions = pattern.subn(lambda m: swaps[m.group(0)], text)
        else:
            substitutions = 0
        # An unchanged downstream file can still point to a retired report.
        if not substitutions and old[o] == new[n]:
            identical += 1
            continue
        rebuilt_text = (rebuilt / n).read_text("utf-8")
        if o.endswith(".json"):
            # Python dictionary equality conflates booleans and numbers.
            expected_object = _without_provenance(json.loads(text))
            actual_object = _without_provenance(json.loads(rebuilt_text))
            same = (json.dumps(expected_object, sort_keys=True, allow_nan=False)
                    == json.dumps(actual_object, sort_keys=True, allow_nan=False))
        else:
            same = text == rebuilt_text
        if same:
            fingerprint_only += 1
        else:
            problems.append(f"differs: {o}" + (f" (rebuilt as {n})" if n != o else ""))
    return problems, identical, fingerprint_only


def seed_cache(out, recompute):
    """Start the default level from the saved evidence files only; their reuse is re-verified."""
    out.mkdir(parents=True)
    if not recompute:
        for path in TABLES.glob("*.json"):
            shutil.copy2(path, out / path.name)


def check_public_runs():
    """Validate run IDs before comparing independently calculated metrics with reports."""
    for module, options in (("experiment_configs", ["--check"]), ("run_results", []), ("run_checks", [])):
        result = subprocess.run([sys.executable, "-B", "-m", "scripts." + module, *options], cwd=ROOT)
        if result.returncode:
            raise ValueError(f"Public run verification failed in scripts.{module}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    level = parser.add_mutually_exclusive_group()
    level.add_argument("--aggregate", action="store_true", help="Released aggregates only; no private inputs")
    level.add_argument("--prepare-t1", action="store_true",
                       help="Restore missing aggregate audits by signed digest and verify raw T1 from public data and splits")
    level.add_argument("--preflight", action="store_true", help="Check full raw rebuild prerequisites and exit")
    level.add_argument("--recompute", action="store_true", help="Recompute every bootstrap from raw predictions")
    parser.add_argument("--from-results", type=Path, default=ROOT / "artifacts/campaign",
                        help="Controlled campaign store only. Track L and fixture paths come from the study records.")
    parser.add_argument("--keep", type=Path, help="Keep the rebuilt tables and figures in this new folder")
    args = parser.parse_args(argv)
    if args.keep is not None and (args.preflight or args.prepare_t1):
        parser.error("--keep is for aggregate and full rebuilds only")
    if args.keep is not None and (args.keep.exists() or args.keep.resolve().is_relative_to(ROOT / "paper")):
        parser.error("--keep must name a new folder outside paper/")
    from scripts.verify_public_snapshot import ORIGINAL_PATH, public_reporting
    # The public distribution deliberately omits the private plan archive.
    # Never authorize a private analysis with the publication inventory.
    if not (ROOT / ORIGINAL_PATH).exists():
        if not (args.aggregate or args.prepare_t1 or args.preflight):
            print("Full analysis needs the original protocol archive, original PLAN.md and private "
                  "stores. See docs/REPRODUCE.md. Use --aggregate for public replay.", file=sys.stderr)
            return 1
        try:
            with public_reporting():
                print("Public verification: 10 registered files plus the redacted plan.", flush=True)
                return _execute(args, parser)
        except (KeyError, OSError, TypeError, ValueError) as exc:
            parser.exit(1, f"Public protocol verification failed: {exc}\n")
    return _execute(args, parser)


def _execute(args, parser):
    try:
        verified_ledger(FROZEN, require_frozen=True)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"Protocol verification failed: {exc}\n")
    if not args.aggregate:
        try:
            from scripts import rebuild_inputs
            if args.prepare_t1:
                rebuild_inputs.prepare_t1(TABLES)
                return 0
            issues = rebuild_inputs.preflight(args.from_results)
        except (ImportError, KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
            parser.exit(1, f"Rebuild input check failed: {exc}\n")
        if issues:
            for issue in issues:
                print(issue, file=sys.stderr)
            print("Raw rebuild prerequisites failed. Use --aggregate for released evidence only.", file=sys.stderr)
            return 1
        print("Raw rebuild prerequisites passed. Campaign payloads are checked during analysis.", flush=True)
        if args.preflight:
            return 0
    before = {**digest(TABLES), **{"fig/" + k: v for k, v in digest(FIGURES).items()}}
    started = time.perf_counter()
    with TemporaryDirectory() as temp:
        work = Path(temp)
        tables, figures = work / "tables", work / "figures"
        if args.aggregate:
            from scripts.replay_tables import replay
            from scripts.supplement import generate, SUPPLEMENT
            try:
                check_public_runs()
                replay(TABLES, tables)
                supplement = work / "supplement"
                generate(tables, supplement)
                differences, files = compare(supplement, SUPPLEMENT)
                if differences or files != 5:
                    raise ValueError(f"Supplement mismatch: {differences}")
                print("Supplement: five consolidated TSVs match byte for byte.", flush=True)
            except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
                parser.exit(1, f"Aggregate replay failed: {exc}\n")
            problems, matched = compare(tables, TABLES, SUPERSEDED)
        else:
            seed_cache(tables, args.recompute)
            log = work / "reproduce.log"
            mode = ("--recompute: no saved bootstrap estimates loaded" if args.recompute
                    else "default: saved bootstrap estimates may be reused after input verification")
            print(mode, flush=True)
            log.write_text(mode + "\n", encoding="utf-8")
            try:
                for step in table_steps(args.from_results, tables, args.recompute):
                    run(step, log)
            except RuntimeError as failure:
                print("".join(log.read_text("utf-8", errors="replace").splitlines(True)[-25:]), end="")
                if args.keep is not None:
                    shutil.copytree(work, args.keep)
                    print(f"Partial rebuild and log kept in {args.keep}")
                print(f"Rebuild FAILED: {failure} ({(time.perf_counter() - started) / 60:.1f} min).")
                return 1
            problems, identical, fingerprint_only = compare_content(tables, TABLES, SUPERSEDED)
            matched = identical + fingerprint_only
        figures.mkdir()
        render_figures(tables, figures)
        figure_problems, figure_matched = compare(figures, FIGURES)
        if args.keep is not None:
            shutil.copytree(work, args.keep)
    after = {**digest(TABLES), **{"fig/" + k: v for k, v in digest(FIGURES).items()}}
    if after != before:
        problems.append("paper/ changed during the rebuild")
    for problem in problems + figure_problems:
        print(problem)
    minutes = (time.perf_counter() - started) / 60
    if problems or figure_problems:
        print(f"Rebuild FAILED with {len(problems) + len(figure_problems)} problems ({minutes:.1f} min).")
        return 1
    if args.aggregate:
        tables_line = ("Aggregate inputs: 219 current JSON reports and 5 T2 TSVs verified; "
                       f"regenerated 238 Markdown pages and 37 TSVs; {matched} current table files match byte for byte")
    else:
        tables_line = (f"every table: {matched} files match ({identical} byte for byte, {fingerprint_only} "
                       f"identical apart from the recorded code fingerprint and the file names it changes)")
    print(f"{tables_line}; figures: {figure_matched} match byte for byte ({minutes:.1f} min).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
