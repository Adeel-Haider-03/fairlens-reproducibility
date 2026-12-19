"""Read-only worker for a single saved-result analysis. No training entry points."""
import argparse
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
import sys

from scripts.reproduce_paper import table_steps
from scripts.verify_public_snapshot import public_reporting


def artifact_directory(path):
    supplied = path.absolute()
    if supplied != supplied.resolve(strict=True) or not supplied.is_dir() or supplied.name != "artifacts":
        raise ValueError("Use a direct path to the original artifacts directory without redirects")
    return supplied


def steps(artifacts, tables):
    schedule = {}
    for command in table_steps(artifacts / "campaign", tables, True):
        module = command[0]
        key = command[-2][6:] if module == "reproduce" else module
        if key in schedule:
            raise ValueError(f"Duplicate calculation {key}")
        schedule[key] = command
    return schedule


def calculate(key, artifacts, archive, tables):
    from research.run import configure_cpu
    configure_cpu(1)
    with public_reporting():
        module, *argv = steps(artifacts, tables)[key]
        if module == "experiment_t2":
            from scripts.historical_replay import replay_t2
            replay_t2(tables, artifacts, archive)
            return
        context = nullcontext()
        if module == "experiment_t3":
            from scripts.historical_replay import fixture_store
            context = fixture_store(artifacts)
        if module in {"sensitivity_a", "experiment_b", "experiment_d", "experiment_f", "experiment_p"}:
            argv.extend(["--workers", "2"])
        with context:
            return import_module("scripts." + module).main(argv)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=steps(Path(), Path()))
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("tables", type=Path)
    args = parser.parse_args(argv)
    from scripts.verify_analysis_snapshot import ROOT
    tables = args.tables.resolve()
    if tables.is_relative_to(ROOT / "paper") or tables.is_relative_to(args.artifacts.resolve()):
        parser.error("Use a separate output directory outside paper and the saved inputs")
    return calculate(args.key, artifact_directory(args.artifacts), args.archive.resolve(), tables)


if __name__ == "__mp_main__":
    # On Windows, a spawned statistics worker re-imports this entry point.
    # Give the child its own public inventory scope for verify_if_frozen().
    import atexit
    from contextlib import ExitStack
    _child = ExitStack()
    _child.enter_context(public_reporting())
    atexit.register(_child.close)


if __name__ == "__main__":
    sys.exit(main())
