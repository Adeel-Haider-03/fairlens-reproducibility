"""Render the released tables from aggregate evidence without reading any campaign store."""
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import re

from scripts import c1_overview, experiment_t1, experiment_t2, reliability_tables, reproduce, sensitivity_tables
from scripts.reproduce_paper import SUPERSEDED

DATASETS = tuple(reproduce.DATASET_NAMES)
PUBLISHERS = {
    "b": "b", "a-f1": "f1", "c": "c", "d": "d", "f": "f",
    "p": "p", "a-calibration": "calibration", "t5": "t5", "t3": "t3",
}
EXPERIMENT_A = re.compile(r"(german|compas|taiwan|adult)-a-(c[1-7]|s[12])(?:-.+)?")


def inventory(folder):
    """Pin the version of each input without using any expected Markdown to choose it."""
    paths = {}
    for path in sorted(folder.glob("*.json")):
        if path.name in SUPERSEDED:
            continue
        stem, sep, suffix = path.stem.rpartition("-")
        if not sep or suffix != sha256(path.read_bytes()).hexdigest()[:16]:
            raise ValueError(f"Evidence filename or content changed: {path.name}")
        if stem in paths:
            raise ValueError(f"Ambiguous current evidence for {stem}")
        paths[stem] = path
    return paths


def _experiment_a(paths, output):
    sensitivities = {"S1": [], "S2": []}
    for stem in list(paths):
        match = EXPERIMENT_A.fullmatch(stem)
        if not match:
            continue
        path = paths.pop(stem)
        report = json.loads(path.read_bytes())
        contrast = match[2].upper()
        if report["dataset"] != match[1] or report["contrast"] != contrast:
            raise ValueError(f"Wrong comparison identity: {stem}")
        if contrast in sensitivities:
            text = sensitivity_tables.render_detail(report, path.name)
            sensitivities[contrast].append(report)
        else:
            text = reproduce.render_table(report, path.name)
        (output / (stem + ".md")).write_bytes(text.encode())
    for number in range(1, 8):
        getattr(c1_overview, f"write_c{number}_overview")(output)
    for contrast, reports in sensitivities.items():
        reports.sort(key=lambda r: (DATASETS.index(r["dataset"]), int(r["family"].split("-")[-1])
                                    if contrast == "S1" else 0))
        text = sensitivity_tables.render_overview(contrast, reports)
        (output / f"experiment-a-{contrast.lower()}.md").write_bytes(text.encode())
    reports = {}
    for ds in DATASETS:
        stem = ds + "-a-reliability"
        path = paths.pop(stem)
        report = reports[ds] = json.loads(path.read_bytes())
        # Sorted JSON keys lose the first-use order of reliability_a.collect().
        order = dict.fromkeys(c[arm] for c in report["comparisons"] for arm in ("left", "right"))
        if order.keys() != report["systems"].keys():
            raise ValueError(f"Unexpected reliability arms for {ds}")
        report["systems"] = {name: report["systems"][name] for name in order}
        text = reliability_tables.render_dataset(reports[ds], path.name)
        (output / (stem + ".md")).write_bytes(text.encode())
    page = reliability_tables.render_overview(reports)
    (output / "experiment-a-reliability.md").write_bytes(page.encode())


def replay(source: Path, output: Path):
    """Render 238 pages and 37 TSVs using 219 JSON files and the five T2 TSVs."""
    from scripts import d21_table
    paths = inventory(source)
    if len(paths) != 219:
        raise ValueError(f"Expected 219 current reports, found {len(paths)}")
    output.mkdir(parents=True, exist_ok=False)
    experiment_t1.generate(output, from_report=paths.pop("experiment-t1"))
    # T2 stores its numeric results in five checksummed exports instead of JSON.
    ref = json.loads(paths.pop("t2-evidence").read_bytes())
    files = {key: (source / name).read_bytes() for key, name in experiment_t2.FILES.items()}
    experiment_t2.publish(ref, files, output)
    experiment_t2.verify(output)
    del files
    for path in paths.values():
        (output / path.name).write_bytes(path.read_bytes())
    _experiment_a(paths, output)
    path = paths.pop("compas-d21")
    text = d21_table.render(json.loads(path.read_bytes()), path.name)
    (output / "compas-d21.md").write_bytes(text.encode())
    for suffix, module in PUBLISHERS.items():
        reports = {}
        for ds in DATASETS:
            path = paths.pop(f"{ds}-{suffix}")
            reports[ds] = json.loads(path.read_bytes()), path.name
        import_module(f"scripts.{module}_tables").publish(reports, output)
        del reports
    if paths:
        raise ValueError(f"Unused evidence: {sorted(paths)}")
    for suffix, count in (("md", 238), ("tsv", 42), ("json", 219)):
        if len(list(output.glob("*." + suffix))) != count:
            raise ValueError(f"Unexpected {suffix} output count")
