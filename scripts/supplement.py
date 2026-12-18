"""Consolidate the released A/B endpoints, validity, seed checks and D21 sensitivity."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.replay_tables import DATASETS, EXPERIMENT_A, inventory
from scripts.reproduce_paper import ROOT, TABLES, compare

SUPPLEMENT = ROOT / "paper/supplement"


def _intervals(views, endpoint, fixed):
    for view, label in (("fixed_test", "fixed"), ("combined", "combined")):
        result = views[view]["endpoints"].get(endpoint)
        bounds = None
        if result is None:
            scope = "outside_view"
        elif fixed and label == "fixed" and result["valid_replicates"] > 0:
            scope = "single_value"
        else:
            bounds = result["interval"] or result["valid_only_interval"]
            scope = "full" if result["interval"] else "valid_draws" if bounds else "unavailable"
        yield label + "_scope", scope
        yield label + "_low", bounds[0] if bounds else None
        yield label + "_high", bounds[1] if bounds else None
        for field in ("valid_replicates", "undefined_replicates"):
            yield label + "_" + field, result[field] if result and scope != "single_value" else None


def _write(folder, name, rows, expected):
    first = None
    count = 0
    with (folder / name).open("x", encoding="utf-8", newline="") as stream:
        for row in rows:
            if first is None:
                first = tuple(row)
                writer = csv.DictWriter(stream, fieldnames=first, delimiter="\t", lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            count += 1
    if count != expected:
        raise ValueError(f"{name}: got {count} rows, expected {expected}")


def _label(system):
    return system.replace("Guard-RF[", "Guard[")


def _a(paths, systems):
    for stem, path in paths.items():
        if not EXPERIMENT_A.fullmatch(stem):
            continue
        r = json.loads(path.read_bytes())
        ds = r["dataset"]
        account = r["accounting"]
        for name, data in r["systems"].items():
            key = ds, _label(name)
            prior = systems.setdefault(key, (data, account["arms"][name], path.name))[0]
            if (prior["descriptives"] != data["descriptives"] or prior["views"] != data["views"]
                    or prior["seed_stability"]["training_seed_insensitivity_verified"]
                    != data["seed_stability"]["training_seed_insensitivity_verified"]):
                raise ValueError(f"Inconsistent summaries for {key}")
        fixed = all(s["seed_stability"]["training_seed_insensitivity_verified"] for s in r["systems"].values())
        forced = (ds == "german" and r["left"] in {"Guard[50]", "Guard[100]"} and r["right"] == "RW-RF")
        for endpoint, item in r["matched_endpoints"].items():
            yield dict(dataset=ds, contrast=r["contrast"], tag=r["family"], left=_label(r["left"]),
                       right=_label(r["right"]), endpoint=endpoint, planned=30, matched=item["matched_pairs"],
                       metric_valid=item["metric_valid_pairs"], estimate=item["estimate"],
                       valid_only=item["metric_valid_pairs"] < 30,
                       excluded_seeds=json.dumps(account["excluded_seeds"]),
                       undefined_reasons=json.dumps(item["undefined_pair_reasons"], sort_keys=True),
                       source=path.name, **dict(_intervals(r["views"], endpoint, fixed or forced)))


def _system_rows(systems):
    for (ds, name), (data, _, source) in sorted(systems.items()):
        fixed = data["seed_stability"]["training_seed_insensitivity_verified"]
        for endpoint, desc in data["descriptives"].items():
            low, high = desc["range"] or (None, None)
            yield dict(dataset=ds, system=name, endpoint=endpoint, planned=30, completed=desc["completed"],
                       metric_valid=desc["metric_valid"], valid_only=desc["metric_valid"] < 30,
                       mean_on_valid=desc["mean_on_valid_runs"], sample_sd=desc["sample_sd"],
                       median=desc["median"], q025=desc["quantile_0.025"], q975=desc["quantile_0.975"],
                       minimum=low, maximum=high, undefined_reasons=json.dumps(desc["undefined_reasons"], sort_keys=True),
                       source=source, **dict(_intervals(data["views"], endpoint, fixed)))


def _b(tables):
    for ds in DATASETS:
        path = tables / f"{ds}-b-endpoints.tsv"
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                if row["dataset"] != ds:
                    raise ValueError(f"Dataset mismatch in {path}")
                yield dict(row, source=path.name)


def _coverage(systems, paths):
    for ds in DATASETS:
        b = paths[ds + "-b"]
        by_system = json.loads(b.read_bytes())["systems"]
        if set(by_system) != {s for d, s in systems if d == ds} or len(by_system) != 37:
            raise ValueError(f"Expected the same 37 system names in both designs for {ds}")
        for name, spec in by_system.items():
            data, account, source = systems[ds, name]
            for design, counts, flags, filename in (("A", account, data["seed_stability"], source),
                                                     ("B", spec["accounting"], {}, b.name)):
                yield dict(dataset=ds, design=design, system=name,
                           **{k: counts.get(k, 0) for k in ("planned", "completed", "failed_fits", "blocked_fits",
                                                            "failed", "blocked")},
                           **{k: flags.get(k) for k in ("distinct_score_vectors", "distinct_decision_vectors",
                                                        "training_seed_insensitivity_verified")}, source=filename)


def _d21(path):
    report = json.loads(path.read_bytes())
    for design, experiment in report["experiments"].items():
        for row in experiment["comparisons"]:
            for endpoint, raw in row["full"].items():
                other = row["retained"][endpoint]
                yield dict(design=design, contrast=row["contrast"], left=row["left"], right=row["right"],
                           endpoint=endpoint, full_mean=raw["descriptives"]["mean"],
                           retained_mean=other["descriptives"]["mean"], full_valid=raw["descriptives"]["metric_valid"],
                           retained_valid=other["descriptives"]["metric_valid"],
                           reversed_sign=endpoint in row["reversals"], source=path.name)


def generate(tables, out):
    paths, systems = inventory(tables), {}
    out.mkdir(parents=True, exist_ok=False)
    _write(out, "a-comparisons.tsv", _a(paths, systems), 4 * 44 * 80)
    _write(out, "a-systems.tsv", _system_rows(systems), 4 * 37 * 80)
    _write(out, "b-endpoints.tsv", _b(tables), 4 * (37 + 44) * 80)
    _write(out, "coverage.tsv", _coverage(systems, paths), 4 * 37 * 2)
    _write(out, "compas-d21.tsv", _d21(paths["compas-d21"]), 2 * 39 * 2)


def verify(tables=TABLES):
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / "supplement"
        generate(tables, out)
        problems, matched = compare(out, SUPPLEMENT)
        if problems or matched != 5:
            raise ValueError(f"Supplement mismatch: {problems}")
        print("Supplement: five consolidated TSVs match byte for byte.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Write to a new folder. Default verifies the released files.")
    args = parser.parse_args()
    if args.output_dir is None:
        verify()
    else:
        generate(TABLES, args.output_dir)
