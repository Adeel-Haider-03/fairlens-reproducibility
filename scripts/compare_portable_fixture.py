"""Compare two saved runs of the 37-stage synthetic fixture, without training."""
import argparse
from pathlib import Path, PureWindowsPath
import re
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.verify_repeatability import SCORE_ATOL, _arrays, _compare_arrays
import numpy as np
from research.apply_policies import SavedRun, read_json
from research.artifacts import ArtifactIntegrityError, _file_hash, canonical_hash
from research.campaign import _write_immutable
from research.frozen import replay
from research.registry import recipe

REFERENCE_REPORT = ROOT / "docs/phase1/full-recipes-61453c34ec464939.json"
REFERENCE_STORE = ROOT / "artifacts/full-recipes-eg-contract"
REFERENCE_ENV = ROOT / "docs/phase1/environment-e73d630ffcd54022.json"
REPORT_SHA = "040aab58f313a4b64838a193af1a531470ebfd170a833d7d064c3ccec06bd397"
ENV_SHA = "8aeeef8bf610fc48ef70c2288278f4e474537c961b7dfb14cbcfeb6932c653f6"
HOST_FIELDS = {"machine_id", "processor", "cpu_count", "release", "package_record_sha256"}
ROW_FIELDS = {"system", "epochs", "weight", "nonunit_audit"}
FAILURE_TYPE = "research.methods.postprocessing.PostprocessingFitError"
SEEDS = tuple(range(3000, 3030))
PARTS = ("validation", "test")


def require(condition, message):
    if not condition:
        raise ArtifactIntegrityError(message)


def digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def native_report(path, prefix, pinned_sha=None):
    path = Path(path)
    data = read_json(path)
    require(path.name == f"{prefix}-{canonical_hash(data)[:16]}.json", f"{prefix} filename differs from content")
    if pinned_sha:
        require(_file_hash(path) == pinned_sha, f"Original {prefix} report bytes differ")
    return data


def verified_environment(path, original):
    report = native_report(path, "environment")
    env = report["environment"]
    for key in ("schema_version", "kind", "status", "isolated", "pip_check_returncode",
                "audited_sources", "validator_sha256", "environment", "environment_id"):
        require(report[key] == original[key], f"Reference environment {key} differs")
    require(report["environment_id"] == canonical_hash(env), "Reference environment identity differs")
    integrity = report["installed_file_integrity"]
    records = integrity["installed_record_sha256"]
    require(type(integrity["hashed_files_verified"]) is int and integrity["hashed_files_verified"] > 0
            and set(records) == set(env["packages"]) and all(map(digest, records.values())),
            "Reference installed-file verification incomplete")
    exe = PureWindowsPath(report["executable"])
    prefix = exe.parent.parent
    require(exe.is_absolute() and exe.parent.name.lower() == "scripts"
            and set(report["imports"]) == set(original["imports"])
            and all(PureWindowsPath(p).is_relative_to(prefix / "Lib/site-packages")
                    and ".." not in PureWindowsPath(p).parts for p in report["imports"].values()),
            "Scientific imports or executable outside the reported isolated environment")
    return report


def stage_key(row):
    name = row["system"]
    child = re.fullmatch(r"(CEO|TO)\(([^()]+)\)", name)
    if child:
        require(ROW_FIELDS.intersection(row) == {"system"}, "Unexpected child stage descriptors")
        return (name,)
    require(type(row["epochs"]) is int and type(row["nonunit_audit"]) is bool
            and type(row["weight"]) in (float, int), "Invalid parent stage descriptors")
    return (name, row["epochs"], row["weight"], row["nonunit_audit"])


def read_fixture(path, store, reference, env_report):
    report = native_report(path, "full-recipes")
    require(set(report) == set(reference), "Full-recipe report schema differs")
    vary = {"status", "runs", "retained_numerical_failures", "unexpected_failures"}
    require(all(report[k] == reference[k] for k in report.keys() - vary)
            and report["environment_id"] == env_report["environment_id"], "Fixture source, settings or environment differ")
    rows = report["runs"]
    ids = {stage_key(row): row["run_id"] for row in rows}
    require(len(ids) == len(rows) == len(set(ids.values())) == 37
            and set(ids) == {stage_key(row) for row in reference["runs"]}
            and all(map(digest, ids.values())), "Invalid or incomplete coverage of 37 unique logical stages")
    store = Path(store).resolve(strict=True)
    stages, retained, unexpected = {}, [], []
    provenance = None
    for row in rows:
        key = stage_key(row)
        run = store / ids[key]
        require(run.resolve(strict=True) == run and run.is_dir(), f"Stage {key} escaped the supplied store")
        source = SavedRun(run)
        record = {k: v for k, v in source.record.items() if k != "path"}
        require({k: v for k, v in row.items() if k not in ROW_FIELDS | {"path"}} == record,
                f"Stage {key} report and verified status/checksums differ")
        prov = source.config["provenance"]
        if provenance is None:
            provenance = prov
        require(prov == provenance and prov["code_and_config_sha256"] == reference["code_and_config_sha256"]
                and prov["environment"]["packages"] == env_report["environment"]["packages"],
                f"Stage {key} code/package/host provenance differs")
        common = {"purpose": "full_recipe_fixture", "fixture_version": 1, "training_rows": 1024,
                  "validation_rows": 128, "test_rows": 128, "provenance": prov,
                  "validator_sha256": report["validator_sha256"], "environment_id": report["environment_id"]}
        if len(key) == 4:
            name, epochs, weight, nonunit = key
            common.update(request={"system": name, "recipe": recipe(name, epochs, weight)}, weight_invariance_audit=nonunit)
        else:
            method, name = re.fullmatch(r"(CEO|TO)\(([^()]+)\)", key[0]).groups()
            common.update(postprocessor=method, parent_id=ids[name, 50, .1, False])
        require(source.config == common, f"Stage {key} scientific request or parent reference differs")
        if source.status == "failed":
            allowed = key[0].startswith("CEO(") and source.failure["exception_type"] == FAILURE_TYPE
            (retained if allowed else unexpected).append(source.run_id)
        stages[key] = source
    require(sorted(retained) == sorted(report["retained_numerical_failures"])
            and sorted(unexpected) == sorted(report["unexpected_failures"])
            and report["status"] == ("failed" if unexpected else "passed"), "Fixture failure accounting differs")
    return stages, provenance


def compare_provenance(a, b):
    aenv, benv = a["environment"], b["environment"]
    for env in (aenv, benv):
        require(digest(env["machine_id"]), "Invalid reported machine identity")
        require(set(env["package_record_sha256"]) == set(aenv["package_record_sha256"])
                and all(map(digest, env["package_record_sha256"].values())), "Package RECORD inventory differs")
    require(aenv["machine_id"] != benv["machine_id"], "Both fixture runs report the same machine ID")
    for prov in (a, b):
        require(set(prov) == {"schema_version", "environment", "code_and_config_sha256"}, "Unexpected provenance fields")
    a_science = {k: v for k, v in aenv.items() if k not in HOST_FIELDS}
    b_science = {k: v for k, v in benv.items() if k not in HOST_FIELDS}
    require(a["schema_version"] == b["schema_version"] and a["code_and_config_sha256"] == b["code_and_config_sha256"]
            and set(aenv) == set(benv) and a_science == b_science,
            "Scientific implementation, platform, package versions or thread configuration differ")


def measured_arrays(left, right):
    differences, maxima = _compare_arrays(left, right)
    counts = {}
    for name in sorted(left.keys() & right.keys()):
        a, b = left[name], right[name]
        continuous = ((name.endswith("_scores") or "_extra_" in name) and not name.endswith("_labels")
                      and a.dtype.kind == b.dtype.kind == "f")
        if not continuous and a.shape == b.shape:
            counts[name] = {"compared": int(a.size), "different": int(np.count_nonzero(a != b))}
    return {"differences": differences, "max_abs_score_difference": max(maxima.values(), default=0.0),
            "max_abs_difference_by_score": maxima, "exact_counts": counts}


def settings(source):
    params = read_json(source.path / "resolved_params.json")
    if "postprocessor" in source.config:
        require(params.pop("parent_id") == source.config["parent_id"] and params["validation_prediction_seed"] == 3000,
                "Postprocessor resolved parent or validation seed differs")
    else:
        require(params["training_seed"] == 1000 and params["threads"] == 6, "Resolved training seed or threads differ")
    require(source.diagnostics["replay_seeds_checked"] == list(SEEDS), "Validated prediction seed range differs")
    return params


def compare_stage(key, a, b):
    row = {"logical_stage": list(key), "reference_run_id": a.run_id, "other_run_id": b.run_id,
           "reference_status": a.status, "other_status": b.status}
    if a.status != "success" or b.status != "success":
        row["differences"] = ["stage_status_or_missing_successful_outputs"]
        row["failure_types"] = [s.failure["exception_type"] if s.failure else None for s in (a, b)]
        return row
    left, right = _arrays(a), _arrays(b)
    row.update(measured_arrays(left, right))
    if settings(a) != settings(b):
        row["differences"].append("resolved_parameters")
    if a.diagnostics["score_semantics"] != b.diagnostics["score_semantics"]:
        row["differences"].append("score_semantics")
    streams = [[], []]
    for pos, (source, arrays) in enumerate(((a, left), (b, right))):
        require("training.npz" in source.record["checksums"], "Missing fit membership evidence")
        for part in PARTS:
            require(len(arrays[f"{part}_sample_ids"]) == 128, "Prediction partition has wrong size")
            for seed in SEEDS:
                pred = replay(source.diagnostics["frozen_state"], arrays, part, seed, source.diagnostics["score_semantics"][part])
                if seed == 3000:
                    require(np.array_equal(pred.labels, arrays[f"{part}_labels"])
                            and np.array_equal(pred.scores, arrays[f"{part}_scores"]), "Frozen state differs from saved predictions")
                streams[pos].append((pred.labels, pred.scores))
    labels_a, scores_a = (np.concatenate(column) for column in zip(*streams[0]))
    labels_b, scores_b = (np.concatenate(column) for column in zip(*streams[1]))
    replay_result = measured_arrays({"replay_labels": labels_a, "replay_scores": scores_a},
                                    {"replay_labels": labels_b, "replay_scores": scores_b})
    row["frozen_replay"] = replay_result
    row["differences"].extend(replay_result["differences"])
    return row


def other_environment_path(report_path):
    candidates = list(Path(report_path).parent.glob("environment-*.json"))
    require(len(candidates) == 1, "Supply --other-environment-report or place exactly one native environment report next to the fixture report")
    return candidates[0]


def compare(other_report, other_store, other_environment_report=None):
    ref = native_report(REFERENCE_REPORT, "full-recipes", REPORT_SHA)
    original = native_report(REFERENCE_ENV, "environment", ENV_SHA)
    for filename, sha in {**ref["code_and_config_sha256"], "scripts/validate_full_recipes.py": ref["validator_sha256"],
                          "scripts/validate_reference_environment.py": original["validator_sha256"],
                          "research/environments/windows-cp311.lock.txt": original["environment"]["lock_sha256"],
                          "research/environments/windows-cp311.wheels.json": original["environment"]["wheel_manifest_sha256"]}.items():
        require(_file_hash(ROOT / filename) == sha, f"Local reference source/lock differs: {filename}")
    other_env = other_environment_report or other_environment_path(other_report)
    env_a = verified_environment(REFERENCE_ENV, original)
    env_b = verified_environment(other_env, original)
    a, pa = read_fixture(REFERENCE_REPORT, REFERENCE_STORE, ref, env_a)
    b, pb = read_fixture(other_report, other_store, ref, env_b)
    compare_provenance(pa, pb)
    stages = [compare_stage(key, a[key], b[key]) for key in a]
    totals = {"saved_exact_values_compared": 0, "saved_exact_values_different": 0, "replayed_labels_compared": 0,
              "replayed_labels_different": 0, "max_abs_saved_score_difference": None, "max_abs_replayed_score_difference": None}
    for row in stages:
        if "exact_counts" in row:
            for group in row["exact_counts"].values():
                totals["saved_exact_values_compared"] += group["compared"]
                totals["saved_exact_values_different"] += group["different"]
            replay_result = row["frozen_replay"]
            for n in ("compared", "different"):
                totals[f"replayed_labels_{n}"] += replay_result["exact_counts"]["replay_labels"][n]
            for cat, value in (("saved", row["max_abs_score_difference"]), ("replayed", replay_result["max_abs_score_difference"])):
                key = f"max_abs_{cat}_score_difference"
                totals[key] = max(totals[key] or 0.0, value)
    evidence = {}
    for label, report, store, env_path, env, prov in (
            ("reference", REFERENCE_REPORT, REFERENCE_STORE, REFERENCE_ENV, env_a, pa),
            ("other", other_report, other_store, other_env, env_b, pb)):
        host = prov["environment"]
        evidence[label] = {"fixture_report": Path(report).name, "fixture_report_sha256": _file_hash(report),
                           "artifact_store": str(Path(store).resolve()), "environment_report": Path(env_path).name,
                           "environment_report_sha256": _file_hash(env_path), "provenance_sha256": canonical_hash(prov),
                           "machine_id": host["machine_id"], "cpu_count": host["cpu_count"], "processor": host["processor"],
                           "release": host["release"], "environment_id": env["environment_id"], "executable": env["executable"],
                           "package_record_inventory_sha256": canonical_hash(host["package_record_sha256"]),
                           "installed_file_integrity_sha256": canonical_hash(env["installed_file_integrity"]),
                           "hashed_files_verified": env["installed_file_integrity"]["hashed_files_verified"]}
    return {"schema_version": 1, "kind": "portable_synthetic_fixture_comparison",
            "status": "failed" if any(row["differences"] for row in stages) else "passed",
            "scope": "Shared 37-stage synthetic workload only; host IDs are self-reported hostname hashes.",
            "acceptance_rule": "Proposed for this shared check, adopted from experiment G: exact discrete outputs; absolute score tolerance with no relative tolerance.",
            "score_atol": SCORE_ATOL, "score_rtol": 0, "prediction_seeds": list(SEEDS),
            "fixture_seed": 818, "training_seed": 1000, "saved_prediction_seed": 3000,
            "threads": 6, "row_counts": ref["rows"], "validator_sha256": ref["validator_sha256"],
            "code_and_config_sha256": ref["code_and_config_sha256"],
            "reference_lock_sha256": original["environment"]["lock_sha256"],
            "reference_wheel_manifest_sha256": original["environment"]["wheel_manifest_sha256"],
            "comparison_source_sha256": _file_hash(Path(__file__)),
            "comparison_rules_source_sha256": _file_hash(ROOT / "scripts/verify_repeatability.py"),
            "evidence": evidence, "stages_checked": len(stages), "totals": totals, "stages": stages,
            "fit_calls": 0, "gate_ledger_modified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--other-report", type=Path, required=True)
    parser.add_argument("--other-store", type=Path, required=True)
    parser.add_argument("--other-environment-report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = compare(args.other_report, args.other_store, args.other_environment_report)
        _write_immutable(args.output, result)
    except (OSError, RuntimeError, KeyError, ValueError, TypeError, zipfile.BadZipFile) as exc:
        parser.exit(2, f"Comparison could not verify the evidence: {exc}\n")
    print(f"{result['status']}: {result['stages_checked']} synthetic stages. Details: {args.output}")
    return int(result["status"] != "passed")


if __name__ == "__main__":
    sys.exit(main())
