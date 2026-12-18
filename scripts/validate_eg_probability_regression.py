"""Gated COMPAS EG-RF regression: one corrected parent and 30 frozen predictions.

This is bounded correction evidence, not a complete G or resource-pilot gate.
Existing identities are verified/reused; original failures are never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import traceback

from scripts.resource_monitor import ResourceMonitor, logical_storage
from scripts.run_measured_pilot import read, sha

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIAGNOSTIC = ROOT / "artifacts/phase2-probability-diagnostic/851e944548ff6b4fab1e0f172a00cc3f4ac27f1b335e2429caf93f7abf704c44"


def select_targets(manifest):
    required = {"dataset": "compas", "system": "EG-RF", "split_seed": 2000,
                "training_seed": 1000, "repeat_id": 0, "encoding": "onehot", "include_protected": True}
    fits = [n for n in manifest["nodes"] if n["kind"] == "fit"
            and all(n["spec"].get(k) == v for k, v in required.items())]
    if len(fits) != 1 or fits[0]["dependencies"] or fits[0].get("blocked_by"):
        raise ValueError("Regression requires exactly one unblocked primary COMPAS EG-RF parent")
    parent = fits[0]
    predictions = [n for n in manifest["nodes"] if n["kind"] == "prediction"
                   and n["dependencies"] == [parent["node_id"]]]
    if (len(predictions) != 30 or {n["spec"].get("prediction_seed") for n in predictions} != set(range(3000, 3030))
            or any(n["spec"].get("fitted_id") != parent["node_id"]
                   or n["spec"].get("partitions") != ["validation", "test"]
                   or n.get("blocked_by") or n["context"] != parent["context"] for n in predictions)):
        raise ValueError("Regression requires all 30 correctly bound prediction seeds")
    wanted = {parent["node_id"], *(n["node_id"] for n in predictions)}
    targets = [n["node_id"] for n in manifest["nodes"] if n["node_id"] in wanted]
    if len(targets) != 31 or targets[0] != parent["node_id"]:
        raise ValueError("Regression targets must be unique and dependency ordered")
    return targets, parent["node_id"]


def _same_bits(left, right):
    import numpy as np
    a, b = np.asarray(left), np.asarray(right)
    return a.shape == b.shape and a.dtype == b.dtype and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()


def audit_arrays(parent_arrays, prediction_arrays, seed):
    import numpy as np
    if set(parent_arrays) != set(prediction_arrays):
        raise ValueError("Frozen array inventory differs")
    observations = {}
    for part in ("validation", "test"):
        names = {suffix: f"{part}_{suffix}" for suffix in (
            "scores", "labels", "extra_raw_eg_decision_probabilities", "extra_eg_upper_endpoint_correction")}
        if any(key not in parent_arrays or key not in prediction_arrays for key in names.values()):
            raise ValueError("Required probability evidence array is missing")
        raw = np.asarray(prediction_arrays[names["extra_raw_eg_decision_probabilities"]])
        scores = np.asarray(prediction_arrays[names["scores"]])
        labels = np.asarray(prediction_arrays[names["labels"]])
        mask = np.asarray(prediction_arrays[names["extra_eg_upper_endpoint_correction"]])
        if (raw.ndim != 1 or not len(raw) or any(a.shape != raw.shape for a in (scores, labels, mask))
                or not np.isfinite(raw).all() or (raw < 0).any()
                or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any()):
            raise ValueError("Probability arrays are invalid or misaligned")
        if not _same_bits(scores, np.where(raw > 1., 1., raw)) or not np.array_equal(mask, raw > 1.):
            raise ValueError("Effective probabilities or correction masks differ from declared rule")
        draws = np.random.RandomState(seed).rand(len(raw))
        if not np.array_equal(labels, (raw >= draws).astype(int)) or not np.array_equal(labels, (scores >= draws).astype(int)):
            raise ValueError("Frozen labels differ from raw/effective probability replay")
        observations[part] = {"rows": len(raw), "corrected_upper_count": int(mask.sum()),
            "raw_min": float(raw.min()), "raw_max": float(raw.max()),
            "effective_min": float(scores.min()), "effective_max": float(scores.max()),
            "raw_sha256": hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest()}
    changing = {f"{part}_labels" for part in ("validation", "test")}
    for key in parent_arrays.keys()-changing:
        if not _same_bits(parent_arrays[key], prediction_arrays[key]):
            raise ValueError(f"Frozen array changed: {key}")
    return observations


def run_regression(manifest_path, *, gates, store_root, diagnostic_path=DEFAULT_DIAGNOSTIC, root=ROOT):
    monitor = None
    report = {"schema_version": 1, "kind": "eg_probability_regression", "status": "failed",
              "full_g_gate": "incomplete", "full_resource_pilot_gate": "incomplete",
              "resource_scope": "one parent and frozen predictions in a worker; not a complete reference cell",
              "source_sha256": {p: sha(Path(root)/p) for p in ("scripts/validate_eg_probability_regression.py",
                                        "scripts/resource_monitor.py", "scripts/run_measured_pilot.py")}}
    try:
        monitor = ResourceMonitor(.2).start()
        from research.campaign import execute
        from research.artifacts import ArtifactStore, canonical_hash
        from research.apply_policies import SavedRun
        from scripts.run_measured_pilot import expected_attempts
        import numpy as np
        manifest_path, gates, store_root = Path(manifest_path).resolve(), Path(gates).resolve(), Path(store_root).resolve()
        manifest = read(manifest_path)
        targets, parent_id = select_targets(manifest)
        nodes = {n["node_id"]: n for n in manifest["nodes"]}
        diagnostic_path = Path(diagnostic_path).resolve()
        diagnostic = SavedRun(diagnostic_path)
        failure = diagnostic.failure if diagnostic.status == "failed" else {}
        observations = failure.get("diagnostics", {}).get("probability_probe", [])
        if (diagnostic.config.get("purpose") != "eg_probability_failure_diagnostic"
                or failure.get("diagnostics", {}).get("original_failure_reproduced") is not True
                or len(observations) != 2 or observations[0]["raw_pmf_sha256"] != observations[1]["raw_pmf_sha256"]):
            raise ValueError("Historical diagnostic is not a verified reproduced failure")
        source_config = diagnostic.config["source_config"]
        source_path = Path(root)/"artifacts/phase2-pilot"/diagnostic.config["source_run_id"]
        source = ArtifactStore(source_path.parent).lookup(source_config)
        if (source is None or source["status"] != "failed" or source["run_id"] != source_path.name
                or sha(source_path/"status.json") != diagnostic.config["source_status_sha256"]
                or source_config["spec"] != nodes[parent_id]["spec"]
                or source_config["context"] != nodes[parent_id]["context"]
                or source_config["environment_id"] != manifest["environment_id"]):
            raise ValueError("Original failed configuration or context differs")
        expected = expected_attempts(manifest, targets)
        prior = {key for key, value in expected.items() if (store_root/value["run_id"]).exists()}
        report.update({key: manifest[key] for key in ("manifest_id", "environment_id", "registry_sha256")})
        report.update({"manifest_path": str(manifest_path), "manifest_sha256": sha(manifest_path),
            "code_and_config_sha256": manifest["provenance"]["code_and_config_sha256"],
            "gates_path": str(gates), "gates_sha256": sha(gates), "targets": targets,
            "original_failure": {"path": str(source_path), "run_id": source_path.name,
                                 "status_sha256": sha(source_path/"status.json")},
            "diagnostic": {"path": str(diagnostic_path), "run_id": diagnostic.run_id,
                           "status_sha256": sha(diagnostic_path/"status.json")}})
        summary = execute(manifest, targets, store_root=store_root, gate_path=gates, mode="pilot", root=root)
        summary_path = store_root/f"summary-{canonical_hash(summary)[:16]}.json"
        report["summary"] = {"path": str(summary_path), "sha256": sha(summary_path)}
        if len(summary["runs"]) != 31 or any(row["status"] != "success" for row in summary["runs"]):
            raise ValueError("The focused regression retained unsuccessful stages")
        saved = {}
        for row in summary["runs"]:
            expected_record = ArtifactStore(store_root).lookup(expected[row["node_id"]]["identity"])
            if expected_record["run_id"] != row["run_id"]:
                raise ValueError("Unexpected scientific attempt or retry")
            saved[row["node_id"]] = SavedRun(store_root/row["run_id"])
        parent = saved[parent_id]
        arrays = parent.arrays()
        report["probability_observations"] = audit_arrays(arrays, arrays, 3000)
        raw_validation = arrays["validation_extra_raw_eg_decision_probabilities"]
        pmf = np.column_stack((1.-raw_validation, raw_validation))
        pmf_hash = hashlib.sha256(np.ascontiguousarray(pmf).tobytes()).hexdigest()
        report["validation_raw_pmf_sha256"] = pmf_hash
        report["matches_original_diagnostic_raw_pmf"] = pmf_hash == observations[0]["raw_pmf_sha256"]
        if not report["matches_original_diagnostic_raw_pmf"]:
            raise ValueError("Corrected fit does not reproduce the original diagnostic raw PMF")
        seeds = []
        for key, run in saved.items():
            if key == parent_id:
                continue
            seed = nodes[key]["spec"]["prediction_seed"]
            audit_arrays(arrays, run.arrays(), seed)
            seeds.append(seed)
        report.update({"status": "passed", "parent_run_id": parent.run_id,
            "verified_stages": 31, "prediction_seeds_verified": sorted(seeds),
            "new_parent_fits": int(parent_id not in prior), "reused_stages": len(prior),
            "new_stage_elapsed_seconds": sum(row["elapsed_seconds"] for row in summary["runs"] if row["node_id"] not in prior),
            "internal_oracle_calls": parent.diagnostics["internal_fit_count"],
            "stages": [{"node_id": key, "run_id": run.run_id, "status_sha256": sha(run.path/"status.json"),
                         "execution": "reused" if key in prior else "new", "storage": logical_storage(run.path)}
                       for key, run in saved.items()]})
    except Exception as error:
        report["error"] = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
    finally:
        try:
            if monitor is None or not hasattr(monitor, "thread"):
                raise RuntimeError("Resource monitor did not start")
            report["resources"] = monitor.stop()
            if report["resources"]["status"] != "passed":
                report["status"] = "failed"
        except Exception as error:
            report["status"] = "failed"
            report["measurement_error"] = {"type": type(error).__name__, "message": str(error)}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--gates", type=Path, required=True)
    parser.add_argument("--store", type=Path, default=ROOT/"artifacts/phase2-eg-contract")
    parser.add_argument("--diagnostic", type=Path, default=DEFAULT_DIAGNOSTIC)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Regression report already exists; inspect it instead of restarting")
    report = run_regression(args.manifest, gates=args.gates, store_root=args.store, diagnostic_path=args.diagnostic)
    from research.campaign import _write_immutable
    _write_immutable(args.output, report)
    print(json.dumps({"status": report["status"], "report": str(args.output),
                      "verified_stages": report.get("verified_stages"), "new_parent_fits": report.get("new_parent_fits"),
                      "matches_original_diagnostic_raw_pmf": report.get("matches_original_diagnostic_raw_pmf")}))
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
