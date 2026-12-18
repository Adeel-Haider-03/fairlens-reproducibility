"""Recompute policy decisions and verify lineage without printing test metrics."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from research.apply_policies import CONTEXT_KEYS, SavedRun, _metrics, load_sources, read_json
from research.artifacts import canonical_hash
from research.policies import choose_guard, choose_legacy_adaptive


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(summary_path):
    summary_path = Path(summary_path).resolve()
    summary = read_json(summary_path)
    require(summary["purpose"] == "derived_correctness_smoke" and summary["base_model_fits"] == 0,
            "Not an offline correctness-policy summary")
    sources = load_sources(summary["source_summary"])
    require(set(summary["source_run_ids"]) == {source.run_id for source in sources.values()}, "Source inventory differs")
    derived = {}
    for row in summary["runs"]:
        source = SavedRun(summary_path.parent / row["run_id"])
        require(source.status == row["status"] and source.config["dataset_id"] == row["dataset"], "Summary outcome differs")
        key = row["dataset"], row["method"]
        require(key not in derived, "Duplicate derived dataset/method")
        derived[key] = source
    datasets = sorted({key[0] for key in sources})
    expected_names = {"Guard[off;fallback=None]", "LegacyAdaptiveCEO[corrected-ADB;fallback=RW-RF]"}
    expected_names |= {f"Guard[{t};fallback={f}]" for t in (0, 25, 50, 100) for f in ("RW-RF", "RW-LR")}
    expected_names |= {f"LegacyCandidate[{cost};ADB]" for cost in ("fnr", "fpr", "weighted")}
    require(set(derived) == {(dataset, name) for dataset in datasets for name in expected_names}, "Derived coverage differs")
    policies, candidates, invalid_legacy = 0, 0, 0
    all_by_id = {source.run_id: source for source in [*sources.values(), *derived.values()]}
    for (dataset, name), output in derived.items():
        parent = sources[dataset, "ADB"]
        stage = output.config["stage"]
        require(output.config["source_context_sha256"] == canonical_hash({key: parent.config[key] for key in CONTEXT_KEYS}),
                "Source context identity differs")
        require(set(output.config["parent_ids"]).issubset(all_by_id), "Undeclared input stage")
        if stage.get("method") == "CEO":
            candidates += 1
            require(output.config["parent_ids"] == [parent.run_id], "Adaptive parent differs")
            require(stage["ceo_validity"] == "legacy_library_comparison", "Historical numerical mode missing")
            require(stage["parent_score_transform"] == "legacy_clip_0.001_0.999", "Historical score transform missing")
            if output.status == "success":
                invalid_legacy += bool(output.diagnostics["legacy_invalid_parameters"])
                arrays, original = output.arrays(), parent.arrays()
                for part in ("validation", "test"):
                    for field in ("sample_ids", "y_true", "groups"):
                        np.testing.assert_array_equal(arrays[f"{part}_{field}"], original[f"{part}_{field}"])
                    np.testing.assert_array_equal(arrays[f"{part}_extra_parent_scores"],
                                                  np.clip(original[f"{part}_scores"], .001, .999))
                require(not output.diagnostics["parent_refitted"], "Parent was refitted")
        else:
            policies += 1
            if stage["policy"] == "guard":
                candidate = sources[dataset, "CEO(ADB)"]
                fallback = None if stage["threshold"] == "off" else sources[dataset, stage["fallback"]]
                decision = choose_guard(candidate.validation_result(),
                                        None if fallback is None else fallback.validation_result(), stage["threshold"])
                expected_ids = [candidate.run_id] + ([] if fallback is None else [fallback.run_id])
            else:
                candidate_map = {cost: derived[dataset, f"LegacyCandidate[{cost};ADB]"] for cost in ("fnr", "fpr", "weighted")}
                fallback = sources[dataset, "RW-RF"]
                decision = choose_legacy_adaptive({cost: source.validation_result() for cost, source in candidate_map.items()},
                                                   fallback.validation_result())
                expected_ids = [source.run_id for source in candidate_map.values()] + [fallback.run_id]
            require(output.config["parent_ids"] == expected_ids, "Policy input order/identity differs")
            recorded = output.diagnostics if output.status == "success" else output.failure["diagnostics"]
            require(output.status == decision.status, "Policy status does not reproduce")
            for key, value in decision.diagnostics.items():
                require(recorded[key] == value, f"Policy diagnostic does not reproduce: {key}")
            if output.status == "success":
                arrays, selected = output.arrays(), all_by_id[decision.selected_run_id].arrays()
                require(set(arrays) == set(selected), "Selected prediction inventory differs")
                for key in arrays:
                    np.testing.assert_array_equal(arrays[key], selected[key])
        if output.status == "success":
            arrays = output.arrays()
            require(not set(arrays["validation_sample_ids"]) & set(arrays["test_sample_ids"]), "Validation/test overlap")
            metrics = _metrics(arrays, output.diagnostics["score_semantics"])
            require(canonical_hash(metrics) == canonical_hash(read_json(output.path / "metrics.json")), "Saved metrics differ")
            with np.load(output.path / "training.npz", allow_pickle=False) as fitting:
                np.testing.assert_array_equal(fitting["fit_sample_ids"], arrays["validation_sample_ids"])
    succeeded = sum(source.status == "success" for source in derived.values())
    require(summary["success_count"] == succeeded and summary["failure_count"] == len(derived) - succeeded,
            "Summary counts differ")
    return {"verified_source_stages": len(sources), "verified_derived_stages": len(derived),
            "successes": succeeded, "retained_failures": len(derived) - succeeded,
            "policy_decisions_recomputed": policies, "adaptive_candidate_fits": candidates,
            "legacy_candidates_with_invalid_raw_mixing_parameters": invalid_legacy, "base_model_fits": 0,
            "checks": ["checksums and source identities", "exact validation-only decision replay",
                       "selected predictions copied unchanged", "validation/test separation", "validation-only fitting IDs",
                       "metrics recomputed from predictions", "declared legacy clipping and numerical mode"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = verify(args.summary)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
