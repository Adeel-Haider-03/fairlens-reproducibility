"""Verify saved smoke artifacts without displaying comparative outcome metrics."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if sys.flags.optimize:
    raise RuntimeError("Run artifact verification without Python -O; integrity assertions must remain enabled")

import numpy as np

from research.artifacts import ArtifactStore
from research.data import load_dataset
from research.evaluation import evaluate_predictions


def verify(summary_path):
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    rows = summary["runs"]
    by_id = {row["run_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate run identities in execution summary")
    datasets, draws = {}, {}
    for row in rows:
        path = Path(row["path"])
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        checked = ArtifactStore(path.parent).lookup(config)
        assert checked["status"] == row["status"]
        assert checked["run_id"] == row["run_id"]
        assert config["dataset_id"] == row["dataset"]
        assert config["stage"]["id"] == row["method"]
        for parent_id in config["parent_ids"]:
            assert parent_id in by_id and by_id[parent_id]["dataset"] == row["dataset"]
        if row["status"] == "failed":
            failure = json.loads((path / "failure.json").read_text(encoding="utf-8"))
            assert failure["exception_type"] and failure["message"]
            continue
        if row["dataset"] not in datasets:
            data = load_dataset(row["dataset"])
            datasets[row["dataset"]] = data, {sample: i for i, sample in enumerate(data.sample_ids)}
        data, positions = datasets[row["dataset"]]
        diagnostics = json.loads((path / "diagnostics.json").read_text(encoding="utf-8"))
        metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
        with np.load(path / "predictions.npz", allow_pickle=False) as archive:
            arrays = dict(archive)
        with np.load(path / "training.npz", allow_pickle=False) as archive:
            training = dict(archive)
        partitions = {}
        for part in ("validation", "test"):
            sample_ids = arrays[f"{part}_sample_ids"]
            indices = np.array([positions[sample] for sample in sample_ids])
            assert len(set(sample_ids)) == len(sample_ids)
            np.testing.assert_array_equal(arrays[f"{part}_y_true"], data.labels[indices])
            np.testing.assert_array_equal(arrays[f"{part}_groups"], data.groups[indices])
            recomputed = evaluate_predictions(arrays[f"{part}_y_true"], arrays[f"{part}_labels"],
                                             arrays[f"{part}_groups"], arrays[f"{part}_scores"],
                                             score_semantics=diagnostics["score_semantics"][part])
            assert recomputed == metrics[part], "Stored metrics differ from raw-prediction recomputation"
            partitions[part] = set(sample_ids)
            for parent_id in config["parent_ids"]:
                with np.load(Path(by_id[parent_id]["path"]) / "predictions.npz", allow_pickle=False) as parent:
                    np.testing.assert_array_equal(sample_ids, parent[f"{part}_sample_ids"])
                    np.testing.assert_array_equal(arrays[f"{part}_extra_parent_scores"], parent[f"{part}_scores"])
        assert not partitions["validation"] & partitions["test"]
        if not config["parent_ids"]:
            fit_ids = training["fit_sample_ids"]
            indices = np.array([positions[sample] for sample in fit_ids])
            np.testing.assert_array_equal(training["fit_labels"], data.labels[indices])
            np.testing.assert_array_equal(training["fit_groups"], data.groups[indices])
            assert not set(fit_ids) & (partitions["validation"] | partitions["test"])
            assert len(training["fit_instance_weights"]) == len(fit_ids)
            if diagnostics.get("sampling"):
                sampling = diagnostics["sampling"]
                np.testing.assert_array_equal(training["source_sample_ids"][training["draw_indices"]], fit_ids)
                np.testing.assert_array_equal(sampling["sampled_ids"], fit_ids)
                np.testing.assert_array_equal(training["fit_instance_weights"], np.ones(len(fit_ids)))
                draws.setdefault(row["dataset"], {})[sampling["condition"]] = sampling
        else:
            assert set(training["fit_sample_ids"]) == partitions["validation"]
    for conditions in draws.values():
        assert set(conditions) == {"uniform", "weighted"}
        assert conditions["uniform"]["common_uniforms"] == conditions["weighted"]["common_uniforms"]
        assert conditions["uniform"]["stable_source_ids"] == conditions["weighted"]["stable_source_ids"]
    result = {"verified_stages": len(rows), "successful_stages": sum(row["status"] == "success" for row in rows),
              "retained_failures": sum(row["status"] == "failed" for row in rows),
              "checks": ["file checksums", "sample/label/group alignment", "fit partition isolation",
                         "metrics recomputed from raw predictions", "actual parent scores", "matched D17 draws"]}
    return result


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
