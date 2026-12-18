"""Check prepared datasets, saved splits and all preprocessing conditions.

This command does not train models or produce research outcome estimates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from research.data import load_dataset
from research.preprocessing import PROTECTED_FEATURE, fit_preprocessor
from research.splits import (
    SPLIT_SEEDS, load_split_manifest, make_split_manifest, save_split_manifest,
    split_indices,
)


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("adult", "compas", "german", "taiwan")


def run_smoke(dataset_ids, output_dir: Path, all_splits: bool = False) -> dict:
    output_dir = Path(output_dir)
    sources = {
        path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for pattern in ("research/*.py", "research/configs/datasets/*.yaml")
        for path in sorted(ROOT.glob(pattern))
    }
    report = {
        "schema_version": 1,
        "purpose": "Data/preprocessing correctness smoke; no model fits or outcome comparisons",
        "environment": {"numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
        "source_sha256": sources,
        "datasets": {},
    }
    for dataset_id in dataset_ids:
        data = load_dataset(dataset_id, root=ROOT)
        dataset_report = {"rows": len(data.frame), "splits": [], "preprocessing": []}
        first_manifest = None
        for seed in SPLIT_SEEDS if all_splits else (2000,):
            manifest_path = output_dir / "splits" / dataset_id / f"s{seed - 2000}.json"
            if manifest_path.exists():
                # Persisted partitions are the protocol's source of truth.
                # Revalidate the full data identity rather than silently
                # assigning new rows after a library/implementation change.
                manifest = load_split_manifest(manifest_path, data)
            else:
                manifest = make_split_manifest(data, split_seed=seed)
                save_split_manifest(manifest, manifest_path)
                if load_split_manifest(manifest_path, data) != manifest:
                    raise ValueError("Saved split differs from the generated split")
            if manifest["split_seed"] != seed or manifest["split_id"] != f"s{seed - 2000}":
                raise ValueError(f"Saved split identity does not match its requested seed: {manifest_path}")
            dataset_report["splits"].append({
                "split_id": manifest["split_id"], "manifest_id": manifest["manifest_id"],
                "method": manifest["method"],
                "counts": {name: part["row_count"] for name, part in manifest["partitions"].items()},
            })
            if first_manifest is None:
                first_manifest = manifest
        partitions = split_indices(first_manifest, data)
        train_indices = partitions["train"]
        for encoding in ("onehot", "ordinal"):
            for include_protected in (True, False):
                for scale_numeric in (False, True):
                    preprocessor = fit_preprocessor(
                        data.frame.iloc[train_indices], data.groups[train_indices],
                        numeric_features=data.metadata["numeric_features"],
                        categorical_features=data.metadata["categorical_features"],
                        protected_source_columns=data.metadata["protected_source_columns"],
                        encoding=encoding, include_protected=include_protected,
                        scale_numeric=scale_numeric,
                    )
                    if preprocessor.feature_names_out.count(PROTECTED_FEATURE) != int(include_protected):
                        raise ValueError("The transformed feature names violate protected-feature inclusion")
                    shapes = {}
                    for name, indices in partitions.items():
                        matrix = preprocessor.transform(data.frame.iloc[indices], data.groups[indices])
                        if not np.isfinite(matrix).all() or matrix.shape[0] != len(indices):
                            raise ValueError("Invalid transformed partition")
                        if include_protected and not np.array_equal(matrix[:, -1], data.groups[indices]):
                            raise ValueError("Protected metadata was scaled, duplicated or misaligned")
                        shapes[name] = list(matrix.shape)
                    dataset_report["preprocessing"].append({
                        "encoding": encoding, "include_protected": include_protected,
                        "scale_numeric": scale_numeric, "shapes": shapes,
                        "feature_names": list(preprocessor.feature_names_out),
                    })
        report["datasets"][dataset_id] = dataset_report
        print(f"{dataset_id}: {len(data.frame)} rows, {len(dataset_report['splits'])} saved splits, 8 preprocessing checks passed", flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "smoke-summary.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Report: {report_path.resolve()}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--all-splits", action="store_true", help="Validate all ten fixed split seeds")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/prepared/foundation-smoke")
    args = parser.parse_args()
    run_smoke(args.datasets, args.output_dir, args.all_splits)


if __name__ == "__main__":
    main()
