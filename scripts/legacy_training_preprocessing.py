"""Track L's training-only preprocessing rung on the favorable rung's unchanged rows and labels."""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from research.artifacts import canonical_hash, capture_provenance
from research.data import load_dataset, load_spec
from research.preprocessing import fit_preprocessor
from scripts import legacy_compatibility as legacy
from scripts import legacy_favorable_labels as favorable
from scripts.legacy_partition_accounting import _row_digest
from scripts.legacy_rung_protocol import partition_record, resolve_rung
from scripts.run_measured_pilot import ROOT, sha


RUNG = "training_only_preprocessing"
ADAPTER_SOURCES = (*favorable.ADAPTER_SOURCES, "scripts/legacy_training_preprocessing.py",
                   "research/preprocessing.py")


@dataclass
class PreparedTraining(favorable.PreparedFavorable):
    """Distinguish this rung's transformed inputs from its verified predecessor."""


def apply_training_preprocessing(favorable_prepared, frame, spec):
    """Fit on the training subset of a raw canonical frame indexed by archived CSV ordinals.

    The caller supplies the verified favorable-rung partitions and the canonical
    frame in its original source row order. An intervention on holdout values
    can use this same entry point, preserving the frame index. The ancestor's
    already transformed predictors, imputation statistics and scaler never enter
    this fit.
    """
    old = favorable_prepared
    if not isinstance(old, favorable.PreparedFavorable) or old.metadata.get("rung") != favorable.RUNG:
        raise ValueError("Training-only preprocessing requires verified favorable-rung inputs")
    meta = old.metadata
    protected = meta["protected_attribute"]
    features = list(spec["feature_columns"])
    names = [*features, protected]
    if spec["dataset_id"] != meta["dataset"] or names != meta["feature_names"]:
        raise ValueError("Declared schema differs from the cached feature order")
    if (not isinstance(frame, pd.DataFrame) or frame.columns.has_duplicates or list(frame.columns) != features
            or frame.index.dtype.kind not in "iu" or not np.array_equal(frame.index, np.arange(len(frame)))):
        raise ValueError("Provide the canonical feature frame in original archived row and column order")
    indices = {name: part.rows for name, part in old.parts.items()}
    if set(indices) != set(legacy.PARTITIONS) or any(
        ix.ndim != 1 or ix.dtype.kind not in "iu" or not len(ix) for ix in indices.values()
    ) or not np.array_equal(np.sort(np.concatenate(list(indices.values()))), np.arange(len(frame))):
        raise ValueError("The three partitions must cover each canonical row exactly once")
    if any(_row_digest(ix) != meta["partition_ordinals_sha256"][name] for name, ix in indices.items()):
        raise ValueError("Partition order differs from the verified favorable preparation")

    frames = {name: frame.iloc[ix] for name, ix in indices.items()}
    train = old.parts["train"]
    numeric = list(spec["numeric_features"])
    categorical = list(spec["categorical_features"])
    transformer = fit_preprocessor(frames["train"], train.a, numeric_features=numeric,
                                   categorical_features=categorical, protected_source_columns=spec["protected_source_columns"],
                                   encoding="ordinal", include_protected=True, scale_numeric=False)
    # ResearchPreprocessor returns numeric, nominal, A blocks. Restore the
    # archived interleaved column order before passing X to any family or ADB.
    block_names = [*numeric, *categorical, protected]
    order = [block_names.index(feature) for feature in names]
    matrices = {p: np.asfortranarray(transformer.transform(frames[p], part.a)[:, order])
                for p, part in old.parts.items()}
    scaler = StandardScaler().fit(matrices["train"])
    parts = {p: replace(part, x=matrices[p], scaled=np.asfortranarray(scaler.transform(matrices[p])))
             for p, part in old.parts.items()}
    state = {
        "fit_partition": "train", "train_ordinals_sha256": _row_digest(train.rows),
        "feature_names": names, "numeric_features": numeric, "categorical_features": categorical,
        "numeric_medians": (dict(zip(numeric, transformer.numeric_imputer.statistics_.tolist())) if numeric else {}),
        "categorical_modes": (dict(zip(categorical, transformer.categorical_imputer.statistics_.tolist()))
                              if categorical else {}),
        "ordinal_categories": (dict(zip(categorical, (x.tolist() for x in transformer.encoder.categories_)))
                               if categorical else {}),
        "unknown_value": -1,
        "training_scaler": {"mean": scaler.mean_.tolist(), "var": scaler.var_.tolist(),
                            "scale": scaler.scale_.tolist(), "n_samples_seen": int(scaler.n_samples_seen_)},
    }
    diagnostics = {}
    hashes = {}
    for p, part in parts.items():
        diagnostics[p] = {
            "missing_counts": {col: int(frames[p][col].isna().sum()) for col in features},
            "unknown_category_counts": {col: int(np.count_nonzero(part.x[:, names.index(col)] == -1))
                                        for col in categorical}}
        hashes[p] = {"x": legacy._array_hash(part.x), "scaled": legacy._array_hash(part.scaled)}
    metadata = {k: v for k, v in meta.items() if k not in ("full_data_imputation", "full_data_label_encoder_classes")}
    metadata.update(rung=RUNG, favorable_preparation_id=canonical_hash(meta), fit_state=state,
                    fit_state_id=canonical_hash(state), matrix_sha256=hashes, partition_diagnostics=diagnostics,
                    training_scaler_mean=state["training_scaler"]["mean"], training_scaler_scale=state["training_scaler"]["scale"])
    return PreparedTraining(parts, metadata, old.adb_script, old.legacy_labels, old.source_labels)


def prepare_training_preprocessing(archive_path, dataset, legacy_seed):
    """Reconstruct the prior rung for lineage verification, then fit independent train-only transforms."""
    old = favorable.prepare_favorable_labels(archive_path, dataset, legacy_seed)
    spec = load_spec(dataset)
    data = load_dataset(dataset)
    expected_ids = [f"{dataset}:{old.metadata['data_sha256'][:12]}:{i:06d}" for i in range(spec["expected_rows"])]
    if data.metadata["raw_sha256"] != old.metadata["data_sha256"] or not np.array_equal(data.sample_ids, expected_ids):
        raise ValueError("Canonical raw predictors differ from the source verified by the favorable rung")
    protocol = json.loads(favorable.RUNG_PROTOCOL.read_bytes())
    binding = protocol["bindings"][f"{dataset}/{legacy_seed}"][RUNG]
    if binding != {"partition_id": old.metadata["partition_id"], "split_manifest_id": None, "split_seed": legacy_seed}:
        raise ValueError("Training-only rung differs from the reviewed favorable partition")
    return apply_training_preprocessing(old, data.frame, spec)


def _verify_prepared(prepared):
    prep = prepared.metadata
    if hashlib.sha256(prepared.adb_script).hexdigest() != prep["adb_subprocess_sha256"]:
        raise ValueError("ADB worker differs from its verified preparation")
    state = prep["fit_state"]
    if (canonical_hash(state) != prep["fit_state_id"] or set(prepared.parts) != set(legacy.PARTITIONS)
            or _row_digest(prepared.parts["train"].rows) != state["train_ordinals_sha256"]):
        raise ValueError("Fitted training state or training row order differs from its recorded identity")
    n_rows = sum(len(p.rows) for p in prepared.parts.values())
    raw_y = np.empty(n_rows, dtype=int)
    raw_group = np.empty_like(raw_y)
    indices = {}
    for name, part in prepared.parts.items():
        expected_shape = (len(part.rows), len(prep["feature_names"]))
        if (part.rows.ndim != 1 or part.rows.dtype.kind not in "iu" or np.any(part.rows >= n_rows)
                or np.any(part.rows < 0) or _row_digest(part.rows) != prep["partition_ordinals_sha256"][name]
                or part.x.shape != expected_shape or part.scaled.shape != expected_shape
                or part.a.shape != part.rows.shape or part.y.shape != part.rows.shape
                or not np.array_equal(part.x[:, -1], part.a) or not np.isin(part.y, [0, 1]).all()
                or not np.isin(part.a, [0, 1]).all()):
            raise ValueError(f"{name} rows, matrix shapes, targets or protected metadata differ")
        hashes = {"x": legacy._array_hash(part.x), "scaled": legacy._array_hash(part.scaled)}
        if hashes != prep["matrix_sha256"][name]:
            raise ValueError(f"{name} predictor matrix differs from its recorded identity")
        raw_y[part.rows], raw_group[part.rows] = part.y, part.a
        indices[name] = part.rows
    record = partition_record(prep["data_sha256"], indices, raw_y, raw_group)
    if record["partition_id"] != prep["partition_id"]:
        raise ValueError("Ordered source rows, outcomes or groups differ from the approved partition")


def run_training_preprocessing(prepared, family):
    """Run the historical family, ADB, raw calibration candidates and guard on training-only matrices."""
    if not isinstance(prepared, PreparedTraining) or prepared.metadata.get("rung") != RUNG:
        raise ValueError("Expected a prepared training-only preprocessing rung")
    _verify_prepared(prepared)
    prep = prepared.metadata
    dataset, seed = prep["dataset"], prep["legacy_seed"]
    config = resolve_rung(dataset, family, seed, RUNG)
    bindings = {f: sha(ROOT / f) for f in ADAPTER_SOURCES}
    implementation = canonical_hash({"rung": RUNG, "sources": bindings, "reference": capture_provenance(),
                                     "LOKY_MAX_CPU_COUNT": os.environ.get("LOKY_MAX_CPU_COUNT")})
    common = {"dataset": dataset, "family": family, "legacy_seed": seed, "rung": RUNG,
              "implementation_id": implementation, "preparation_id": canonical_hash(prep)}
    stages, arrays = {}, {}
    for name, part in prepared.parts.items():
        arrays.update({f"{name}_ordinals": part.rows, f"{name}_y": part.y, f"{name}_a": part.a,
                       f"{name}_legacy_y": prepared.legacy_labels[name],
                       f"{name}_source_label": prepared.source_labels[name]})
    indices = np.arange(len(prepared.parts["train"].rows))
    identity = {**common, "method": "baseline", "training_seed": config["training_seed"]}
    legacy._run_stage("baseline", identity, stages, arrays, prepared,
                      lambda s: legacy._baseline(prepared, family, indices, None, s))
    legacy._run_mitigation(prepared, family, arrays, stages, common, config, indices)
    metadata = {"dataset": dataset, "legacy_seed": seed, "family": family, "rung": RUNG, "branch": RUNG,
                "model_seed": config["training_seed"], "seed_roles": config, "preparation": prep,
                "source_files_sha256": bindings, "implementation_id": implementation, "stages": stages,
                "predictor_fit_attempts": sum(s["predictor_fit_attempts"] for s in stages.values())}
    return metadata, arrays
