"""Versioned 60/20/20 group-by-label splits with immutable sample manifests.

Unique-entity datasets use two stratified shuffle splits. If an entity occurs
more than once, a shuffled five-fold StratifiedGroupKFold allocates folds 0 and
1 to validation/test and the remaining three to training. The grouped path
preserves entities but only approximates row proportions and joint-stratum
counts; every deviation is recorded. Neither path searches for another seed.
"""

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


PARTITIONS = ("train", "validation", "test")
FRACTIONS = {"train": 0.6, "validation": 0.2, "test": 0.2}
SPLIT_SEEDS = tuple(range(2000, 2010))


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _scalar(value):
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (str, int, float, bool)):
        return value
    raise ValueError(f"Unsupported data value type for fingerprint: {type(value).__name__}")


def _validate_data(data) -> None:
    count = len(data.frame)
    if count == 0 or data.frame.columns.has_duplicates:
        raise ValueError("Prepared data is empty or has duplicate feature names.")
    for name in ("labels", "groups", "sample_ids", "entity_ids"):
        values = np.asarray(getattr(data, name))
        if values.ndim != 1 or len(values) != count:
            raise ValueError(f"{name} must align one-to-one with prepared rows.")
    for name in ("labels", "groups"):
        if not np.isin(getattr(data, name), [0, 1]).all():
            raise ValueError(f"{name} must be binary and nonmissing.")
    for name in ("sample_ids", "entity_ids"):
        if any(not isinstance(value, (str, np.str_)) or not value for value in getattr(data, name)):
            raise ValueError(f"{name} must be nonempty strings.")
    if len(set(data.sample_ids)) != count:
        raise ValueError("Sample IDs must be unique.")


def dataset_fingerprint(data) -> str:
    """Hash the complete ordered prepared values, schema, labels and identities.

    This does not claim to identify model code or an execution environment;
    those identities belong in the later run registry.
    """
    _validate_data(data)
    digest = hashlib.sha256()
    digest.update(_canonical({
        "dataset_id": data.dataset_id,
        "columns": list(data.frame.columns),
        "dtypes": [str(dtype) for dtype in data.frame.dtypes],
    }))
    for values, label, group, sample, entity in zip(
        data.frame.itertuples(index=False, name=None), data.labels, data.groups,
        data.sample_ids, data.entity_ids, strict=True,
    ):
        digest.update(b"\n")
        digest.update(_canonical([[_scalar(value) for value in values], int(label), int(group), str(sample), str(entity)]))
    return digest.hexdigest()


def _strata(data) -> np.ndarray:
    return np.asarray(data.groups, dtype=int) * 2 + np.asarray(data.labels, dtype=int)


def _counts(indices, data) -> dict:
    counts = Counter(int(value) for value in _strata(data)[indices])
    return {f"group_{group}_label_{label}": counts.get(group * 2 + label, 0) for group in (0, 1) for label in (0, 1)}


def _manifest_id(manifest: dict) -> str:
    return hashlib.sha256(_canonical({key: value for key, value in manifest.items() if key != "manifest_id"})).hexdigest()


def make_split_manifest(data, split_seed: int = 2000) -> dict:
    """Create one prespecified split; fail explicitly if any stratum is absent."""
    _validate_data(data)
    if isinstance(split_seed, (bool, np.bool_)) or not isinstance(split_seed, (int, np.integer)) or split_seed not in SPLIT_SEEDS:
        raise ValueError("Controlled split_seed must be one of 2000 through 2009.")
    split_seed = int(split_seed)
    strata = _strata(data)
    if set(strata) != {0, 1, 2, 3}:
        raise ValueError("All four protected-group/label strata are required.")
    indices = np.arange(len(data.frame))
    entities = np.asarray(data.entity_ids)
    grouped = len(set(entities)) != len(entities)
    try:
        if grouped:
            splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=int(split_seed))
            folds = [held_out for _, held_out in splitter.split(indices, strata, groups=entities)]
            allocation = {"train": np.concatenate(folds[2:]), "validation": folds[0], "test": folds[1]}
            method = "stratified_group_kfold_5_fixed_fold_allocation"
        else:
            train, held_out = train_test_split(indices, test_size=0.4, stratify=strata, random_state=int(split_seed))
            validation, test = train_test_split(held_out, test_size=0.5, stratify=strata[held_out], random_state=int(split_seed))
            allocation = {"train": train, "validation": validation, "test": test}
            method = "joint_stratified_shuffle_60_20_20"
    except ValueError as exc:
        raise ValueError(f"Prespecified split {split_seed} is infeasible; no alternative seed was tried: {exc}") from exc
    allocation = {name: np.sort(values) for name, values in allocation.items()}
    total_counts = _counts(indices, data)
    partitions = {}
    for name, selected in allocation.items():
        counts = _counts(selected, data)
        if not all(counts.values()):
            raise ValueError(f"Prespecified split {split_seed} leaves an empty stratum in {name}; no alternative seed was tried.")
        partitions[name] = {
            "sample_ids": [str(value) for value in np.asarray(data.sample_ids)[selected]],
            "row_count": len(selected),
            "entity_count": len(set(entities[selected])),
            "group_label_counts": counts,
            "row_fraction": len(selected) / len(data.frame),
            "row_count_deviation_from_target": len(selected) - FRACTIONS[name] * len(data.frame),
            "stratum_count_deviations_from_target": {key: counts[key] - FRACTIONS[name] * value for key, value in total_counts.items()},
        }
    manifest = {
        "schema_version": 1,
        "dataset_id": data.dataset_id,
        "dataset_fingerprint": dataset_fingerprint(data),
        "split_seed": int(split_seed),
        "split_id": f"s{split_seed - 2000}",
        "target_fractions": FRACTIONS.copy(),
        "method": method,
        "entity_blocking_used": grouped,
        "allocation_note": (
            "Entity blocks take precedence; five jointly stratified folds approximate 60/20/20. No seed search."
            if grouped else "Two joint-stratified shuffle splits; integer row counts may round. No seed search."
        ),
        "generator_versions": {"numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
        "partitions": partitions,
    }
    manifest["manifest_id"] = _manifest_id(manifest)
    validate_split_manifest(manifest, data)
    return manifest


def split_indices(manifest: dict, data) -> dict[str, np.ndarray]:
    """Resolve persisted sample IDs to current row positions, after validation."""
    validate_split_manifest(manifest, data)
    lookup = {str(value): index for index, value in enumerate(data.sample_ids)}
    return {name: np.array([lookup[value] for value in manifest["partitions"][name]["sample_ids"]], dtype=int) for name in PARTITIONS}


def validate_split_manifest(manifest: dict, data) -> None:
    _validate_data(data)
    if manifest.get("schema_version") != 1 or manifest.get("manifest_id") != _manifest_id(manifest):
        raise ValueError("Split manifest schema or integrity hash is invalid.")
    if manifest.get("dataset_id") != data.dataset_id or manifest.get("dataset_fingerprint") != dataset_fingerprint(data):
        raise ValueError("Split manifest does not match the complete prepared dataset.")
    if type(manifest.get("split_seed")) is not int or manifest.get("split_seed") not in SPLIT_SEEDS or manifest.get("target_fractions") != FRACTIONS:
        raise ValueError("Manifest does not use the controlled split protocol.")
    if set(manifest.get("partitions", {})) != set(PARTITIONS):
        raise ValueError("Manifest must contain exactly train, validation and test.")
    lookup = {str(value): index for index, value in enumerate(data.sample_ids)}
    observed = set()
    entity_partition = {}
    for name in PARTITIONS:
        partition = manifest["partitions"][name]
        sample_ids = partition["sample_ids"]
        if not sample_ids or len(set(sample_ids)) != len(sample_ids) or observed.intersection(sample_ids):
            raise ValueError("Partition sample IDs are empty, duplicated or overlap.")
        if not set(sample_ids).issubset(lookup):
            raise ValueError("Partition contains unknown sample IDs.")
        selected = np.array([lookup[value] for value in sample_ids], dtype=int)
        counts = _counts(selected, data)
        if partition["row_count"] != len(selected) or partition["group_label_counts"] != counts or not all(counts.values()):
            raise ValueError("Partition row/stratum counts are invalid or a stratum is absent.")
        entities = set(np.asarray(data.entity_ids)[selected])
        if partition["entity_count"] != len(entities):
            raise ValueError("Partition entity count is invalid.")
        for entity in entities:
            if entity in entity_partition:
                raise ValueError("An entity crosses partition boundaries.")
            entity_partition[entity] = name
        observed.update(sample_ids)
    if observed != set(lookup):
        raise ValueError("Partitions do not cover every prepared sample exactly once.")


def save_split_manifest(manifest: dict, path: str | Path) -> None:
    """Write once. An identical existing manifest is accepted; changes fail."""
    path = Path(path)
    payload = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != payload:
            raise FileExistsError(f"Refusing to replace a different split manifest: {path}")
        return
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(payload)


def load_split_manifest(path: str | Path, data) -> dict:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_split_manifest(manifest, data)
    return manifest
