"""Verified dataset boundaries, without fitted preprocessing or model training.

Specs are JSON documents saved with .yaml extensions (the JSON subset of YAML
1.2). Reading them needs no YAML dependency and preserves an unambiguous schema.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_IDS = ("adult", "compas", "german", "taiwan")


@dataclass
class DatasetData:
    dataset_id: str
    frame: pd.DataFrame
    labels: np.ndarray
    groups: np.ndarray
    sample_ids: np.ndarray
    entity_ids: np.ndarray
    metadata: dict[str, Any]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_spec(dataset_id: str, root: Path = PROJECT_ROOT) -> dict[str, Any]:
    if dataset_id not in DATASET_IDS:
        raise ValueError(f"Unknown dataset {dataset_id!r}; choose from {DATASET_IDS}")
    path = Path(root) / "research/configs/datasets" / f"{dataset_id}.yaml"
    spec = json.loads(path.read_text(encoding="utf-8"))
    features = spec["feature_columns"]
    typed = spec["numeric_features"] + spec["categorical_features"]
    if len(features) != len(set(features)) or sorted(features) != sorted(typed):
        raise ValueError(f"{dataset_id}: each predictor must have exactly one declared type")
    forbidden = set(spec["protected_source_columns"]) | {spec["target"]["column"]}
    if forbidden.intersection(features):
        raise ValueError(f"{dataset_id}: target/protected source column in predictor list")
    return spec


def read_raw(spec: dict[str, Any], root: Path = PROJECT_ROOT) -> pd.DataFrame:
    path = Path(root) / "data/raw" / spec["raw_file"]
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run python -m research.prepare_data --download --reconstruct")
    actual = sha256_file(path)
    if actual != spec["raw_sha256"]:
        raise ValueError(f"{spec['dataset_id']}: raw SHA-256 mismatch: {actual}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if list(frame.columns) != spec["expected_columns"]:
        raise ValueError(f"{spec['dataset_id']}: raw schema/order differs from specification")
    if len(frame) != spec["expected_rows"]:
        raise ValueError(f"{spec['dataset_id']}: expected {spec['expected_rows']} source rows, got {len(frame)}")
    return frame


def normalize_strings(frame: pd.DataFrame, missing_tokens: list[str]) -> pd.DataFrame:
    result = frame.copy()
    for col in result.columns:
        result[col] = result[col].astype("string").str.strip()
        result[col] = result[col].mask(result[col].isin(missing_tokens), pd.NA)
    return result


def read_source_file(spec: dict[str, Any], name: str, root: Path) -> Path:
    entry = next((item for item in spec["source_files"] if item["file"] == name), None)
    if entry is None:
        raise ValueError(f"{spec['dataset_id']}: no pinned source entry for {name}")
    path = Path(root) / "data/sources" / name
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run python -m research.prepare_data --download")
    if sha256_file(path) != entry["sha256"]:
        raise ValueError(f"{spec['dataset_id']}: source SHA-256 mismatch for {name}")
    return path


def read_german_source(spec: dict[str, Any], root: Path = PROJECT_ROOT) -> pd.DataFrame:
    features = spec["feature_columns"]
    columns = features[:12] + ["age"] + features[12:] + ["source_credit"]
    path = read_source_file(spec, "german.data", root)
    return pd.read_csv(path, sep=r"\s+", names=columns, dtype=str, keep_default_na=False)


def verify_german_alignment(raw: pd.DataFrame, source: pd.DataFrame,
                            spec: dict[str, Any]) -> dict[str, Any]:
    """Require all 19 observed feature values in every source row to agree."""
    features = spec["feature_columns"]
    if len(raw) != len(source) or not raw[features].reset_index(drop=True).equals(
            source[features].reset_index(drop=True)):
        raise ValueError("german: source-to-local alignment failed on the 19 cached features")
    if source[features].duplicated().any():
        raise ValueError("german: non-unique source feature tuples make age recovery ambiguous")
    mapped = source["source_credit"].map({"1": "0", "2": "1"})
    if mapped.isna().any() or not mapped.equals(raw["credit_risk"].reset_index(drop=True)):
        raise ValueError("german: source-to-local label mapping failed")
    ages = pd.to_numeric(source["age"], errors="raise")
    legacy = (ages >= 25).astype(int)
    if not np.array_equal(legacy.to_numpy(), raw["age_binary"].astype(int).to_numpy()):
        raise ValueError("german: legacy grouping is not source age >= 25")
    controlled = (ages > 25).astype(int)
    return {"status": "verified", "aligned_rows": len(raw), "aligned_feature_count": len(features),
            "unique_feature_tuples": len(source[features].drop_duplicates()),
            "label_mapping": {"source_1_good": "local_0", "source_2_bad": "local_1"},
            "legacy_reference_rule": "age >= 25", "controlled_reference_rule": "age > 25",
            "legacy_reference_count": int(legacy.sum()),
            "controlled_reference_count": int(controlled.sum()),
            "changed_group_rows": int((legacy != controlled).sum())}


def prepare_frame(dataset_id: str, raw: pd.DataFrame, spec: dict[str, Any], *,
                  source: pd.DataFrame | None = None) -> DatasetData:
    """Pure preparation boundary, usable with fixtures; no imputation or fitting.

    Missing target/group rows are dropped and identified. Unknown nonmissing
    values fail instead of silently changing the task. Public load_dataset also
    enforces pinned bytes, row counts and schemas before calling this boundary.
    """
    raw = raw.reset_index(drop=True)
    if source is not None:
        source = source.reset_index(drop=True)
    clean = normalize_strings(raw, spec["missing_tokens"])
    target = spec["target"]["column"]
    protected = spec["protected"]["column"]
    for column, allowed in [(target, spec["target"]["allowed_values"]),
                            (protected, spec["protected"]["allowed_values"])]:
        unknown = sorted(set(clean[column].dropna()) - set(allowed))
        if unknown:
            raise ValueError(f"{dataset_id}: unknown values in {column}: {unknown}")
    keep = clean[target].notna() & clean[protected].notna()
    sample_ids_all = np.asarray([f"{dataset_id}:{spec['raw_sha256'][:12]}:{i:06d}"
                                 for i in range(len(raw))], dtype=str)
    alignment = None
    if dataset_id == "german":
        if source is None:
            raise ValueError("german: original source ages are required; age_binary is insufficient")
        alignment = verify_german_alignment(raw.loc[keep].reset_index(drop=True),
                                            source.loc[keep].reset_index(drop=True), spec)
        group_values = pd.to_numeric(source["age"], errors="raise")
        groups_all = (group_values > 25).astype(int)
    else:
        group_values = clean[protected]
        groups_all = group_values.isin(spec["protected"]["reference_values"]).astype(int)
    labels = clean.loc[keep, target].isin(spec["target"]["favorable_values"]).to_numpy(dtype=int)
    groups = groups_all.loc[keep].to_numpy(dtype=int)
    frame = clean.loc[keep, spec["feature_columns"]].copy().reset_index(drop=True)
    for column in spec["numeric_features"]:
        numeric = pd.to_numeric(frame[column], errors="raise").astype(float)
        if np.isinf(numeric.to_numpy()).any():
            raise ValueError(f"{dataset_id}: infinite predictor in {column}")
        frame[column] = numeric
    for column in spec["categorical_features"]:
        # sklearn uses np.nan for missingness; keep categories as strings.
        frame[column] = frame[column].astype(object).where(frame[column].notna(), np.nan)
    sample_ids = sample_ids_all[keep.to_numpy()]
    if dataset_id == "adult":
        record_keys = [json.dumps([None if pd.isna(v) else str(v) for v in row],
                                 ensure_ascii=False, separators=(",", ":"))
                       for row in clean.loc[keep].itertuples(index=False, name=None)]
        entity_ids = np.asarray([f"adult:record:{hashlib.sha256(key.encode()).hexdigest()}"
                                 for key in record_keys], dtype=str)
    elif dataset_id in ("compas", "taiwan"):
        id_column = "id" if dataset_id == "compas" else "ID"
        if clean.loc[keep, id_column].isna().any():
            raise ValueError(f"{dataset_id}: missing source identity")
        entity_ids = np.asarray([f"{dataset_id}:id:{value}" for value in clean.loc[keep, id_column]], dtype=str)
    else:
        entity_ids = sample_ids.copy()
    metadata = {"schema_version": 1, "raw_sha256": spec["raw_sha256"],
                "data_sha256": spec["raw_sha256"],
                "spec_sha256": hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest(),
                "source_sha256": {item["file"]: item["sha256"] for item in spec["source_files"]},
                "numeric_features": spec["numeric_features"],
                "categorical_features": spec["categorical_features"],
                "protected_source_columns": spec["protected_source_columns"],
                "target_column": target, "protected_column": protected,
                "favorable_meaning": spec["target"]["favorable_meaning"],
                "reference_meaning": spec["protected"]["reference_meaning"],
                "source_rows": len(raw), "retained_rows": int(keep.sum()),
                "dropped_missing_label_or_group": sample_ids_all[~keep.to_numpy()].tolist(),
                "original_labels": clean.loc[keep, target].tolist(),
                "original_groups": clean.loc[keep, protected].tolist(),
                "entity_policy": spec["entity_policy"],
                "duplicate_record_rows": int(len(entity_ids) - len(set(entity_ids))),
                "missing_predictor_counts": {col: int(frame[col].isna().sum()) for col in frame},
                "group_label_counts": {f"a{a}_y{y}": int(((groups == a) & (labels == y)).sum())
                                       for a in (0, 1) for y in (0, 1)}}
    if alignment is not None:
        metadata["german_alignment"] = alignment
        metadata["source_ages"] = group_values.loc[keep].astype(int).tolist()
    if dataset_id == "taiwan":
        metadata["coincident_non_id_rows_not_merged"] = int(clean.drop(columns="ID").duplicated().sum())
    return DatasetData(dataset_id, frame, labels, groups, sample_ids, entity_ids, metadata)


def load_dataset(dataset_id: str, root: Path = PROJECT_ROOT) -> DatasetData:
    root = Path(root)
    spec = load_spec(dataset_id, root)
    raw = read_raw(spec, root)
    source = read_german_source(spec, root) if dataset_id == "german" else None
    return prepare_frame(dataset_id, raw, spec, source=source)
