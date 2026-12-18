"""Track L's favorable-outcome rung with the original ordered partitions and group definition."""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import os

import numpy as np

from research.artifacts import canonical_hash, capture_provenance
from research.data import load_dataset, load_spec
from research.prepare_data import historical_csv_bytes
from scripts import legacy_compatibility as legacy
from scripts.legacy_rung_protocol import partition_record, resolve_rung
from scripts.run_measured_pilot import ROOT, sha


RUNG = "favorable_labels"
RUNG_PROTOCOL = ROOT / "docs/phase2/legacy_rung_protocol_2026-11-23.json"
RUNG_PROTOCOL_SHA256 = "9ec97d07ca2a80d47eb7d2993cee92de282ea47d88ab686e834fd3a5dc23ad10"
ADAPTER_SOURCES = (
    "scripts/legacy_favorable_labels.py", "scripts/legacy_compatibility.py", "scripts/legacy_rung_protocol.py",
    "scripts/legacy_partition_accounting.py", "scripts/legacy_accounting.py", "scripts/run_measured_pilot.py",
    "scripts/resource_monitor.py", "research/data.py", "research/prepare_data.py",
)


@dataclass
class PreparedFavorable(legacy.Prepared):
    legacy_labels: dict[str, np.ndarray]
    source_labels: dict[str, np.ndarray]


def prepare_favorable_labels(archive_path, dataset, legacy_seed):
    """Use source-verified favorable outcomes and retain both historical forms of the target."""
    historical = legacy.prepare_historical(archive_path, dataset, legacy_seed)
    raw_hash = historical.metadata["data_sha256"]
    spec = load_spec(dataset)
    # Reconstruct the historical CSV from the pinned upstream files, including
    # the German source-credit translation, before trusting shared row ordinals.
    reconstructed = hashlib.sha256(historical_csv_bytes(spec)).hexdigest()
    if spec["raw_sha256"] != raw_hash or reconstructed != raw_hash:
        raise ValueError("Verified public sources must reconstruct the archived CSV")
    canonical = load_dataset(dataset)
    if sha(RUNG_PROTOCOL) != RUNG_PROTOCOL_SHA256:
        raise ValueError("Track L rung protocol digest differs")
    protocol = json.loads(RUNG_PROTOCOL.read_bytes())
    binding = protocol["bindings"][f"{dataset}/{legacy_seed}"]
    expected_rows = np.array([f"{dataset}:{raw_hash[:12]}:{i:06d}" for i in range(spec["expected_rows"])])
    if not np.array_equal(canonical.sample_ids, expected_rows):
        raise ValueError("Canonical outcome rows differ from archived source ordinals")
    if binding["historical"]["partition_id"] != historical.metadata["partition_id"]:
        raise ValueError("Historical partition differs from its reviewed rung identity")
    # The historical y and group arrays are already in their split order.
    # Compute the new identity in raw CSV order without repartitioning.
    raw_group = np.empty(len(expected_rows), dtype=int)
    raw_legacy_y = np.empty_like(raw_group)
    indices = {k: v.rows for k, v in historical.parts.items()}
    for part in historical.parts.values():
        raw_group[part.rows], raw_legacy_y[part.rows] = part.a, part.y
    if dataset != "german" and not np.array_equal(raw_group, canonical.groups):
        raise ValueError("Unexpected protected-group change on the favorable outcome rung")
    transition = "unchanged" if dataset == "adult" else "complemented"
    expected_y = raw_legacy_y if dataset == "adult" else 1 - raw_legacy_y
    if not np.array_equal(canonical.labels, expected_y):
        raise ValueError("Verified favorable mapping differs from the archived label transition")
    record = partition_record(raw_hash, indices, canonical.labels, raw_group)
    bound = binding[RUNG]
    if (record != protocol["partitions"].get(bound["partition_id"]) or bound["split_seed"] != legacy_seed
            or bound["split_manifest_id"] is not None):
        raise ValueError("Favorable labels or retained historical partition do not match the reviewed binding")
    source_values = np.asarray(canonical.metadata["original_labels"], dtype=str)
    if not np.array_equal(np.isin(source_values, spec["target"]["favorable_values"]), canonical.labels):
        raise ValueError("Local source labels do not reconstruct the favorable outcome")
    parts = {k: replace(part, y=canonical.labels[part.rows].copy()) for k, part in historical.parts.items()}
    metadata = {**historical.metadata, "rung": RUNG, "historical_partition_id": historical.metadata["partition_id"],
                "historical_preparation_id": canonical_hash(historical.metadata), "partition_id": record["partition_id"],
                "target_mapping": spec["target"], "favorable_value": spec["target"]["favorable_values"][0],
                "spec_sha256": sha(ROOT / "research/configs/datasets" / f"{dataset}.yaml"),
                "source_sha256": canonical.metadata["source_sha256"], "source_reconstructed_sha256": reconstructed,
                "label_transition": transition, "rung_protocol_sha256": RUNG_PROTOCOL_SHA256}
    return PreparedFavorable(parts, metadata, historical.adb_script,
                             {k: v.y.copy() for k, v in historical.parts.items()},
                             {k: source_values[ix] for k, ix in indices.items()})


def run_favorable_labels(prepared, family):
    """Execute baseline, RW, ADB, raw CEO and the historical guard on corrected labels."""
    if not isinstance(prepared, PreparedFavorable) or prepared.metadata.get("rung") != RUNG:
        raise ValueError("Expected a prepared favorable-outcome rung")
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
