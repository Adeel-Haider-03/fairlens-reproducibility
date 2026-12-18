"""Independently replay the explicit favorable-label Track L correction."""
import os

import numpy as np

from research.artifacts import canonical_hash, capture_provenance
from scripts.legacy_favorable_labels import ADAPTER_SOURCES
from scripts.legacy_pilot_audit import PARTITIONS, _counts, _require, audit_outputs
from scripts.legacy_rung_protocol import partition_record, resolve_rung
from scripts.run_measured_pilot import ROOT, sha


RUNG = "favorable_labels"


def audit_favorable_outputs(metadata, arrays, accounting_partition, rung_protocol, *, legacy_vectors,
                           canonical_data, spec, spec_sha256, protocol_sha256, historical_preparation):
    """Return private prediction metrics and masked evidence for this correction alone.

    Callers authenticate the protocol and specification file bytes and independently
    load the prepared dataset, archived (y, A) vectors and historical preparation.
    Both source vectors are in archived CSV order, before either label mapping.
    """
    dataset, seed, family = metadata["dataset"], metadata["legacy_seed"], metadata["family"]
    recipe = resolve_rung(dataset, family, seed, RUNG)
    prep = metadata["preparation"]
    _require(metadata["branch"] == metadata["rung"] == prep["rung"] == RUNG, "Wrong correction rung")
    sources = {path: sha(ROOT / path) for path in ADAPTER_SOURCES}
    runtime = {"rung": RUNG, "sources": sources, "reference": capture_provenance(),
               "LOKY_MAX_CPU_COUNT": os.environ.get("LOKY_MAX_CPU_COUNT")}
    _require(metadata["source_files_sha256"] == sources and metadata["implementation_id"] == canonical_hash(runtime)
             and metadata["seed_roles"] == recipe, "Favorable implementation or seed roles differ")
    _require(dataset == spec["dataset_id"] == canonical_data.dataset_id == prep["dataset"] and
             seed == accounting_partition["legacy_seed"] == prep["legacy_seed"],
             "Different dataset or seed for favorable-label audit")
    _require(rung_protocol["report_id"] == canonical_hash({k: v for k, v in rung_protocol.items() if k != "report_id"})
             and prep["rung_protocol_sha256"] == protocol_sha256,
             "Favorable rung protocol identity differs")
    _require(canonical_hash(historical_preparation) == prep["historical_preparation_id"] and
             all(prep[k] == v for k, v in historical_preparation.items() if k not in ("partition_id", "favorable_value")),
             "Historical configuration or fitted preprocessing differs")
    target = spec["target"]
    upstream_hashes = {item["file"]: item["sha256"] for item in spec["source_files"]}
    raw_hash = spec["raw_sha256"]
    _require(prep["spec_sha256"] == spec_sha256 and prep["target_mapping"] == target and
             prep["target_column"] == target["column"] and len(target["favorable_values"]) == 1 and
             prep["favorable_value"] == target["favorable_values"][0],
             "Favorable target mapping or dataset specification differs")
    _require(prep["data_sha256"] == prep["source_reconstructed_sha256"] == canonical_data.metadata["raw_sha256"] == raw_hash
             and prep["source_sha256"] == canonical_data.metadata["source_sha256"] == upstream_hashes,
             "Canonical dataset and reconstructed source hashes differ")

    n = sum(accounting_partition["partition_rows"].values())
    ids = [f"{dataset}:{raw_hash[:12]}:{i:06d}" for i in range(n)]
    _require(n == spec["expected_rows"] and np.array_equal(canonical_data.sample_ids, ids),
             "Canonical rows differ from archived CSV order")
    y = np.asarray(canonical_data.labels)
    legacy_y, legacy_a = map(np.asarray, legacy_vectors)
    source = np.asarray(canonical_data.metadata["original_labels"])
    for values in (y, legacy_y, legacy_a):
        _require(values.shape == (n,) and values.dtype.kind in "biuf" and np.isin(values, [0, 1]).all(),
                 "Invalid canonical or archived binary source vectors")
    _require(source.shape == (n,) and source.dtype.kind == "U" and np.isin(source, target["allowed_values"]).all()
             and np.array_equal(y, np.isin(source, target["favorable_values"])),
             "Favorable outcomes disagree with the canonical source target")
    changed = dataset != "adult"
    _require(np.array_equal(y, 1 - legacy_y if changed else legacy_y)
             and prep["label_transition"] == ("complemented" if changed else "unchanged"),
             "Unexpected transition from the archived outcome")
    if dataset != "german":
        _require(np.array_equal(canonical_data.groups, legacy_a), "Protected group differs from the archived definition")

    splits = {p: np.asarray(arrays[f"{p}_ordinals"]) for p in PARTITIONS}
    historical = partition_record(raw_hash, splits, legacy_y, legacy_a)
    favorable = partition_record(raw_hash, splits, y, legacy_a)
    _require(historical["partition_ordinals_sha256"] == accounting_partition["partition_ordinals_sha256"]
             and _counts(legacy_y[splits["train"]]) == accounting_partition["train_label_counts"],
             "Historical partition order or target counts differ from accounting")
    bindings = rung_protocol["bindings"][f"{dataset}/{seed}"]
    for rung, record in (("historical", historical), (RUNG, favorable)):
        pid = record["partition_id"]
        _require(bindings[rung] == {"partition_id": pid, "split_seed": seed, "split_manifest_id": None}
                 and rung_protocol["partitions"].get(pid) == record,
                 f"{rung} partition differs from the bound rung protocol")
    _require(prep["historical_partition_id"] == historical_preparation["partition_id"] == historical["partition_id"]
             and prep["partition_id"] == favorable["partition_id"], "Historical or favorable preparation partition differs")
    auxiliary = set()
    for part, rows in splits.items():
        ly, sl = f"{part}_legacy_y", f"{part}_source_label"
        auxiliary.update((ly, sl))
        _require(np.asarray(arrays[ly]).dtype.kind in "biuf" and np.asarray(arrays[sl]).dtype.kind == "U" and
                 np.array_equal(arrays[ly], legacy_y[rows]) and np.array_equal(arrays[sl], source[rows]),
                 f"{part} original outcome arrays differ from their archived source rows")

    stages = metadata["stages"]
    for name in ("baseline", "reweighing", "adb", "historical_guard"):
        _require(stages[name]["identity"]["rung"] == RUNG, f"{name} identity omits the favorable-label correction")
    _require(stages["reweighing"]["identity"]["training_seed"] == recipe["training_seed"] and
             stages["adb"]["identity"]["training_seed"] == recipe["adb_training_seed"],
             "Historical RNG settings changed before the separated-RNG rung")

    # The seven model/candidate/guard stages have the historical contract.
    # Use that existing audit on the corrected labels after authenticating the
    # actual branch and IDs above. No saved metadata or arrays are rewritten.
    projected = {key: arrays[key] for key in arrays if key not in auxiliary}
    account = {**accounting_partition, "train_label_counts": _counts(y[splits["train"]])}
    metrics, audit = audit_outputs({**metadata, "branch": "historical"}, projected, account, "historical",
                                   source_vectors=(y, legacy_a))
    return metrics, {**audit, "rung": RUNG, "partition_id": favorable["partition_id"],
                     "historical_partition_id": historical["partition_id"], "label_transition": prep["label_transition"]}
