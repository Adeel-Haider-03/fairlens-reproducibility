"""Authenticate the single Adult RF final-rung timing task and reconstruct its published inputs."""
# Set the archived six-thread CPU policy before importing numerical libraries.
from scripts.run_legacy_pilot import ARCHIVE, GATES, GATES_HASH

from research.artifacts import canonical_hash, capture_provenance
from research.environment import environment_identity
from scripts.legacy_accounting import ARCHIVE_HASH, MANIFEST, MANIFEST_HASH, OPERATIONS
from scripts.legacy_favorable_labels import RUNG_PROTOCOL, RUNG_PROTOCOL_SHA256
from scripts.legacy_rung_protocol import resolve_rung
from scripts.run_measured_pilot import ROOT, read, sha


EVIDENCE = ROOT / "docs/phase2/legacy_onehot_2026-11-23.json"
EVIDENCE_HASH = "bb0ca6d11dd84c4aa89296ed0a279a8d4fba9504f948267b23b8238791cfcd5b"
FIXTURES = ROOT / "docs/phase2/legacy_onehot_fixtures_2026-11-23.json"
FIXTURES_HASH = "78a4c134298fe5fea123a27b666c15304505ba56837607855a2b845f57941753"
ROLES = {"split_seed": 2000, "training_seed": 1000, "adb_training_seed": 1000, "prediction_seed": 3000}
PILOT_SOURCES = ("scripts/legacy_onehot_pilot_inputs.py", "scripts/run_onehot_pilot.py",
                 "scripts/verify_onehot_pilot.py", "scripts/run_legacy_pilot.py",
                 "scripts/summarize_measured_pilot.py", "scripts/validate_full_recipes.py")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _pinned(path, expected):
    require(sha(path) == expected, f"Bound file checksum differs: {path}")
    return read(path)


def _target(nodes, tasks, cell):
    """Select the single reviewed L membership and its matching accounting entry."""
    member = "adult:42:RF:onehot"
    matching = [node for node in nodes if member in node["memberships"]]
    require(len(matching) == 1, "Missing or ambiguous Adult RF final rung")
    node = matching[0]
    spec = node["spec"]
    require((spec["dataset"], spec["family"], spec["legacy_seed"]) == ("adult", "RF", 42)
            and node["kind"] == "legacy_task" and node["memberships"] == [member]
            and node["experiments"] == ["L"] and node["dependencies"] == []
            and node["blocked_by"] and node["scientific_id"] is None and node["context"] is None,
            "Expected the registered planning-only Adult RF one-hot task")
    expected_flags = {"controlled_german_group": False, "favorable_labels": True, "joint_60_20_20_split": True,
                      "onehot": True, "separated_rng": True, "single_protected_and_truthful_labels": True,
                      "training_only_preprocessing": True}
    family = cell["families"]["RF"]
    require(spec["corrections"] == expected_flags and node["node_id"] == family["task_ids"]["onehot"]
            and family["seed_roles"] == ROLES, "Final correction flags, published task identity or seeds differ")
    matches = [task for task in tasks if task["node_id"] == node["node_id"]]
    require(len(matches) == 1, "Final task has no unique accounting entry")
    task = matches[0]
    require((task["dataset"], task["family"], task["legacy_seed"], task["kind"], task["rungs"]) ==
            ("adult", "RF", 42, "legacy_task", ["onehot"]) and task["operations"] == OPERATIONS["legacy_task"],
            "Different accounted workload for the final Adult RF task")
    return node


def inputs(archive, *, live=False):
    """Bind the named diagnostic; only an execution request runs live campaign reference and pilot gate checks."""
    require(sha(archive) == ARCHIVE_HASH, "Preserved legacy archive checksum differs")
    manifest = _pinned(MANIFEST, MANIFEST_HASH)
    ledger = _pinned(GATES, GATES_HASH)
    ref = ledger["evidence"]["legacy_accounting"]
    accounting = _pinned(GATES.parent / ref["path"], ref["sha256"])
    evidence = _pinned(EVIDENCE, EVIDENCE_HASH)
    fixtures = _pinned(FIXTURES, FIXTURES_HASH)
    protocol = _pinned(RUNG_PROTOCOL, RUNG_PROTOCOL_SHA256)
    require(evidence["kind"] == "track_l_onehot_preparation" and evidence["predictor_fit_calls"] == 0
            and evidence["archive_sha256"] == ARCHIVE_HASH and evidence["rung_protocol_sha256"] == RUNG_PROTOCOL_SHA256
            and evidence["manifest_sha256"] == MANIFEST_HASH and evidence["environment_id"] == manifest["environment_id"]
            and fixtures["preparation_evidence_sha256"] == EVIDENCE_HASH and fixtures["research_dataset_predictor_fits"] == 0,
            "Published final-rung preparation or fixture binding differs")
    # Verification also checks the current scientific sources and numerical runtime.
    # Only execution incurs the full 33,068-node manifest rebuild and pilot gates.
    require(capture_provenance() == manifest["provenance"] and environment_identity() == manifest["environment"],
            "Current scientific sources or reference runtime differ from the published graph")
    if live:
        from research.campaign import gate_blockers, verify_manifest
        verify_manifest(manifest)
        blockers = gate_blockers(manifest, GATES, mode="pilot")
        require(not blockers, f"Reference pilot gate checks failed: {blockers}")

    cell = evidence["datasets"]["adult"]["42"]
    node = _target(manifest["nodes"], accounting["workload"]["tasks"], cell)
    recipe = resolve_rung("adult", "RF", 42, "onehot")
    binding = {k: cell[k] for k in ("partition_id", "split_manifest_id", "split_seed")}
    reviewed = protocol["bindings"]["adult/42"]
    require({k: recipe[k] for k in ROLES} == ROLES and reviewed["onehot"] == reviewed["joint_60_20_20_split"] == binding,
            "One-hot task seed roles or controlled partition differ")
    splits = {(n["context"]["split_path"], n["context"]["split_file_sha256"], n["context"]["split_manifest_id"])
              for n in manifest["nodes"] if n["kind"] == "fit" and n["spec"]["dataset"] == "adult"
              and n["spec"]["split_seed"] == ROLES["split_seed"]}
    require(len(splits) == 1, "Missing or ambiguous campaign reference split")
    path, digest, split_id = splits.pop()
    require(split_id == cell["split_manifest_id"] and sha(ROOT / path) == digest == cell["split_file_sha256"],
            "Published one-hot split file differs from the reviewed campaign graph")
    expected_sources = evidence["source_files_sha256"]
    require(all(sha(ROOT / p) == h for p, h in expected_sources.items()), "Published one-hot source checksum differs")
    sources = {**manifest["provenance"]["code_and_config_sha256"], **expected_sources,
               **{p: sha(ROOT / p) for p in PILOT_SOURCES}}
    return {"purpose": "representative_pre_freeze_corrected_legacy_timing", "dataset": "adult", "family": "RF",
            "legacy_seed": 42, "rung": "onehot", "seed_roles": dict(ROLES), "threads": 6, "node_id": node["node_id"],
            "operations": dict(OPERATIONS["legacy_task"]), "archive_sha256": ARCHIVE_HASH,
            "manifest_sha256": MANIFEST_HASH, "manifest_id": manifest["manifest_id"], "ledger_sha256": GATES_HASH,
            "accounting_sha256": ref["sha256"], "rung_protocol_sha256": RUNG_PROTOCOL_SHA256,
            "environment_id": manifest["environment_id"], "provenance_id": manifest["provenance_id"],
            "onehot_evidence_sha256": EVIDENCE_HASH, "onehot_fixtures_sha256": FIXTURES_HASH,
            **binding, "split_path": path, "split_file_sha256": digest, "preparation_id": cell["preparation_id"],
            "previous_preparation_id": cell["previous_preparation_id"], "source_files_sha256": sources}


def _check_prepared(previous, prepared, binding, cell):
    from scripts.legacy_compatibility import _array_hash
    from scripts.legacy_partition_accounting import _row_digest
    meta = prepared.metadata
    require(previous.prepared_id == binding["previous_preparation_id"] == cell["previous_preparation_id"]
            and prepared.prepared_id == binding["preparation_id"] == cell["preparation_id"] == canonical_hash(meta)
            and meta["previous_preparation_id"] == previous.prepared_id and meta["rng_seeds"] == ROLES
            and set(prepared.parts) == set(cell["partitions"]) == {"train", "validation", "test"}
            and all(meta[k] == cell[k] for k in ("partition_id", "split_manifest_id", "split_seed", "fit_state_id", "adb_boundary_id")),
            "Reconstructed one-hot preparation differs from the immutable Adult split evidence")
    for name, part in prepared.parts.items():
        saved = cell["partitions"][name]
        require(list(part.x.shape) == saved["matrix_shape"] and _row_digest(part.rows) == saved["ordinals_sha256"]
                and {"x": _array_hash(part.x), "scaled": _array_hash(part.scaled)} == saved["matrix_sha256"]
                and _array_hash(part.a.astype(float)) == saved["protected_metadata_sha256"]
                and _array_hash(part.y.astype(float)) == saved["labels_sha256"],
                f"Published {name} rows, predictors or targets differ")


def prepare(archive, binding):
    """Construct the predecessor and exact target used by both fitting and independent replay."""
    from research.data import load_dataset, load_spec
    from scripts import legacy_german_group as german
    from scripts import legacy_joint_split as joint
    from scripts import legacy_onehot as final

    cell = _pinned(EVIDENCE, EVIDENCE_HASH)["datasets"]["adult"]["42"]
    require((binding["dataset"], binding["family"], binding["legacy_seed"], binding["rung"]) == ("adult", "RF", 42, "onehot")
            and binding["node_id"] == cell["families"]["RF"]["task_ids"]["onehot"] and binding["seed_roles"] == ROLES
            and all(binding[k] == cell[k] for k in ("partition_id", "split_manifest_id", "split_seed", "split_file_sha256")),
            "Expected the registered final Adult RF request")
    split = _pinned(ROOT / binding["split_path"], cell["split_file_sha256"])
    data, spec = load_dataset("adult"), load_spec("adult")
    historical_group = german.prepare_german_group(archive, "adult", 42)
    previous = joint.apply_joint_split(historical_group, data, spec, split)
    del historical_group
    prepared = final.apply_onehot(previous, data, spec, split)
    _check_prepared(previous, prepared, binding, cell)
    return previous, data, spec, split, prepared
