"""Bind the final Adult TabNet timing task to the same reference inputs as the measured RF task."""
from importlib.metadata import version

from scripts import legacy_onehot_pilot_inputs as rf
from research.artifacts import canonical_hash
from scripts.legacy_rung_protocol import resolve_rung
from scripts.run_measured_pilot import ROOT, read, sha


ARCHIVE = rf.ARCHIVE
RF_REPORT = ROOT / "docs/phase2/legacy_onehot_adult_rf_timing_2026-11-26.json"
RF_REPORT_SHA256 = "9947207eb3f12d01270ed774392c73b87511ece8f8ae7d47da646f9defd204fe"
PILOT_SOURCES = ("scripts/legacy_tabnet_pilot_inputs.py", "scripts/run_tabnet_pilot.py",
                 "scripts/verify_tabnet_pilot.py", "scripts/pilot_tree_memory.py")
FAMILY_SOURCE = "scripts/legacy_separated_rng.py"


def _family_recipe(seed, source_hash):
    """Describe the explicit arguments of the archived, separated-seed TabNet helper."""
    return {"classifier": "pytorch_tabnet.tab_model.TabNetClassifier", "input_dtype": "float32",
            "constructor": {"seed": seed, "verbose": 0, "n_d": 16, "n_a": 16, "n_steps": 3,
                            "optimizer_fn": "torch.optim.Adam", "optimizer_params": {"lr": 0.02}},
            "fit": {"max_epochs": 50, "patience": 10, "batch_size": 1024, "virtual_batch_size": 128},
            "baseline_weights": 0, "reweighing_weights": "AIF360 training instance weights",
            "reweighing_role": "weighted_sampling", "helper": "scripts.legacy_separated_rng._family_predictions",
            "helper_sha256": source_hash, "libraries": {name: version(name) for name in ("pytorch-tabnet", "torch")}}


def _target(nodes, tasks, cell, rf_id):
    """Authenticate the distinct TabNet task and the shared cumulative corrections on the paired RF task."""
    member = "adult:42:TabNet:onehot"
    matching = [n for n in nodes if member in n["memberships"]]
    paired = [n for n in nodes if n["node_id"] == rf_id]
    rf.require(len(matching) == len(paired) == 1, "Missing or ambiguous Adult TabNet task or matched RF task")
    node, reference = matching[0], paired[0]
    family = cell["families"]["TabNet"]
    rf.require((reference["spec"]["dataset"], reference["spec"]["family"], reference["spec"]["legacy_seed"]) == ("adult", "RF", 42)
               and reference["memberships"] == ["adult:42:RF:onehot"] and node["memberships"] == [member]
               and node["kind"] == "legacy_task" and node["experiments"] == ["L"] and node["dependencies"] == []
               and node["scientific_id"] is None and node["context"] is None and node["blocked_by"]
               and node["spec"] == {**reference["spec"], "family": "TabNet"}
               and node["node_id"] == family["task_ids"]["onehot"] and node["node_id"] != rf_id,
               "TabNet identity differs from the published final Adult task and matched correction settings")
    matches = [t for t in tasks if t["node_id"] == node["node_id"]]
    rf.require(len(matches) == 1, "Missing or ambiguous accounting entry for the final Adult TabNet task")
    task = matches[0]
    rf.require((task["dataset"], task["family"], task["legacy_seed"], task["kind"], task["rungs"]) ==
               ("adult", "TabNet", 42, "legacy_task", ["onehot"]) and task["operations"] == rf.OPERATIONS["legacy_task"],
               "Different accounted workload for the registered Adult TabNet task")
    resolved = resolve_rung("adult", "TabNet", 42, "onehot")
    rf.require({k: resolved[k] for k in rf.ROLES} == rf.ROLES == family["seed_roles"],
               "Published TabNet seed roles differ from the separated recipe")
    return node["node_id"]


def inputs(archive, *, live=False):
    """Recheck the RF pilot's published context, then bind TabNet's registered node, versioned recipe and runner."""
    reference = rf._pinned(RF_REPORT, RF_REPORT_SHA256)
    shared = rf.inputs(archive, live=live)
    rf.require(shared == reference["binding"], "Matched data, source files or pilot context differ from the measured RF task")
    cell = rf._pinned(rf.EVIDENCE, rf.EVIDENCE_HASH)["datasets"]["adult"]["42"]
    manifest = rf._pinned(rf.MANIFEST, rf.MANIFEST_HASH)
    ref = read(rf.GATES)["evidence"]["legacy_accounting"]
    tasks = rf._pinned(rf.GATES.parent / ref["path"], shared["accounting_sha256"])["workload"]["tasks"]
    node_id = _target(manifest["nodes"], tasks, cell, shared["node_id"])
    sources = {**shared["source_files_sha256"], **{p: sha(ROOT / p) for p in PILOT_SOURCES}}
    recipe = _family_recipe(shared["seed_roles"]["training_seed"], sources[FAMILY_SOURCE])
    rf.require(all(v == manifest["environment"]["packages"][name] for name, v in recipe["libraries"].items()),
               "TabNet or Torch version differs from the reference environment")
    return {**shared, "family": "TabNet", "node_id": node_id, "source_files_sha256": sources,
            "matched_rf_report_sha256": RF_REPORT_SHA256, "family_recipe": recipe, "family_recipe_id": canonical_hash(recipe)}


def prepare(archive, binding):
    """Rebuild the shared one-hot inputs while retaining this request's own family and node identity."""
    from research.data import load_dataset, load_spec
    from scripts import legacy_german_group as group
    from scripts import legacy_joint_split as joint
    from scripts import legacy_onehot as final

    evidence = rf._pinned(rf.EVIDENCE, rf.EVIDENCE_HASH)
    cell = evidence["datasets"]["adult"]["42"]
    rf.require((binding["dataset"], binding["family"], binding["legacy_seed"], binding["rung"]) == ("adult", "TabNet", 42, "onehot")
               and binding["node_id"] == cell["families"]["TabNet"]["task_ids"]["onehot"] and binding["seed_roles"] == rf.ROLES
               and all(binding[k] == cell[k] for k in ("partition_id", "split_manifest_id", "split_seed", "split_file_sha256")),
               "Expected the registered final Adult TabNet request")
    recipe = _family_recipe(rf.ROLES["training_seed"], evidence["source_files_sha256"][FAMILY_SOURCE])
    rf.require(binding["family_recipe"] == recipe and binding["family_recipe_id"] == canonical_hash(recipe),
               "TabNet request has a different constructor, fit or sampling recipe")
    split = rf._pinned(ROOT / binding["split_path"], cell["split_file_sha256"])
    data, spec = load_dataset("adult"), load_spec("adult")
    before_split = group.prepare_german_group(archive, "adult", 42)
    previous = joint.apply_joint_split(before_split, data, spec, split)
    del before_split
    prepared = final.apply_onehot(previous, data, spec, split)
    rf._check_prepared(previous, prepared, binding, cell)
    return previous, data, spec, split, prepared
