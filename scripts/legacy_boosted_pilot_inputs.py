"""Authenticate the two remaining final-rung Adult timing tasks on the published RF and TabNet inputs."""
from importlib.metadata import version
import os

from scripts import legacy_tabnet_pilot_inputs as tabnet
from research.artifacts import canonical_hash
from scripts.legacy_rung_protocol import resolve_rung
from scripts.run_measured_pilot import ROOT, read, sha


rf = tabnet.rf
ARCHIVE = rf.ARCHIVE
FAMILIES = ("XGBoost", "LightGBM")
TABNET_REPORT = ROOT / "docs/phase2/legacy_onehot_adult_tabnet_timing_2026-11-27.json"
TABNET_REPORT_SHA256 = "366f17c955163e31af746232df79b46adc86b42bfc8f7105f843cd5d0c4f34d2"
PILOT_SOURCES = ("scripts/legacy_boosted_pilot_inputs.py", "scripts/run_boosted_pilot.py",
                 "scripts/verify_boosted_pilot.py", "scripts/pilot_tree_memory.py")
SCIENTIFIC_HELPERS = ("scripts/legacy_separated_rng.py", "scripts/legacy_compatibility.py")


def _family_recipe(family, seed, sources):
    rf.require(family in FAMILIES, "Select the registered XGBoost or LightGBM pilot")
    if family == "XGBoost":
        name, package = "xgboost.XGBClassifier", "xgboost"
        constructor = {"n_estimators": 100, "random_state": seed, "eval_metric": "logloss", "verbosity": 0}
    else:
        name, package = "lightgbm.LGBMClassifier", "lightgbm"
        constructor = {"n_estimators": 100, "random_state": seed, "verbose": -1}
    return {"classifier": name, "constructor": constructor, "input_dtype": "float64", "baseline_weights": None,
            "reweighing_weights": "AIF360 training instance weights", "reweighing_role": "sample_weight",
            "constructor_n_jobs": "omitted", "libraries": {package: version(package)},
            "helper_sources_sha256": {p: sources[p] for p in SCIENTIFIC_HELPERS}}


def _thread_settings(family, recipe):
    """Read the estimator's actual default and the library-specific thread configuration without fitting."""
    omp, loky = (os.environ.get(k) for k in ("OMP_NUM_THREADS", "LOKY_MAX_CPU_COUNT"))
    rf.require((omp, loky) == ("6", "6"), "Expected the six-thread reference environment")
    if family == "XGBoost":
        from xgboost import XGBClassifier, get_config
        estimator = XGBClassifier(**recipe["constructor"])
        nthread = get_config()["nthread"]
        rf.require(nthread == 0, "XGBoost has a nondefault global nthread override")
        native = {"xgboost_global_nthread": nthread}
    else:
        from lightgbm import LGBMClassifier
        estimator = LGBMClassifier(**recipe["constructor"])
        num_threads = estimator._process_n_jobs(estimator.n_jobs)
        rf.require(num_threads == 6, "LightGBM resolved a different fit thread count")
        native = {"lightgbm_resolved_num_threads": num_threads}
    n_jobs = estimator.get_params()["n_jobs"]
    rf.require(n_jobs is None, "The archived classifier's n_jobs default differs")
    return {"omp_num_threads": int(omp), "loky_max_cpu_count": int(loky), "estimator_n_jobs": n_jobs, **native}


def _target(nodes, tasks, cell, family, rf_id):
    rf.require(family in FAMILIES, "Unregistered boosted pilot family")
    member = f"adult:42:{family}:onehot"
    targets = [n for n in nodes if member in n["memberships"]]
    paired = [n for n in nodes if n["node_id"] == rf_id]
    rf.require(len(targets) == len(paired) == 1, "Missing or ambiguous matched Adult task")
    node, old = targets[0], paired[0]
    published = cell["families"][family]
    rf.require(old["memberships"] == ["adult:42:RF:onehot"]
               and (old["spec"]["dataset"], old["spec"]["family"], old["spec"]["legacy_seed"]) == ("adult", "RF", 42)
               and node["spec"] == {**old["spec"], "family": family} and node["memberships"] == [member]
               and node["kind"] == "legacy_task" and node["experiments"] == ["L"] and node["dependencies"] == []
               and node["blocked_by"] and node["scientific_id"] is None and node["context"] is None
               and node["node_id"] == published["task_ids"]["onehot"]
               and len({f["task_ids"]["onehot"] for f in cell["families"].values()}) == len(cell["families"]),
               f"{family} does not match its distinct published final Adult task")
    records = [t for t in tasks if t["node_id"] == node["node_id"]]
    rf.require(len(records) == 1, "Ambiguous or missing resource accounting for the selected task")
    task = records[0]
    rf.require((task["dataset"], task["family"], task["legacy_seed"], task["kind"], task["rungs"]) ==
               ("adult", family, 42, "legacy_task", ["onehot"]) and task["operations"] == rf.OPERATIONS["legacy_task"],
               "Selected boosted task differs from the accounted three-predictor workload")
    recipe = resolve_rung("adult", family, 42, "onehot")
    rf.require({k: recipe[k] for k in rf.ROLES} == published["seed_roles"] == rf.ROLES,
               f"{family} seed assignments differ from the published matched task")
    return node["node_id"]


def inputs(archive, family, *, live=False):
    """Bind one named family. Only execution invokes the live reference rebuild and pilot gates."""
    rf.require(family in FAMILIES, "Select XGBoost or LightGBM for this Adult pilot")
    earlier_rf = rf._pinned(tabnet.RF_REPORT, tabnet.RF_REPORT_SHA256)["binding"]
    earlier_tabnet = rf._pinned(TABNET_REPORT, TABNET_REPORT_SHA256)["binding"]
    shared = rf.inputs(archive, live=live)
    rf.require(shared == earlier_rf and earlier_tabnet["matched_rf_report_sha256"] == tabnet.RF_REPORT_SHA256
               and all(earlier_tabnet[k] == v for k, v in shared.items() if k not in {"family", "node_id", "source_files_sha256"}),
               "Prior corrected family pilots have different data, seeds or reference contexts")
    prior_sources = earlier_tabnet["source_files_sha256"]
    rf.require(all(prior_sources.get(k) == h for k, h in shared["source_files_sha256"].items()) and
               all(sha(ROOT / p) == h for p, h in prior_sources.items() if p not in shared["source_files_sha256"]),
               "A source bound by the measured TabNet task changed")

    evidence = rf._pinned(rf.EVIDENCE, rf.EVIDENCE_HASH)
    cell = evidence["datasets"]["adult"]["42"]
    manifest = rf._pinned(rf.MANIFEST, rf.MANIFEST_HASH)
    account = read(rf.GATES)["evidence"]["legacy_accounting"]
    tasks = rf._pinned(rf.GATES.parent / account["path"], shared["accounting_sha256"])["workload"]["tasks"]
    node_id = _target(manifest["nodes"], tasks, cell, family, shared["node_id"])
    sources = {**prior_sources, **{p: sha(ROOT / p) for p in PILOT_SOURCES}}
    recipe = _family_recipe(family, shared["seed_roles"]["training_seed"], sources)
    rf.require(all(v == manifest["environment"]["packages"][k] for k, v in recipe["libraries"].items()),
               "Selected boosting library version differs from the reference environment")
    return {**shared, "family": family, "node_id": node_id, "source_files_sha256": sources,
            "matched_rf_report_sha256": tabnet.RF_REPORT_SHA256, "matched_tabnet_report_sha256": TABNET_REPORT_SHA256,
            "family_recipe": recipe, "family_recipe_id": canonical_hash(recipe), "thread_settings": _thread_settings(family, recipe)}


def prepare(archive, binding):
    """Rebuild the shared one-hot partitions after checking the selected family's request and model settings."""
    from research.data import load_dataset, load_spec
    from scripts import legacy_german_group as group
    from scripts import legacy_joint_split as joint
    from scripts import legacy_onehot as final

    family = binding["family"]
    rf.require(family in FAMILIES, "Expected an Adult XGBoost or LightGBM timing request")
    evidence = rf._pinned(rf.EVIDENCE, rf.EVIDENCE_HASH)
    cell = evidence["datasets"]["adult"]["42"]
    rf.require((binding["dataset"], binding["legacy_seed"], binding["rung"]) == ("adult", 42, "onehot")
               and binding["node_id"] == cell["families"][family]["task_ids"]["onehot"] and binding["seed_roles"] == rf.ROLES
               and all(binding[k] == cell[k] for k in ("partition_id", "split_manifest_id", "split_seed", "split_file_sha256")),
               "Expected the selected registered Adult final-rung task")
    recipe = _family_recipe(family, rf.ROLES["training_seed"], evidence["source_files_sha256"])
    rf.require(binding["family_recipe"] == recipe and binding["family_recipe_id"] == canonical_hash(recipe)
               and binding["thread_settings"] == _thread_settings(family, recipe),
               "Boosted classifier recipe or thread settings differ from the bound family")
    split = rf._pinned(ROOT / binding["split_path"], cell["split_file_sha256"])
    data, spec = load_dataset("adult"), load_spec("adult")
    before_split = group.prepare_german_group(archive, "adult", 42)
    previous = joint.apply_joint_split(before_split, data, spec, split)
    del before_split
    prepared = final.apply_onehot(previous, data, spec, split)
    rf._check_prepared(previous, prepared, binding, cell)
    return previous, data, spec, split, prepared
