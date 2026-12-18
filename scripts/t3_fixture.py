"""T3 weight transmission checks on the registered synthetic fixture, without fitting.

The saved audit records library calls made at fixture time. Here we reconstruct
the inputs, inspect the pinned implementation, verify all 37 saved stages and
compare the original validation and test arrays. The counts describe this
synthetic workload only. No campaign observations enter these comparisons.
"""
import ast
import base64
from hashlib import sha256
import importlib.metadata as metadata
import json

import numpy as np

from research import environment, frozen, registry
from research.artifacts import _file_hash, canonical_hash, capture_provenance
from research.methods import classical
from research.methods.aif_bridge import make_binary_dataset
from research.methods.postprocessing import _scored_validation_hash
from research.methods.resampling import make_resampling_pair
from scripts import compare_portable_fixture as portable, validate_full_recipes
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


PARTS = {"validation": np.arange(1024, 1152), "test": np.arange(1152, 1280)}
ROUTES = {f"RW-{family}": f"{cls}.fit(sample_weight)" for family, cls in (
    ("LR", "LogisticRegression"), ("RF", "RandomForestClassifier"),
    ("XGBoost", "XGBClassifier"), ("LightGBM", "LGBMClassifier"))}
ROUTES.update({"RW-TabNet": "actual WeightedRandomSampler", "EG-LR": "actual cloned weighted EG oracles",
               "EG-RF": "actual cloned weighted EG oracles"})
ADB_AUDIT = {"verified": True, "path": "ADB nonunit weights leave full-recipe scores exactly unchanged"}
ADB_SOURCE = "aif360/algorithms/inprocessing/adversarial_debiasing.py"


def _registered():
    ledger, plan = verified_ledger(FROZEN, require_frozen=True)
    refs = ledger["evidence"]
    for name, path, digest in (("full_recipes", portable.REFERENCE_REPORT, portable.REPORT_SHA),
                               ("reference_environment", portable.REFERENCE_ENV, portable.ENV_SHA)):
        if (FROZEN.parent / refs[name]["path"]).resolve() != path or refs[name]["sha256"] != digest:
            raise ValueError(f"{name}: portable reference and frozen evidence differ")
    report = portable.native_report(portable.REFERENCE_REPORT, "full-recipes", portable.REPORT_SHA)
    env = portable.native_report(portable.REFERENCE_ENV, "environment", portable.ENV_SHA)
    if (report["kind"] != "full_recipes" or report["status"] != "passed" or report["campaign_launched"]
            or report["rows"] != {"train": 1024, "validation": 128, "test": 128}
            or report["code_and_config_sha256"] != plan["code_and_config_sha256"]
            or report["validator_sha256"] != _file_hash(ROOT / "scripts/validate_full_recipes.py")
            or env["validator_sha256"] != _file_hash(ROOT / "scripts/validate_reference_environment.py")
            or env["kind"] != "reference_environment" or env["status"] != "passed"
            or not environment.isolated() or environment.environment_identity() != env["environment"]
            or canonical_hash(env["environment"]) != env["environment_id"] or env["environment_id"] != plan["environment_id"]):
        raise ValueError("Synthetic recipe, validator or environment differs from the frozen evidence")
    stages, prov = portable.read_fixture(portable.REFERENCE_REPORT, portable.REFERENCE_STORE, report, env)
    current = capture_provenance(ROOT)
    if (any(s.status != "success" for s in stages.values())
            or current["code_and_config_sha256"] != prov["code_and_config_sha256"]
            or current["environment"]["implementation_sha256"] != prov["environment"]["implementation_sha256"]):
        raise ValueError("Incomplete fixture or changed reference implementation")
    return report, env, stages, prov


def _installed(env, package, relative):
    """Bind selected installed source bytes to the frozen distribution's RECORD."""
    dist = metadata.distribution(package)
    record = dist.read_text("RECORD")
    digest = env["installed_file_integrity"]["installed_record_sha256"][package]
    if not record or sha256(record.encode()).hexdigest() != digest:
        raise ValueError(f"{package}: unverified RECORD")
    entry, = [f for f in dist.files if f.as_posix() == relative]
    raw = entry.locate().read_bytes()
    if (entry.hash is None or entry.hash.mode != "sha256"
            or base64.urlsafe_b64encode(sha256(raw).digest()).rstrip(b"=").decode() != entry.hash.value):
        raise ValueError(f"{relative}: installed source differs from RECORD")
    return raw


def _neural_source(source, wrapper, bridge):
    """Check executable dataset accesses, both losses and the adapter call chain."""
    cls, = [n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "AdversarialDebiasing"]
    fit, = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "fit"]
    fields = sorted({n.attr for n in ast.walk(fit) if isinstance(n, ast.Attribute)
                     and isinstance(n.value, ast.Name) and n.value.id == "dataset"})
    losses = {ast.unparse(n) for n in ast.walk(fit) if isinstance(n, ast.Assign)}
    for target, label, logits in (("pred_labels_loss", "true_labels_ph", "pred_logits"),
                                  ("pred_protected_attributes_loss", "protected_attributes_ph",
                                   "pred_protected_attributes_logits")):
        expected = (f"{target} = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits("
                    f"labels=self.{label}, logits={logits}))")
        if expected not in losses:
            raise ValueError("Unexpected pinned neural loss")
    if (fields != ["favorable_label", "features", "labels", "protected_attribute_names",
                   "protected_attributes", "unfavorable_label"]
            or any(isinstance(n, ast.Attribute) and n.attr == "instance_weights" for n in ast.walk(cls))):
        raise ValueError("Unexpected ADB dataset or instance-weight access")
    calls = {ast.unparse(n) for n in ast.walk(ast.parse(wrapper)) if isinstance(n, ast.Call)}
    assignments = {ast.unparse(n) for n in ast.walk(ast.parse(bridge)) if isinstance(n, ast.Assign)}
    if (not {"make_binary_dataset(X, y, groups, feature_names, sample_weights)", "model.estimator.fit(dataset)"} <= calls
            or "dataset.instance_weights = weights.copy()" not in assignments):
        raise ValueError("Neural wrapper no longer passes dataset instance weights as audited")
    lines = source.splitlines(keepends=True)
    return {"adb_class_sha256": sha256("".join(lines[cls.lineno - 1:cls.end_lineno]).encode()).hexdigest(),
            "fit_dataset_fields": fields, "instance_weights_read": "instance_weights" in fields,
            "loss_reduction": "unweighted mean sigmoid cross-entropy for classifier and adversary"}


def _implementation(env, prov):
    code = prov["code_and_config_sha256"]
    raw = _installed(env, "aif360", ADB_SOURCE)
    if sha256(raw).hexdigest() != prov["environment"]["implementation_sha256"]["aif360:" + ADB_SOURCE]:
        raise ValueError("ADB source differs from saved fixture")
    wrapper, bridge = "research/methods/neural.py", "research/methods/aif_bridge.py"
    audit = _neural_source(raw.decode().replace("\r\n", "\n"), (ROOT / wrapper).read_text("utf-8"),
                           (ROOT / bridge).read_text("utf-8"))
    sources = {"aif360": ADB_SOURCE, "pytorch-tabnet": "pytorch_tabnet/utils.py",
               "torch": "torch/utils/data/sampler.py", "xgboost": "xgboost/sklearn.py",
               "lightgbm": "lightgbm/sklearn.py"}
    hashes = {p: sha256(_installed(env, pkg, p)).hexdigest() for pkg, p in sources.items()}
    hashes.update({p: code[p] for p in (wrapper, bridge, "research/methods/classical.py")})
    hashes.update({k.split(":", 1)[1]: v for k, v in prov["environment"]["implementation_sha256"].items()})
    if classical._check_eg_source() != env["audited_sources"]:
        raise ValueError("EG implementation differs from the reference")
    packages = env["environment"]["packages"]
    return {**audit, "aif360_version": packages["aif360"], "tensorflow_version": packages["tensorflow"],
            "source_sha256": hashes, "eg": env["audited_sources"]}


def _inputs():
    X, y, g, names = validate_full_recipes.fixture()
    weights = classical.reweighing_weights(y[:1024], g[:1024])
    for supplied in (None, weights):
        # Build the adapter's training dataset only. No model is constructed.
        data = make_binary_dataset(X[:1024], y[:1024], g[:1024], names, supplied)
        if (not np.array_equal(data.instance_weights, np.ones(1024) if supplied is None else supplied)
                or not np.array_equal(data.labels.ravel(), y[:1024]) or not np.array_equal(data.features, X[:1024])):
            raise ValueError("Neural input or dataset instance weights changed")
    if not weights.min() < 1 < weights.max():
        raise ValueError("Synthetic audit requires nonunit weights")
    draws = make_resampling_pair(np.array([f"train-{i:04}" for i in range(1024)]), y[:1024], g[:1024], weights)
    return y, g, names, classical._weight_summary(weights), {"URS-ADB": draws["uniform"], "RRS-ADB": draws["weighted"]}


def _observations(name, run, y, g):
    outputs = run.arrays()
    method = name.split("(")[0]
    semantics = "decision_probability" if method == "TO" or name.startswith("EG-") else "outcome_probability"
    state = frozen.decision_state(method, run.diagnostics)
    if run.diagnostics["frozen_state"] != state:
        raise ValueError(f"{name}: incorrect frozen prediction state")
    for part, idx in PARTS.items():
        expected = {"sample_ids": [f"fixture-{i:04}" for i in idx], "y_true": y[idx], "groups": g[idx]}
        scores = outputs[part + "_scores"]
        if (any(not np.array_equal(outputs[f"{part}_{k}"], v) for k, v in expected.items())
                or run.diagnostics["score_semantics"][part] != semantics
                or scores.shape != idx.shape or not np.all((scores >= 0) & (scores <= 1))):
            raise ValueError(f"{name}: fixture rows, scores or semantics differ")
        replay = frozen.replay(state, outputs, part, 3000, semantics)
        if (not np.array_equal(replay.labels, outputs[part + "_labels"]) or not np.array_equal(replay.scores, scores)
                or semantics == "outcome_probability" and not np.array_equal(replay.labels, scores >= .5)):
            raise ValueError(f"{name}: incorrect p0 fixture replay")
    return outputs


def _neural(key, params, diag, impl, names):
    name, epochs, weight, audit = key
    if (params["num_epochs"] != epochs or params["adversary_loss_weight"] != weight
            or params["batch_size"] != 256 or params["classifier_num_hidden_units"] != 200
            or params["debias"] != (name != "NN") or diag["implementation_sha256"] != impl["adb_class_sha256"]
            or any(diag[k] != impl[k] for k in ("aif360_version", "tensorflow_version"))
            or diag["actual_feature_names"] != names or diag["protected_metadata_count"] != 1
            or diag["instance_weights_consumed"] is not False or diag["weights_nonunit_supplied"] is not audit
            or diag["weight_path_audit"] != (ADB_AUDIT if audit else {}) or diag["optimizer_steps"] != epochs * 4
            or diag["batches_per_epoch"] != 4 or diag["rows_omitted_per_epoch"] != 0):
        raise ValueError(f"{name}: neural recipe or instance-weight audit differs")


def _oracles(diag):
    """Predictor audits cover retained hypotheses. Multiple calls may return the same predictor."""
    audits, calls = diag["support_weight_audits"], diag["internal_fit_count"]
    if (not audits or audits.keys() != diag["mixture_weights"].keys() or calls < len(audits)
            or diag["internal_dummy_fit_count"] != 0 or len(diag["oracle_execution_seconds"]) != calls):
        raise ValueError("Incomplete synthetic EG oracle inventory")
    for item in audits.values():
        if (not item or item["count"] != 1024 or not 0 < item["nonzero_count"] <= 1024
                or not 0 <= item["min"] <= item["max"] or not np.isclose(item["sum"], 1024., atol=1e-9, rtol=0)
                or not portable.digest(item["sha256_float64"])):
            raise ValueError("Invalid synthetic EG weight audit")
    return {"oracle_calls": calls, "dummy_calls": diag["internal_dummy_fit_count"], "retained_audits": len(audits),
            "nonunit_retained_audits": sum(v["min"] != 1 or v["max"] != 1 for v in audits.values())}


def _classical(name, params, diag, names, weights, baseline, impl):
    method, family = name.split("-")
    rw, eg, tabnet = method == "RW", method == "EG", family == "TabNet"
    route = "estimator.fit(sample_weight)" if rw else "none"
    audit = {"verified": True, "path": ROUTES[name]} if name in ROUTES else {}
    if tabnet:
        route = ("TabNet WeightedRandomSampler: replacement, N draws per epoch; not a weighted loss"
                 if rw else "uniform shuffled batches")
        if rw:
            audit["replacement"] = True
        if diag["epochs_completed"] != 50 or diag["drop_last"] or params["fit"]["batch_size"] != 1024:
            raise ValueError("Incorrect TabNet sampler recipe")
    if eg:
        route = "EG clones weighted estimator and passes signed-cost-derived weights"
        if (params["probability_adapter"] != impl["eg"] or params["reduction"]["sample_weight_name"] != "sample_weight"
                or params["reduction"]["max_iter"] != 50 or params["eg_probability_contract"] != classical.EG_PROBABILITY_POLICY
                or params["estimator"] != baseline["estimator"]):
            raise ValueError("Incorrect EG oracle recipe")
    if (params["method"] != {"B": "baseline", "RW": "reweighing", "EG": "eg"}[method]
            or params["model_name"] != family or params["feature_names"] != names
            or rw and params != {**baseline, "method": "reweighing"}
            or diag["fit_rows"] != 1024 or diag["validation_or_test_used_for_training"]
            or diag["weight_routing"] != route or diag["weight_path_audit"] != audit
            or diag["input_sample_weights"] != (weights if rw else None)):
        raise ValueError(f"{name}: estimator pairing or weight route differs")


def _postprocessor(name, run, params, arrays, training, parent, raw):
    diag = run.diagnostics
    digest = _scored_validation_hash(*(raw["validation_" + k] for k in ("scores", "y_true", "groups")))
    if (params["method"] != name.split("(")[0] or params["fit_partition"] != "validation"
            or diag["parent_prediction_id"] != parent.run_id or diag["parent_refitted"] is not False
            or diag["parent_outputs_reused"] is not True or diag["scored_validation_sha256"] != digest
            or not np.array_equal(training["fit_sample_ids"], raw["validation_sample_ids"])
            or any(not np.array_equal(arrays[p + "_extra_parent_scores"], raw[p + "_scores"]) for p in PARTS)):
        raise ValueError(f"{name}: saved synthetic parent or reused scores differ")


def _differences(base, alternative):
    result = {}
    for p in PARTS:
        scores, labels = p + "_scores", p + "_labels"
        delta = np.abs(base[scores] - alternative[scores])
        result[p] = {"max_abs_score_change": float(delta.max()), "changed_scores": int(np.count_nonzero(delta)),
                     "changed_labels": int(np.count_nonzero(base[labels] != alternative[labels]))}
    return result


def verify():
    """Return synthetic evidence, including separate validation/test ADB and LR paired changes."""
    report, env, stages, prov = _registered()
    impl = _implementation(env, prov)
    y, g, names, weights, draws = _inputs()
    settings = {k: portable.settings(run) for k, run in stages.items()}
    outputs = {k: _observations(k[0], run, y, g) for k, run in stages.items()}
    eg, links = {}, 0
    for key, run in stages.items():
        name, params, diag = key[0], settings[key], run.diagnostics
        with np.load(run.path / "training.npz", allow_pickle=False) as training:
            if len(key) == 1:
                parent = (name.split("(")[1][:-1], 50, .1, False)
                _postprocessor(name, run, params, outputs[key], training, stages[parent], outputs[parent])
                links += 1
                continue
            draw = draws.get(name)
            idx = draw.indices if draw else np.arange(1024)
            if (diag["sampling"] != (draw.metadata if draw else None)
                    or any(not np.array_equal(training["fit_" + k], v)
                           for k, v in (("indices", idx), ("labels", y[idx]), ("groups", g[idx])))):
                raise ValueError(f"{name}: fixture training membership or sampling differs")
        if name in {"NN", "ADB", "URS-ADB", "RRS-ADB"}:
            _neural(key, params, diag, impl, names)
        else:
            base = ("B-" + name.split("-")[1], 50, .1, False)
            _classical(name, params, diag, names, weights, settings[base], impl)
            if name.startswith("EG-"):
                eg[name] = _oracles(diag)
    chosen = {n: (n, 50, .1, False) for n in registry.PARENTS}
    chosen["ADB-nonunit"] = ("ADB", 50, .1, True)
    adb = _differences(outputs[chosen["ADB"]], outputs[chosen["ADB-nonunit"]])
    lr = _differences(outputs[chosen["B-LR"]], outputs[chosen["RW-LR"]])
    if (links != 12 or settings[chosen["ADB"]] != settings[chosen["ADB-nonunit"]]
            or any(v["changed_scores"] or v["changed_labels"] for v in adb.values())
            or not lr["test"]["max_abs_score_change"] > .01):
        raise ValueError("Synthetic lineage, ADB invariance or LR positive control differs")
    runs = {n: {"run_id": stages[k].run_id, "predictions_sha256": stages[k].record["checksums"]["predictions.npz"]}
            for n, k in chosen.items()}
    return {"report": portable.REFERENCE_REPORT.relative_to(ROOT).as_posix(), "report_sha256": portable.REPORT_SHA,
            "environment_id": report["environment_id"], "validator_sha256": report["validator_sha256"],
            "rows": report["rows"], "synthetic": True, "training_seed": 1000, "prediction_seed": 3000,
            "stages_verified": len(stages), "postprocessor_links": links, "implementation": impl, "weights": weights,
            "routes": dict(ROUTES), "eg": eg, "adb": adb, "lr": lr, "runs": runs}


if __name__ == "__main__":
    print(json.dumps(verify(), sort_keys=True, indent=2, allow_nan=False))
