"""Reconstruct an archived historical cell or its Adult D18 baseline in one worker.

The cache fixes the CSV, features and settings. Historical output means the
legacy encoding and recipe on the current reference dependencies. The preserved
ADB subprocess runs once with the caller's interpreter and environment.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from research.artifacts import canonical_hash, capture_provenance
from research.methods.base import PredictionOutput
from research.policies import SystemResult, ValidationOutput, choose_legacy_adaptive
from research.registry import LEGACY_FAMILIES
from scripts.legacy_accounting import ARCHIVE_HASH
from scripts.legacy_partition_accounting import SEEDS, SOURCES, _historical_vectors, _row_digest
from scripts.legacy_rung_protocol import ceo_candidate_identity, partition_record, resolve_rung
from scripts.run_measured_pilot import ROOT, sha


LEDGER = ROOT / "docs/phase2/legacy_accounting_2026-11-21.json"
LEDGER_HASH = "62e4776796906bcd862d380f84edd90898302f80eb5212e2fd335f94a6ab6862"
CONSTRAINTS = ("fnr", "fpr", "weighted")
PARTITIONS = ("train", "validation", "test")


@dataclass
class Partition:
    rows: np.ndarray
    x: np.ndarray
    scaled: np.ndarray
    y: np.ndarray
    a: np.ndarray


@dataclass
class Prepared:
    parts: dict[str, Partition]
    metadata: dict
    adb_script: bytes


def _prepare_csv(data, config, dataset, seed):
    # The dashboard uploaded CSVs with NA parsing and a whitespace strip.
    # String dtype changed in pandas 3, so inspect text columns explicitly.
    frame = pd.read_csv(io.BytesIO(data), skipinitialspace=True, na_values=["?", " ?", "? ", "NA", "N/A", ""])
    y, group = _historical_vectors(data, dataset)
    features = config["feature_columns"]
    protected = config["protected_attribute"]
    if len(set([*features, protected, config["target_column"]])) != len(features) + 2:
        raise ValueError("Historical predictor list contains duplicate features or metadata")
    encoders, imputations = {}, {}
    for col in features:
        values = frame[col]
        is_text = pd.api.types.is_string_dtype(values.dtype)
        if is_text:
            values = values.str.strip().replace("?", np.nan)
        if values.isna().any():
            modes = values.mode()
            fill = modes.iloc[0] if len(modes) else 0
            imputations[col] = fill.item() if isinstance(fill, np.generic) else fill
            values = values.fillna(fill)
        if is_text:
            encoder = LabelEncoder()
            values = encoder.fit_transform(values.astype(str))
            encoders[col] = encoder.classes_.tolist()
        frame[col] = values
    frame[protected] = group
    names = [*features, protected]
    x = frame[names].to_numpy(dtype=float)
    rows = np.arange(len(y), dtype=np.int64)
    train_val, test = train_test_split(rows, test_size=.3, random_state=seed, stratify=y)
    train, val = train_test_split(train_val, test_size=.1 / (1 - .3), random_state=seed, stratify=y[train_val])
    ordered = dict(zip(PARTITIONS, (train, val, test)))
    # The tag fits on a pandas column-major float matrix. A row-major take
    # changes float64 accumulation order in StandardScaler.var_.
    predictors = {k: np.asfortranarray(x[ix]) for k, ix in ordered.items()}
    scaler = StandardScaler().fit(predictors["train"])
    parts = {k: Partition(ix, predictors[k], scaler.transform(predictors[k]), y[ix].astype(int),
                          group[ix].astype(float)) for k, ix in ordered.items()}
    preparation = {
        "dataset": dataset, "legacy_seed": seed, "feature_names": names,
        "adb_feature_names": [*(f"x{i}" for i in range(len(names))), protected],
        "target_column": config["target_column"], "protected_attribute": protected,
        "favorable_value": config["favorable_value"], "privileged_value": config["privileged_value"],
        "data_sha256": hashlib.sha256(data).hexdigest(), "partition_rows": {k: len(v.rows) for k, v in parts.items()},
        "partition_ordinals_sha256": {k: _row_digest(v.rows) for k, v in parts.items()},
        "matrix_shapes": {k: list(v.x.shape) for k, v in parts.items()},
        "full_data_imputation": imputations, "full_data_label_encoder_classes": encoders,
        "training_scaler_mean": scaler.mean_.tolist(), "training_scaler_scale": scaler.scale_.tolist(),
    }
    preparation["partition_id"] = partition_record(preparation["data_sha256"], {k: p.rows for k, p in parts.items()},
                                                   y, group)["partition_id"]
    return parts, preparation


def prepare_historical(archive_path, dataset, legacy_seed):
    """Prepare and verify an original partition without fitting any predictor."""
    if dataset not in SOURCES or type(legacy_seed) is not int or legacy_seed not in SEEDS:
        raise ValueError("Expected a historical dataset and a legacy seed from 42 through 46")
    if sha(archive_path) != ARCHIVE_HASH or sha(LEDGER) != LEDGER_HASH:
        raise ValueError("Historical archive or partition evidence checksum differs")
    ledger = json.loads(LEDGER.read_bytes())
    filename, target, _, _ = SOURCES[dataset]
    with ZipFile(archive_path) as archive:
        data = archive.read("working-copy/data/raw/" + filename)
        script = archive.read("working-copy/backend/_run_adb_subprocess.py")
        configs = [json.loads(archive.read(item["member"]))["config"]
                   for item in ledger["archive_evidence"]["dashboard_configurations"]]
    config, = (c for c in configs if c["target_column"] == target)
    parts, meta = _prepare_csv(data, config, dataset, legacy_seed)
    reference, = (r for r in ledger["historical_partitions"][dataset] if r["legacy_seed"] == legacy_seed)
    if any(meta[key] != reference[key] for key in ("partition_ordinals_sha256", "partition_rows")):
        raise ValueError("Historical partition reconstruction differs from the reviewed accounting")
    meta.update(archive_sha256=ARCHIVE_HASH, config_sha256=canonical_hash(config),
                adb_subprocess_sha256=hashlib.sha256(script).hexdigest())
    return Prepared(parts, meta, script)


def _binary_dataset(prepared, groups, labels):
    from aif360.datasets import BinaryLabelDataset
    name, target = prepared.metadata["protected_attribute"], prepared.metadata["target_column"]
    return BinaryLabelDataset(df=pd.DataFrame({name: groups.astype(float), target: labels.astype(float)}),
                              label_names=[target], protected_attribute_names=[name],
                              favorable_label=1., unfavorable_label=0.)


def _group_options(prepared):
    name = prepared.metadata["protected_attribute"]
    return {"privileged_groups": [{name: 1}], "unprivileged_groups": [{name: 0}]}


def _baseline(prepared, family, indices, weights, stage):
    from sklearn.ensemble import RandomForestClassifier
    train = prepared.parts["train"]
    seed = prepared.metadata["legacy_seed"]
    if np.array_equal(indices, np.arange(len(train.rows))):
        x, y = train.x, train.y
    else:
        x, y = train.x[indices], train.y[indices]
    fit_args = {} if weights is None else {"sample_weight": weights}
    if family == "RF":
        model = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
    elif family == "XGBoost":
        from xgboost import XGBClassifier
        model = XGBClassifier(n_estimators=100, random_state=seed, eval_metric="logloss", verbosity=0)
    elif family == "LightGBM":
        from lightgbm import LGBMClassifier
        model = LGBMClassifier(n_estimators=100, random_state=seed, verbose=-1)
    else:
        from pytorch_tabnet.tab_model import TabNetClassifier
        from torch.optim import Adam
        model = TabNetClassifier(seed=42, verbose=0, n_d=16, n_a=16, n_steps=3, optimizer_fn=Adam,
                                 optimizer_params={"lr": 2e-2})
        x = x.astype(np.float32)
        fit_args = {"weights": 0 if weights is None else weights, "max_epochs": 50, "patience": 10,
                    "batch_size": 1024, "virtual_batch_size": 128}
    classes = np.unique(y)
    fallback = len(classes) < 2
    if fallback:
        stage["majority_fallback"] = {"reason": "single training class"}
    else:
        stage["predictor_fit_attempts"] += 1
        try:
            model.fit(x, y, **fit_args)
        except ValueError as exc:
            if family == "TabNet":
                raise
            fallback = True
            stage["majority_fallback"] = {"reason": str(exc), "exception": type(exc).__name__}
    results = {}
    for name in ("test", "validation"):
        xx = prepared.parts[name].x
        if fallback:
            results[name] = (np.full(len(xx), np.bincount(y).argmax()), np.full(len(xx), .5))
        else:
            if family == "TabNet":
                xx = xx.astype(np.float32)
            labels = model.predict(xx)
            probabilities = model.predict_proba(xx)
            results[name] = (labels, probabilities[:, 0 if probabilities.shape[1] == 1 else 1])
    return results


def _adversary(prepared, family, weights, stage):
    train = prepared.parts["train"]
    rows = [prepared.parts[p] for p in ("test", "validation")]
    payload = {**_group_options(prepared), "X_train": train.scaled, "y_train": train.y,
               "prot_train": train.a, "instance_weights": weights, "predict_Xs": [r.scaled for r in rows],
               "predict_prots": [r.a for r in rows], "predict_ys": [r.y for r in rows],
               "scope_name": f"adb_{family}", "seed": prepared.metadata["legacy_seed"],
               "protected_attribute": prepared.metadata["protected_attribute"],
               "target_column": prepared.metadata["target_column"]}
    with TemporaryDirectory(prefix="fairlens-legacy-adb-") as directory:
        script = Path(directory) / "_run_adb_subprocess.py"
        in_path, out_path = script.with_name("input.pkl"), script.with_name("output.pkl")
        script.write_bytes(prepared.adb_script)
        with in_path.open("wb") as stream:
            pickle.dump(payload, stream)
        # The tag silently reruns in-process on failure. A timing cell retains
        # the error, and counts this single launch even if it fails during import.
        stage["predictor_fit_attempts"] += 1
        stage["count_basis"] = "one archived subprocess launch; no in-process retry"
        with script.with_name("worker.log").open("w+b") as log:
            argv = [sys.executable, str(script), str(in_path), str(out_path)]
            with subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT) as child:
                start = perf_counter()
                stage["adb_child_pid"] = child.pid
                while child.poll() is None:
                    if os.name == "nt":
                        from scripts.resource_monitor import process_snapshot
                        try:
                            stage["adb_child_last_live_sample"] = process_snapshot(child.pid)
                        except OSError as exc:
                            stage["adb_child_sampling_error"] = str(exc)
                    try:
                        child.wait(timeout=.5)
                    except subprocess.TimeoutExpired:
                        if perf_counter() - start >= 600:
                            child.kill()
                            child.wait()
                            raise TimeoutError("Tagged ADB exceeded its historical 600 s timeout")
                if child.returncode:
                    log.seek(max(0, log.tell() - 3000))
                    detail = log.read().decode(errors="replace")
                    raise RuntimeError(f"Tagged ADB returned {child.returncode}: {detail}")
        with out_path.open("rb") as stream:
            results = pickle.load(stream)
    if len(results) != 2:
        raise ValueError("ADB must return both test and validation predictions")
    return {key: (r["labels"], r["scores"]) for key, r in zip(("test", "validation"), results)}


def _ceo(prepared, arrays, constraint, stage):
    from aif360.algorithms.postprocessing import CalibratedEqOddsPostprocessing
    from research.methods.postprocessing import _ceo_parameters, _preserve_numpy_rng

    valid = prepared.parts["validation"]
    true = _binary_dataset(prepared, valid.a, valid.y)
    outputs = {}
    algorithm = CalibratedEqOddsPostprocessing(**_group_options(prepared), cost_constraint=constraint,
                                              seed=prepared.metadata["legacy_seed"])
    with _preserve_numpy_rng():
        for part in ("validation", "test"):
            record = prepared.parts[part]
            # Only validation truth is needed. Historical .predict() reads groups and scores.
            pred = true.copy() if part == "validation" else _binary_dataset(prepared, record.a, np.zeros(len(record.a)))
            scores = np.asarray(arrays[f"adb_{part}_scores"], dtype=float)
            pred.scores = np.clip(scores, .001, .999).reshape(-1, 1)
            pred.labels = (pred.scores >= .5).astype(float)
            if part == "validation":
                algorithm.fit(true, pred)
                # The tag ran predict even for invalid mix rates. Save the
                # exact rates so this raw historical convention is auditable.
                stage["ceo_parameters"] = _ceo_parameters(algorithm)
            output = algorithm.predict(pred)
            outputs[part] = (output.labels.ravel().astype(int), output.scores.ravel())
    return outputs


def _array_hash(values):
    array = np.ascontiguousarray(values)
    return canonical_hash({"dtype": array.dtype.str, "shape": list(array.shape),
                           "sha256": hashlib.sha256(array.tobytes()).hexdigest()})


def _run_stage(name, identity, stages, arrays, prepared, operation, *, blocked=None):
    stage = {"run_id": canonical_hash(identity), "identity": identity, "predictor_fit_attempts": 0}
    stages[name] = stage
    start = perf_counter()
    try:
        if blocked:
            stage.update(status="blocked", reason=blocked)
            return
        outputs = operation(stage)
        checked = {}
        for part in ("validation", "test"):
            pred = PredictionOutput(*outputs[part], "outcome_probability").validate(len(prepared.parts[part].rows))
            checked.update({f"{name}_{part}_labels": np.asarray(pred.labels),
                            f"{name}_{part}_scores": np.asarray(pred.scores)})
        arrays.update(checked)
        stage.update(status="success", output_sha256={k: _array_hash(v) for k, v in checked.items()})
    except Exception as exc:
        stage.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
    finally:
        stage["elapsed_seconds"] = perf_counter() - start


def _validation_result(name, stages, arrays, prepared):
    stage = stages[name]
    if stage["status"] != "success":
        return SystemResult(stage["run_id"], "failed", failure=stage.get("error", stage.get("reason")))
    val = prepared.parts["validation"]
    return SystemResult(stage["run_id"], "success", ValidationOutput(
        val.rows.astype(str), val.y, val.a, arrays[f"{name}_validation_labels"],
        arrays[f"{name}_validation_scores"], "outcome_probability"))


def run_historical(prepared, family, *, d18=False):
    """Return masked-compatible metadata and aligned arrays. Never perform an implicit retry."""
    from scripts.legacy_balancing import make_d18_plan

    prep = prepared.metadata
    dataset, seed = prep["dataset"], prep["legacy_seed"]
    if family not in LEGACY_FAMILIES or type(d18) is not bool or (d18 and dataset != "adult"):
        raise ValueError("Expected an original family; D18 is restricted to Adult")
    config = resolve_rung(dataset, family, seed, "historical")
    provenance = capture_provenance()
    bindings = {f: sha(ROOT / f) for f in (
        "scripts/legacy_compatibility.py", "scripts/legacy_partition_accounting.py",
        "scripts/legacy_balancing.py", "scripts/legacy_rung_protocol.py")}
    implementation = canonical_hash({"sources": bindings, "reference": provenance,
                                     "LOKY_MAX_CPU_COUNT": os.environ.get("LOKY_MAX_CPU_COUNT")})
    common = {"dataset": dataset, "legacy_seed": seed, "family": family, "preparation_id": canonical_hash(prep),
              "implementation_id": implementation}
    stages = {}
    meta = {"dataset": dataset, "legacy_seed": seed, "family": family, "branch": "d18" if d18 else "historical",
            "preparation": prep, "model_seed": config["training_seed"], "implementation_id": implementation,
            "source_files_sha256": bindings, "stages": stages}
    arrays = {}
    for name, part in prepared.parts.items():
        arrays.update({f"{name}_ordinals": part.rows, f"{name}_y": part.y, f"{name}_a": part.a})
    train = prepared.parts["train"]
    indices = np.arange(len(train.rows))
    base_id = {**common, "method": "baseline", "training_seed": config["training_seed"]}
    if d18:
        plan = make_d18_plan(train.rows, train.y)
        arrays["d18_fit_ordinals"] = train.rows[plan.indices]
        meta.update(d18_sampling=plan.metadata, comparator_baseline_id=canonical_hash(base_id))
        base_id = {**base_id, "method": "d18_baseline", "sampler_seed": 6000,
                   "training_order_sha256": plan.metadata["shuffled_training_rows_sha256"]}
        _run_stage("d18_baseline", base_id, stages, arrays, prepared,
                   lambda stage: _baseline(prepared, family, plan.indices, None, stage))
    else:
        _run_stage("baseline", base_id, stages, arrays, prepared,
                   lambda stage: _baseline(prepared, family, indices, None, stage))
        _run_mitigation(prepared, family, arrays, stages, common, config, indices)
    meta["predictor_fit_attempts"] = sum(s["predictor_fit_attempts"] for s in stages.values())
    return meta, arrays


def _run_mitigation(prepared, family, arrays, stages, common, config, indices):
    from aif360.algorithms.preprocessing import Reweighing

    train = prepared.parts["train"]
    timing = perf_counter()
    weight_error = None
    try:
        estimator = Reweighing(**_group_options(prepared))
        weights = estimator.fit_transform(_binary_dataset(prepared, train.a, train.y)).instance_weights
        arrays["reweighing_weights"] = weights
        weight_id = _array_hash(weights)
    except Exception as exc:
        weights, weight_id = None, None
        weight_error = f"Reweighing transform failed: {type(exc).__name__}: {exc}"
    transform_seconds = perf_counter() - timing
    rw = {**common, "method": "reweighing", "weight_sha256": weight_id, "training_seed": config["training_seed"]}
    _run_stage("reweighing", rw, stages, arrays, prepared,
               lambda s: _baseline(prepared, family, indices, weights, s), blocked=weight_error)
    stages["reweighing"]["weight_transform_seconds"] = transform_seconds
    adb = {**common, "method": "adb", "weight_sha256": weight_id, "training_seed": config["adb_training_seed"],
           "num_epochs": 150 if len(train.rows) > 30000 else 50, "batch_size": 512 if len(train.rows) > 30000 else 256,
           "hidden_units": 200, "archived_subprocess_sha256": prepared.metadata["adb_subprocess_sha256"]}
    _run_stage("adb", adb, stages, arrays, prepared, lambda s: _adversary(prepared, family, weights, s),
               blocked=weight_error)
    actual_parent = canonical_hash({"run_id": stages["adb"]["run_id"],
                                    "output_sha256": stages["adb"].get("output_sha256")})
    stages["adb"]["parent_artifact_id"] = actual_parent
    for constraint in CONSTRAINTS:
        name = "ceo_" + constraint
        candidate = ceo_candidate_identity(parent_id=actual_parent, partition_id=prepared.metadata["partition_id"],
                                           implementation_id=common["implementation_id"],
                                           cost_constraint=constraint, prediction_seed=config["prediction_seed"])
        identity = {k: v for k, v in candidate.items() if k != "candidate_id"}
        _run_stage(name, identity, stages, arrays, prepared, lambda s: _ceo(prepared, arrays, constraint, s),
                   blocked=None if stages["adb"]["status"] == "success" else "ADB parent unavailable")
    guard_start = perf_counter()
    # The tagged family pipeline aborts if an upstream predictor raises. A
    # candidate calibration error is different: that candidate is skipped and
    # the guard still considers other candidates and the actual RW fallback.
    unavailable = [name for name in ("baseline", "reweighing", "adb") if stages[name]["status"] != "success"]
    if unavailable:
        source_ids = {name: stage["run_id"] for name, stage in stages.items()}
        identity = {**common, "method": "historical_guard", "source_run_ids": source_ids}
        stages["historical_guard"] = {"run_id": canonical_hash(identity), "identity": identity, "status": "blocked",
            "reason": "An upstream predictor did not complete the historical family pipeline",
            "predictor_fit_attempts": 0, "selected_stage": None, "selected_run_id": None,
            "triggers": ["upstream_predictor_unavailable"], "unavailable_stages": unavailable,
            "elapsed_seconds": perf_counter() - guard_start}
        return
    candidates = {k: _validation_result("ceo_" + k, stages, arrays, prepared) for k in CONSTRAINTS}
    fallback = _validation_result("reweighing", stages, arrays, prepared)
    decision = choose_legacy_adaptive(candidates, fallback)
    selected, = (name for name, stage in stages.items() if stage["run_id"] == decision.selected_run_id)
    guard_identity = {**common, "method": "historical_guard", "source_run_ids": decision.diagnostics["source_run_ids"]}
    stages["historical_guard"] = {
        "run_id": canonical_hash(guard_identity), "identity": guard_identity,
        "status": decision.status, "predictor_fit_attempts": 0, "selected_stage": selected,
        "selected_run_id": decision.selected_run_id, "triggers": decision.diagnostics["triggers"],
        "diagnostics": decision.diagnostics, "elapsed_seconds": perf_counter() - guard_start}
