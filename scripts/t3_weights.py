"""T3. Audit the saved weight and sampling paths in the union of the A/B parent fits."""
from bisect import bisect_right
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from math import fsum, isclose, isfinite
from pathlib import Path

import numpy as np

from research import registry
from research.artifacts import canonical_hash
from research.data import load_dataset, sha256_file
from research.methods import classical
from research.splits import SPLIT_SEEDS
from scripts import c3_predictions as c3, c4_predictions as c4, campaign_predictions as reader
from scripts import check_campaign_progress as progress, d21_blocks
from scripts.controlled_campaign import MANIFEST
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


SEEDS = tuple(reader.TRAINING_SEEDS)
SPLITS = tuple(SPLIT_SEEDS)
SYSTEMS = registry.PARENTS
NEURAL = {"NN", "ADB", "URS-ADB", "RRS-ADB"}
SAMPLING = {"URS-ADB": "uniform", "RRS-ADB": "weighted"}
SAMPLER_SEED = 5000
ADB_IMPLEMENTATION = "ebc654f00c8b3b5c3f101fc4919686c944fa729584f3d2052ab73fbf80866c3d"
EG_COUNTS = ("oracle_calls", "dummy_calls", "retained_predictors", "active_predictors",
             "audited_predictors", "nonuniform_audits", "unequal_audits", "active_nonuniform_audits")
SPREAD_TOL = 1e-12
FILES = {"training.npz": "fit_training_sha256", "resolved_params.json": "fit_resolved_params_sha256",
         "diagnostics.json": "fit_diagnostics_sha256"}


def _weights(y, g):
    """Rebuild the four training-cell weights independently of the training adapter."""
    if len(g) != len(y) or not np.isin(g, [0, 1]).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("T3 requires aligned binary labels and groups")
    cells = 2*g.astype(int)+y.astype(int)
    counts = np.bincount(cells, minlength=4).reshape(2, 2)
    if np.any(counts == 0):
        raise ValueError("T3 requires all four training cells")
    table = np.outer(counts.sum(axis=1), counts.sum(axis=0)) / (len(y)*counts)
    weights = table.ravel()[cells]
    if not isclose(float(weights.sum()), len(y), rel_tol=1e-12):
        raise ValueError("T3 reweighing did not preserve total mass")
    return weights


def _cells(y, g):
    return {f"a{a}_y{k}": int(((g == a) & (y == k)).sum()) for a in (0, 1) for k in (0, 1)}


def _replay(train):
    """Check the registered routine against a separate reconstruction in stable source-ID order."""
    ids, y, g = train
    n = len(ids)
    weights = _weights(y, g)
    expected = c3._sampling_expectations(train)
    original = expected["ADB"][0]
    expected["unit"] = (original, None)
    expected["rw"] = ({**original, "fit_instance_weights": weights}, None)
    order = np.array(sorted(range(n), key=ids.__getitem__))
    uniforms = np.random.RandomState(SAMPLER_SEED).uniform(0, 1, n)
    sampling = {"sampler_seed": SAMPLER_SEED, "common_uniforms_sha256": canonical_hash(uniforms.tolist())}
    for name, condition in SAMPLING.items():
        arrays, metadata = expected[name]
        masses = weights[order] if condition == "weighted" else np.ones(n)
        probabilities = masses/masses.sum()
        cdf = np.cumsum(probabilities).tolist()
        cdf[-1] = 1.
        positions = np.array([bisect_right(cdf, u) for u in uniforms])
        indices = order[positions]
        counts = np.bincount(positions, minlength=n)
        distinct = int(np.count_nonzero(counts))
        cells = _cells(y[indices], g[indices])
        if (metadata["condition"] != condition or metadata["sampler_seed"] != SAMPLER_SEED
                or metadata["replacement"] is not True or metadata["draw_count"] != n
                or metadata["unique_row_count"] != distinct or metadata["sampled_group_label_counts"] != cells
                or metadata["source_group_label_counts"] != _cells(y, g)
                or metadata["stable_source_ids"] != ids[order].tolist()
                or metadata["sampled_ids"] != ids[indices].tolist() or metadata["multiplicities"] != counts.tolist()
                or metadata["common_uniforms"] != uniforms.tolist() or metadata["probabilities"] != probabilities.tolist()
                or not np.array_equal(indices, arrays["draw_indices"])):
            raise ValueError(f"{name}: T3 independent sampling replay failed")
        sampling[condition] = {"distinct_rows": distinct, "repeat_draws": n-distinct,
                               "repeated_rows": int((counts > 1).sum()), "max_multiplicity": int(counts.max()),
                               "sampled_group_label_counts": cells,
                               "draw_indices_sha256": sha256(indices.astype("<i8").tobytes()).hexdigest()}
    sampling["same_positions"] = int(np.sum(expected["RRS-ADB"][0]["draw_indices"]
                                             == expected["URS-ADB"][0]["draw_indices"]))
    return expected, {"training_rows": n, "source_group_label_counts": _cells(y, g),
                      "weights": classical._weight_summary(weights), "sampling": sampling}


def _training(store, fit, name, expected, seen):
    """Hash every payload. Decode a byte-identical NPZ only once per expected array set and split."""
    key = name if name in SAMPLING else "rw" if name.startswith("RW-") else "unit"
    raw = reader._checked_bytes(store, fit, "training.npz")
    digest = fit["checksums"]["training.npz"]
    if (key, digest) not in seen:
        arrays = expected[key][0]
        with np.load(BytesIO(raw), allow_pickle=False) as saved:
            if (sorted(saved.files) != sorted(arrays)
                    or any(not np.array_equal(saved[k], v) for k, v in arrays.items())):
                raise ValueError(f"{name}: T3 training rows or weights differ")
        seen.add((key, digest))


def _oracle(diag, n):
    """Only retained predictors have audit summaries. Their mixture mass may be zero."""
    audits, mixture = diag["support_weight_audits"], diag["mixture_weights"]
    calls, dummies = diag["internal_fit_count"], diag["internal_dummy_fit_count"]
    if (not 0 < len(audits) <= calls or not 0 <= dummies <= calls
            or len(diag["oracle_execution_seconds"]) != calls or audits.keys() != mixture.keys()
            or set(audits) != {str(k) for k in range(len(audits))}
            or any(not isfinite(v) or v < 0 for v in mixture.values())
            or not isclose(fsum(mixture.values()), 1., abs_tol=classical.EG_PRIMAL_FEASIBILITY_TOLERANCE)):
        raise ValueError("T3 incompatible EG call counts or mixture")
    retained = [a for a in audits.values() if a is not None]
    if not len(audits)-dummies <= len(retained) <= calls-dummies:
        raise ValueError("T3 missing EG retained predictor audit")
    for audit in retained:
        lo, hi, size = audit["min"], audit["max"], audit["nonzero_count"]
        if (audit["count"] != n or not 0 < size <= n or not (0 <= lo <= hi <= n)
                or (lo == 0) != (size < n) or not isclose(audit["sum"], n, rel_tol=1e-12)
                or lo > 1+SPREAD_TOL or hi < 1-SPREAD_TOL or not progress.DIGEST.fullmatch(audit["sha256_float64"])):
            raise ValueError("T3 invalid EG estimator weight summary")
        if lo == hi and audit != classical._weight_summary(np.full(n, lo)):
            raise ValueError("T3 EG constant weights disagree with their hash")
    return {"oracle_calls": calls, "dummy_calls": dummies, "retained_predictors": len(audits),
            "active_predictors": sum(w > 0 for w in mixture.values()), "audited_predictors": len(retained),
            "nonuniform_audits": sum(a["max"]-a["min"] > SPREAD_TOL for a in retained),
            "active_nonuniform_audits": sum(a is not None and mixture[k] > 0 and a["max"]-a["min"] > SPREAD_TOL
                                            for k, a in audits.items()),
            "unequal_audits": sum(a["max"] != a["min"] for a in retained),
            "support_weight_audits_sha256": canonical_hash(audits)}


def _neural(name, seed, adapter, diag, n):
    params = {"training_seed": seed, "threads": 6, "device": "CPU", "debias": name != "NN",
              "optimizer": "pinned AIF360 Adam", "num_epochs": 50, "batch_size": 256,
              "adversary_loss_weight": .1, "classifier_num_hidden_units": 200,
              "decision_comparison": ">=", "decision_threshold": .5,
              "learning_rate": {"initial": .001, "decay_steps": 1000, "decay_rate": .96, "staircase": True}}
    if (adapter != params or diag["instance_weights_consumed"] is not False
            or diag["weights_nonunit_supplied"] is not False or diag["implementation_sha256"] != ADB_IMPLEMENTATION
            or (diag["aif360_version"], diag["tensorflow_version"]) != ("0.6.1", "2.15.1")
            or (diag["batches_per_epoch"], diag["rows_omitted_per_epoch"]) != divmod(n, 256)
            or diag["optimizer_steps"] != 50*(n//256)):
        raise ValueError(f"{name}: T3 incompatible neural recipe, implementation or training weights")
    return {k: v for k, v in adapter.items() if k != "debias"}


def _tabnet(adapter, diag, seed):
    est = adapter["estimator"]
    fit = {"batch_size": 1024, "virtual_batch_size": 128, "max_epochs": 50, "compute_importance": True,
           "drop_last": False, "eval_set": None, "num_workers": 0, "patience": 0, "pin_memory": False}
    if (adapter["fit"] != fit or adapter["pytorch_tabnet_version"] != "4.1.0"
            or adapter["torch_version"] != "2.10.0" or est["seed"] != seed or est["device_name"] != "cpu"
            or (est["n_a"], est["n_d"], est["n_steps"]) != (16, 16, 3)
            or est["optimizer_fn"] != "torch.optim.adam.Adam" or est["optimizer_params"] != {"lr": .02}
            or diag["early_stopping"] or diag["drop_last"] or len(diag["loss_history"]) != 50
            or diag["epochs_completed"] != 50 or diag["sampler_rng"] !=
            "Torch CPU generator seeded with training_seed; model and sampler share declared stream"):
        raise ValueError("T3 TabNet sampler, seed or training settings differ")


def _classical(name, seed, adapter, diag, summary, eg_source):
    method, family = name.split("-")
    route = "estimator.fit(sample_weight)" if method == "RW" else "none"
    if family == "TabNet":
        _tabnet(adapter, diag, seed)
        route = ("TabNet WeightedRandomSampler: replacement, N draws per epoch; not a weighted loss"
                 if method == "RW" else "uniform shuffled batches")
    elif method == "EG":
        c4._verify_recipe(name, seed, adapter, diag, eg_source)
        route = "EG clones weighted estimator and passes signed-cost-derived weights"
    else:
        estimator = classical._make_estimator(family, seed, 6, {})
        if adapter["estimator"] != classical._json_value(estimator.get_params(deep=False)):
            raise ValueError(f"{name}: T3 estimator or initialization differs")
    weights = summary["weights"] if method == "RW" else None
    if (adapter["model_name"] != family or adapter["training_seed"] != seed or adapter["threads"] != 6
            or adapter["method"] != {"RW": "reweighing", "B": "baseline", "EG": "eg"}[method]
            or diag["fit_rows"] != summary["training_rows"] or diag["validation_or_test_used_for_training"]
            or diag["weight_routing"] != route or diag["input_sample_weights"] != weights):
        raise ValueError(f"{name}: T3 incorrect weight routing or summary")
    return {k: adapter[k] for k in ("estimator", "feature_names", "fit") if k in adapter}


def _receipts(store, ds, a, b):
    """Bind every original fit to the frozen manifest, summary and both designs' linked receipts."""
    ledger, reg = verified_ledger(FROZEN, require_frozen=True)
    raw = MANIFEST.read_bytes()
    if sha256(raw).hexdigest() != reg["manifest_sha256"]:
        raise ValueError("Different T3 campaign manifest")
    manifest = json.loads(raw)
    gates = sha256((json.dumps(ledger, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()).hexdigest()
    if (manifest["manifest_id"] != reg["manifest_id"] or a["training_seeds"] != list(SEEDS)
            or b["split_seeds"] != list(SPLITS) or b["training_seed"] != 1000
            or any(r["manifest_id"] != reg["manifest_id"] or r["gates_sha256"] != gates or r["dataset"] != ds
                   or r["prediction_seed"] != 3000 for r in (a, b))):
        raise ValueError("T3 A or B report differs from the frozen campaign")
    controlled = {n["node_id"]: n for n in manifest["nodes"] if not n["blocked_by"]}
    selected, contexts, by_id = {}, {}, {}
    for design, report, blocks in (("A", a, SEEDS), ("B", b, SPLITS)):
        for block in blocks:
            split, seed = (2000, block) if design == "A" else (block, 1000)
            binding = b["splits"][str(split)]
            for name in SYSTEMS:
                item = report["inputs"][name][str(block)]
                key = split, seed, name
                node_id = item["fit_node_id"]
                node = controlled[node_id]
                spec, ctx = node["spec"], node["context"]
                if (node["kind"] != "fit" or node["dependencies"] or design not in node["experiments"]
                        or (spec["dataset"], spec["system"], spec["split_seed"], spec["training_seed"]) != (ds, name, split, seed)
                        or spec["repeat_id"] != 0 or spec["encoding"] != "onehot" or spec["include_protected"] is not True
                        or spec["threads"] != 6 or spec["recipe"] != registry.recipe(name)
                        or spec.get("sampler_seed") != (SAMPLER_SEED if name in SAMPLING else None)
                        or (item["system"], item["training_seed"], item.get("split_seed", 2000)) != (name, seed, split)
                        or item["fit_status"] != "success" or item["prediction_status"] != "completed"
                        or ctx["split_manifest_id"] != binding["split_manifest_id"]
                        or ctx["split_file_sha256"] != binding["split_sha256"]
                        or any(ctx[k] != spec[k] for k in ("training_seed", "dataset", "threads", "encoding",
                                                         "include_protected", "repeat_id"))
                        or by_id.setdefault(node_id, key) != key):
                    raise ValueError(f"{key}: incompatible T3 campaign assignment")
                if design == "A" and any(a[k] != v for k, v in binding.items()):
                    raise ValueError("T3 shared split binding differs")
                if contexts.setdefault(split, {**ctx, "training_seed": 1000}) != {**ctx, "training_seed": 1000}:
                    raise ValueError(f"{key}: inconsistent T3 population")
                receipt = selected.setdefault(key, {})
                if any(receipt[k] != item[k] for k in item.keys() & receipt.keys()):
                    raise ValueError(f"{key}: conflicting shared T3 receipts")
                receipt.update(item)
    rows, _, _ = progress.summary_rows(store, reg["manifest_id"], gates, controlled, set(by_id), False)
    if (rows.keys() != by_id.keys() or len(rows) != 39*len(SYSTEMS)
            or len({r["run_id"] for r in rows.values()}) != len(rows)):
        raise ValueError("T3 requires each distinct A/B parent fit once")
    fits = {}
    for node_id, key in by_id.items():
        row, item = rows[node_id], selected[key]
        if (row["run_id"] != item["fit_run_id"] or row["status"] != "success"
                or any(item[field] != row["checksums"][file] for file, field in FILES.items() if field in item)
                or progress.read_attempt(store, row, controlled[node_id], manifest, rows) is not None):
            raise ValueError(f"{key}: T3 attempted fit differs from the linked receipt")
        fits[key] = row, item
    return contexts, fits


def _outputs(store, fit, test):
    """C1 differences refer to saved test outputs at fit time, before downstream postprocessing."""
    with np.load(BytesIO(reader._checked_bytes(store, fit, "predictions.npz")), allow_pickle=False) as f:
        if any(not np.array_equal(f[k], v) for k, v in zip(("test_sample_ids", "test_y_true", "test_groups"), test)):
            raise ValueError("T3 C1 fitted outputs belong to another test set")
        scores, decisions = f["test_scores"], f["test_labels"]
        if (scores.shape != test[0].shape or not np.all((scores >= 0) & (scores <= 1))
                or not np.array_equal(decisions, scores >= .5)):
            raise ValueError("T3 invalid C1 outcome scores or decisions")
        return scores, decisions


def _fit(store, key, fit, item, expected, summary, seen, eg_source):
    split, seed, name = key
    _training(store, fit, name, expected, seen)
    diag = json.loads(reader._checked_bytes(store, fit, "diagnostics.json"))
    params = json.loads(reader._checked_bytes(store, fit, "resolved_params.json"))
    prep, adapter = params["preprocessing"], params["adapter"]
    n = summary["training_rows"]
    names = diag["actual_feature_names"] if name in NEURAL else adapter["feature_names"]
    if (prep["fit_partition"] != "train" or prep["encoding"] != "onehot" or prep["include_protected"] is not True
            or prep["scale_numeric"] != registry.recipe(name)["scale_numeric"] or prep["feature_names"] != names
            or diag["sampling"] != (expected[name][1] if name in SAMPLING else None)):
        raise ValueError(f"{key}: incompatible T3 preprocessing or sampling diagnostics")
    settings = (_neural(name, seed, adapter, diag, n) if name in NEURAL else
                _classical(name, seed, adapter, diag, summary, eg_source))
    prep_sha, settings_sha = canonical_hash(prep), canonical_hash(settings)
    checks = {"preprocessing_sha256": prep_sha, "paired_settings_sha256": settings_sha}
    if name not in NEURAL:
        checks.update(estimator_sha256=canonical_hash(adapter["estimator"]), weight_routing=diag["weight_routing"],
                      input_sample_weights=diag["input_sample_weights"])
    if any(item[k] != checks[k] for k in checks.keys() & item.keys()):
        raise ValueError(f"{key}: T3 fitted parameters differ from linked evidence")
    evidence = {"system": name, "training_seed": seed, "split_seed": split, "fit_node_id": item["fit_node_id"],
                "fit_run_id": fit["run_id"], **{k: fit["checksums"][f] for f, k in FILES.items()},
                "preprocessing_sha256": prep_sha, "paired_settings_sha256": settings_sha}
    if name in NEURAL:
        evidence.update(implementation_sha256=diag["implementation_sha256"], optimizer_steps=diag["optimizer_steps"],
                        sampling=SAMPLING.get(name), rows_omitted_per_epoch=diag["rows_omitted_per_epoch"])
    elif name.startswith("EG-"):
        evidence["oracle"] = _oracle(diag, n)
    else:
        evidence["fit_predictions_sha256"] = fit["checksums"]["predictions.npz"]
    return evidence


def _families(cells):
    return {family: {k: sum(c[family][k] for c in cells) for k in cells[0][family]}
            for family in registry.FAMILIES}


def _counts(fits, cells):
    systems = Counter(r["system"] for r in fits)
    n = len(cells)
    if systems != dict.fromkeys(SYSTEMS, n):
        raise ValueError("Missing T3 fit evidence")
    return {"fits": len(fits), "by_system": dict(systems), "c1_pairs": n*len(registry.FAMILIES),
            "rw_sample_weight": n*4, "rw_tabnet": n, "nn_original": n, "adb_original": n,
            "adb_uniform": n, "adb_weighted": n, "eg_fits": 2*n, "families": _families(cells),
            **{k: sum(f["oracle"][k] for f in fits if "oracle" in f) for k in EG_COUNTS}}


def check(store, ds, a, b):
    """Count s0/m0 once in the union. Each design retains its own denominator."""
    store = Path(store)
    if (store / ".executor-lease").exists():
        raise ValueError("Campaign execution is active")
    contexts, inputs = _receipts(store, ds, a, b)
    data = load_dataset(ds, root=ROOT)
    for name, digest in data.metadata["source_sha256"].items():
        if sha256_file(ROOT/"data/sources"/name) != digest:
            raise ValueError(f"{ds}: T3 source data changed")
    eg_source = classical._check_eg_source()
    fits, splits, cells = [], {}, {}
    for split in SPLITS:
        population = d21_blocks._population(data, split, contexts[split])
        expected, summary = _replay(population["train"][:3])
        seen = set()
        split_cells = []
        for seed in SEEDS if split == 2000 else (1000,):
            matched, outputs, pairs = {}, {}, {}
            for name in SYSTEMS:
                key = split, seed, name
                fit, item = inputs[key]
                record = _fit(store, key, fit, item, expected, summary, seen, eg_source)
                family = "neural" if name in NEURAL else name.split("-", 1)[1]
                settings = record["preprocessing_sha256"], record["paired_settings_sha256"]
                if matched.setdefault(family, settings) != settings:
                    raise ValueError(f"{key}: preprocessing or matched estimator settings differ")
                if name.startswith(("B-", "RW-")):
                    outputs[name] = _outputs(store, fit, population["test"])
                fits.append(record)
            for family in registry.FAMILIES:
                base, rw = outputs[f"B-{family}"], outputs[f"RW-{family}"]
                pairs[family] = {"paired_fits": 1, "estimator_pairs_differing": 0,
                                 "score_pairs_differing": int(not np.array_equal(base[0], rw[0])),
                                 "decision_pairs_differing": int(not np.array_equal(base[1], rw[1]))}
            cells[split, seed] = pairs
            split_cells.append(pairs)
        splits[str(split)] = {**summary, "families": _families(split_cells)}
    if (store / ".executor-lease").exists():
        raise ValueError("Campaign execution resumed")
    counts = {}
    for design, field, value in (("A", "split_seed", 2000), ("B", "training_seed", 1000)):
        records = [r for r in fits if r[field] == value]
        matches = [v for (s, m), v in cells.items() if (s if design == "A" else m) == value]
        counts[design] = _counts(records, matches)
    counts["unique"] = _counts(fits, list(cells.values()))
    return {"counts": counts, "splits": splits, "fits": fits}
