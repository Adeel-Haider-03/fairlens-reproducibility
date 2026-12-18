"""Read Experiment B at m0/p0, with verified split, training and prediction lineage."""
from hashlib import sha256
import json
from pathlib import Path

from research import registry
from research.artifacts import canonical_hash
from research.data import load_dataset, sha256_file
from research.frozen import decision_state
from research.methods import classical
from research.splits import SPLIT_SEEDS
from scripts import c5_predictions as c5, c7_predictions as c7, campaign_predictions as reader
from scripts import check_campaign_progress as progress, d21_blocks
from scripts.controlled_campaign import MANIFEST
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


M0 = 1000
BASE_STAGES = 60
SENSITIVITY_STAGES = 11


def _plan(dataset, split_seed, include_policies):
    """Rebuild the B cell with the planning registry, omitting OFF (the raw C5 candidate)."""
    builder = registry._Builder(progress.read_json(ROOT / "research/configs/experiments/paper.yaml"))
    cell = builder.cell(dataset, split_seed - 2000, 0)
    pairs = {arm: builder.parent(arm, cell, "B") for arm in registry.PARENTS}
    for parent in registry.CORE:
        for method in ("CEO", "TO"):
            pairs[f"{method}({parent})"] = builder.post(method, pairs[parent], "B")
    guards = {t: builder.guard(pairs[c7.CANDIDATE][1], pairs[c7.FALLBACK][1], "B", t) for t in c7.THRESHOLDS}
    policy = None
    if include_policies:
        from scripts import b_policies
        policy = b_policies.plan(builder, cell, pairs)
    return builder.nodes, pairs, guards, policy


def _select(controlled, dataset, split_seed, include_policies):
    expected, pairs, guards, policy = _plan(dataset, split_seed, include_policies)
    count = BASE_STAGES + (SENSITIVITY_STAGES if include_policies else 0)
    if len(expected) != count or not expected.keys() <= controlled.keys():
        raise ValueError(f"{dataset} {split_seed}: missing a B stage")
    context = controlled[pairs["ADB"][0]]["context"]
    for key, planned in expected.items():
        node = controlled[key]
        if ("B" not in node["experiments"] or node["context"] != context
                or any(node[k] != planned[k] for k in ("node_id", "kind", "spec", "dependencies"))):
            raise ValueError(f"{dataset} {split_seed}: incompatible B stage or lineage for {key}")
    for k in ("dataset", "training_seed", "encoding", "include_protected", "repeat_id", "threads"):
        if context[k] != expected[pairs["ADB"][0]]["spec"][k]:
            raise ValueError(f"{dataset} {split_seed}: inconsistent B context for {k}")
    return ({arm: (controlled[fit], controlled[pred]) for arm, (fit, pred) in pairs.items()},
            {t: controlled[key] for t, key in guards.items()}, context, policy, set(expected))


def _receipts(store, datasets, include_policies):
    progress.require(not (store / ".executor-lease").exists(), store, "campaign executor lease is present")
    ledger, registration = verified_ledger(FROZEN, require_frozen=True)
    raw = MANIFEST.read_bytes()
    progress.require(sha256(raw).hexdigest() == registration["manifest_sha256"], MANIFEST, "manifest checksum differs")
    manifest = json.loads(raw)
    del raw
    progress.require(manifest["manifest_id"] == registration["manifest_id"], MANIFEST, "manifest identity differs")
    ledger_sha = sha256((json.dumps(ledger, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()).hexdigest()
    controlled = {n["node_id"]: n for n in manifest["nodes"] if not n["blocked_by"]}
    blocks = {}
    wanted = set()
    for dataset in datasets:
        for seed in SPLIT_SEEDS:
            pairs, guards, context, policy, keys = _select(controlled, dataset, seed, include_policies)
            if wanted.intersection(keys):
                raise ValueError(f"{dataset} {seed}: a B stage recurs across blocks")
            wanted.update(keys)
            blocks[dataset, seed] = pairs, guards, context, policy
    rows, _, _ = progress.summary_rows(store, manifest["manifest_id"], ledger_sha, controlled, wanted, False)
    progress.require(rows.keys() == wanted and len({r["run_id"] for r in rows.values()}) == len(wanted),
                     store, "missing or reused B attempt")
    failures = {}
    for key, row in rows.items():
        failure = progress.read_attempt(store, row, controlled[key], manifest, rows)
        if failure is not None:
            failures[row["run_id"]] = failure
    kinds = progress.failure_types(failures, rows, controlled, store)
    sources = {k: row for k, row in rows.items() if controlled[k]["kind"] != "policy"}
    roots = c5._failure_roots(failures, kinds, sources, controlled)
    selected = {key: controlled[key] for key in wanted}
    return blocks, selected, rows, kinds, roots, failures, manifest["manifest_id"], ledger_sha


def _direct_evidence(store, train, inputs, rows):
    """Check actual C1 weight transmission and common preprocessing and settings for C1–C3."""
    weights = classical._weight_summary(classical.reweighing_weights(train[1], train[2]))
    references = {}
    for arm in registry.PARENTS:
        item = inputs[arm]
        if item["fit_status"] != "success" or arm.startswith("EG-"):
            continue
        fit = rows[item["fit_node_id"]]
        diag = c5._checked_json(store, fit, "diagnostics.json")
        params = c5._checked_json(store, fit, "resolved_params.json")
        adapter = dict(params["adapter"])
        if (adapter["training_seed"] != M0 or adapter["threads"] != 6
                or diag["frozen_state"] != decision_state(arm, {})):
            raise ValueError(f"{arm}: wrong B seed, threads or prediction path")
        if arm.startswith(("B-", "RW-")):
            family, rw = arm.split("-", 1)[1], arm.startswith("RW-")
            summary = weights if rw else None
            if (adapter["model_name"] != family
                    or adapter.pop("method") != ("reweighing" if rw else "baseline")
                    or diag["validation_or_test_used_for_training"] or diag["fit_rows"] != len(train[0])
                    or diag["input_sample_weights"] != summary):
                raise ValueError(f"{arm}: inconsistent C1 family, method or training weights")
            if family == "TabNet":
                route = ("TabNet WeightedRandomSampler: replacement, N draws per epoch; not a weighted loss"
                         if rw else "uniform shuffled batches")
            else:
                route = "estimator.fit(sample_weight)" if rw else "none"
            if diag["weight_routing"] != route:
                raise ValueError(f"{arm}: inconsistent C1 weight routing")
            item.update(weight_routing=route, input_sample_weights=summary)
            # Exclude learned booster values. The model settings must agree within each pair.
            adapter = {k: adapter[k] for k in ("estimator", "feature_names", "fit") if k in adapter}
        else:
            family = "neural"
            if (adapter.pop("debias") != (arm != "NN") or diag["instance_weights_consumed"]
                    or diag["weights_nonunit_supplied"]):
                raise ValueError(f"{arm}: inconsistent C2/C3 neural fit")
        preprocessing = canonical_hash(params["preprocessing"])
        recipe = canonical_hash(adapter)
        if references.setdefault(family, (preprocessing, recipe)) != (preprocessing, recipe):
            raise ValueError(f"{arm}: inconsistent preprocessing or estimator across matched B arms")
        item.update(preprocessing_sha256=preprocessing, paired_settings_sha256=recipe)


def iter_b_blocks(store, datasets=reader.DATASETS, *, include_policies=False):
    """Yield dataset, split seed, completed runs, all system receipts and split binding.

    Every B block uses training seed 1000, prediction seed 3000 and its complete test population.
    Optional S1 and S2 policies reuse the same verified C1/C2/C5/C7 source attempts.
    """
    store, datasets = Path(store), tuple(datasets)
    if not datasets or len(set(datasets)) != len(datasets) or set(datasets) - set(reader.DATASETS):
        raise ValueError(f"Expected distinct datasets from {reader.DATASETS}")
    blocks, controlled, rows, kinds, roots, failures, manifest_id, gates = _receipts(store, datasets, include_policies)
    eg_source = classical._check_eg_source()
    for dataset in datasets:
        data = load_dataset(dataset, root=ROOT)
        for name, digest in data.metadata["source_sha256"].items():
            source = ROOT / "data/sources" / name
            progress.require(sha256_file(source) == digest, source, "source differs from the registered split")
        for seed in SPLIT_SEEDS:
            pairs, guards, context, policy = blocks[dataset, seed]
            population = d21_blocks._population(data, seed, context)
            runs, inputs = d21_blocks._read_block(store, seed, pairs, guards, rows, kinds, roots, failures,
                                                 population, eg_source)
            _direct_evidence(store, population["train"], inputs, rows)
            if include_policies:
                from scripts import b_policies
                sources = {arm: rows[inputs[arm]["prediction_node_id"]]
                           for arm in ("ADB", c7.CANDIDATE, c7.FALLBACK, "RW-LR")}
                outputs = {arm: c5._part_arrays(store, row, population) if row["status"] == "success" else None
                           for arm, row in sources.items()}
                b_policies.read(store, dataset, seed, policy, controlled, rows, kinds, roots, failures,
                                population, runs, inputs, outputs, sources)
            completed = {a: i["prediction_run_id"] for a, i in inputs.items() if i["prediction_status"] == "completed"}
            if (len(inputs) != (37 if include_policies else 32)
                    or completed != {a: r.run_id for a, r in runs.items()}
                    or any(r.block_id != seed for r in runs.values())
                    or any(i["split_seed"] != seed or i["training_seed"] != M0 or i["system"] != arm
                           for arm, i in inputs.items())):
                raise ValueError(f"{dataset} {seed}: B run identities differ from system receipts")
            binding = {"manifest_id": manifest_id, "gates_sha256": gates,
                       "split_manifest_id": context["split_manifest_id"], "split_sha256": context["split_file_sha256"],
                       "test_rows": len(population["test"][0]), "test_entities": len(set(population["test"][3]))}
            yield dataset, seed, runs, inputs, binding
