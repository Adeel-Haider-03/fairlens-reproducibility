"""Verified crossed cells for Experiment C. OFF is represented by its raw CEO(ADB) candidate."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from research import registry
from research.artifacts import canonical_hash
from research.data import load_dataset, sha256_file
from research.methods import classical
from research.splits import SPLIT_SEEDS
from scripts import c3_predictions as c3, c4_predictions as c4, c5_predictions as c5, c7_predictions as c7
from scripts import campaign_predictions as reader, check_campaign_progress as progress, d21_blocks
from scripts.controlled_campaign import MANIFEST
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


TRAINING_SEEDS = tuple(range(1000, 1010))
STAGES_PER_CELL = 30


def _plan(dataset, split, seed):
    """Rebuild only the C parents, their eight registered children and four active guards."""
    builder = registry._Builder(progress.read_json(ROOT / "research/configs/experiments/paper.yaml"))
    cell = builder.cell(dataset, split - 2000, seed - 1000)
    pairs = {name: builder.parent(name, cell, "C") for name in registry.C_SYSTEMS}
    for parent in registry.C_SYSTEMS:
        if parent in registry.CORE:
            for method in ("CEO", "TO"):
                pairs[f"{method}({parent})"] = builder.post(method, pairs[parent], "C")
    guards = {t: builder.guard(pairs[c7.CANDIDATE][1], pairs[c7.FALLBACK][1], "C", t) for t in c7.THRESHOLDS}
    return builder.nodes, pairs, guards


def _select(controlled, dataset, split, seed):
    expected, pairs, guards = _plan(dataset, split, seed)
    if len(expected) != STAGES_PER_CELL or not expected.keys() <= controlled.keys():
        raise ValueError(f"{dataset} {split} {seed}: missing C stage")
    context = controlled[pairs["ADB"][0]]["context"]
    for key, planned in expected.items():
        node = controlled[key]
        if ("C" not in node["experiments"] or node["context"] != context
                or any(node[k] != planned[k] for k in ("node_id", "kind", "spec", "dependencies"))):
            raise ValueError(f"{dataset} {split} {seed}: incompatible C stage or lineage for {key}")
    for k in ("dataset", "training_seed", "encoding", "include_protected", "repeat_id", "threads"):
        if context[k] != expected[pairs["ADB"][0]]["spec"][k]:
            raise ValueError(f"{dataset} {split} {seed}: inconsistent C context for {k}")
    return ({name: (controlled[fit], controlled[pred]) for name, (fit, pred) in pairs.items()},
            {t: controlled[key] for t, key in guards.items()}, context, set(expected))


def _receipts(store, datasets, pool):
    progress.require(not (store / ".executor-lease").exists(), store, "campaign executor lease is present")
    ledger, registration = verified_ledger(FROZEN, require_frozen=True)
    raw = MANIFEST.read_bytes()
    progress.require(sha256(raw).hexdigest() == registration["manifest_sha256"], MANIFEST, "manifest checksum differs")
    manifest = json.loads(raw)
    del raw
    progress.require(manifest["manifest_id"] == registration["manifest_id"], MANIFEST, "manifest identity differs")
    gates = sha256((json.dumps(ledger, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()).hexdigest()
    controlled = {n["node_id"]: n for n in manifest["nodes"] if not n["blocked_by"]}
    cells, wanted = {}, set()
    for dataset in datasets:
        for split in SPLIT_SEEDS:
            base = None
            for seed in TRAINING_SEEDS:
                pairs, guards, context, keys = _select(controlled, dataset, split, seed)
                if base is None:
                    base = context
                if context != {**base, "training_seed": seed} or not wanted.isdisjoint(keys):
                    raise ValueError(f"{dataset} {split} {seed}: inconsistent split or repeated stage across C cells")
                wanted.update(keys)
                cells[dataset, split, seed] = pairs, guards, context
    rows, _, _ = progress.summary_rows(store, manifest["manifest_id"], gates, controlled, wanted, False)
    progress.require(rows.keys() == wanted and len({r["run_id"] for r in rows.values()}) == len(wanted),
                     store, "missing or reused C attempt")

    def verify(key):
        row = rows[key]
        return row["run_id"], progress.read_attempt(store, row, controlled[key], manifest, rows)

    failures = {run: failure for run, failure in pool.map(verify, rows) if failure is not None}
    kinds = progress.failure_types(failures, rows, controlled, store)
    sources = {k: row for k, row in rows.items() if controlled[k]["kind"] != "policy"}
    roots = c5._failure_roots(failures, kinds, sources, controlled)
    return cells, rows, kinds, roots, failures, manifest["manifest_id"], gates


def _parent_evidence(store, arm, fit, item, train, paired):
    """Require the same fitted preprocessing and paired model settings within C1-RF and C2."""
    if fit["status"] != "success":
        return
    diag = c5._checked_json(store, fit, "diagnostics.json")
    params = c5._checked_json(store, fit, "resolved_params.json")
    adapter = dict(params["adapter"])
    if arm.endswith("-RF"):
        family = "RF"
        weighted = arm == "RW-RF"
        weights = classical._weight_summary(train["fit_instance_weights"]) if weighted else None
        route = "estimator.fit(sample_weight)" if weighted else "none"
        if (diag["input_sample_weights"] != weights or diag["weight_routing"] != route
                or diag["fit_rows"] != len(train["fit_sample_ids"])):
            raise ValueError(f"{arm}: inconsistent C1 weight transmission")
        item.update(weight_routing=route, input_sample_weights=weights)
        adapter = {k: adapter[k] for k in ("estimator", "feature_names", "fit") if k in adapter}
    else:
        family = "neural"
        if (adapter.pop("debias") != (arm == "ADB") or diag["instance_weights_consumed"]
                or diag["weights_nonunit_supplied"]):
            raise ValueError(f"{arm}: inconsistent C2 neural inputs")
    digest = canonical_hash(adapter)
    signature = item["preprocessing_sha256"], digest
    if paired.setdefault(family, signature) != signature:
        raise ValueError(f"{arm}: different preprocessing or model settings within the matched C pair")
    item["paired_settings_sha256"] = digest


def _read_cell(store, split, seed, cell, rows, kinds, roots, failures, population, train, eg_source):
    pairs, guards, _ = cell
    inputs, runs, outputs, sources, paired = {}, {}, {}, {}, {}
    test = population["test"]
    for name, pair in pairs.items():
        item, fit, pred = c5._record(name, seed, pair, rows, kinds, roots)
        item["split_seed"] = split
        inputs[name], sources[name] = item, pred
        if name == "EG-LR":
            if fit["status"] == "success":
                c3._verify_fit(store, fit, (train[name], None))
                diag = c5._checked_json(store, fit, "diagnostics.json")
                params = c5._checked_json(store, fit, "resolved_params.json")
                c4._verify_recipe(name, seed, params["adapter"], diag, eg_source)
                item["preprocessing_sha256"] = canonical_hash(params["preprocessing"])
                if pred["status"] == "success":
                    runs[name] = c4._eg_run(store, pred, fit["run_id"], seed, test, diag)
            continue
        if pair[0]["kind"] == "postprocess_fit":
            method, parent = name[:-1].split("(")
            for k in c7.PARENT_IDS:
                item["parent_" + k] = inputs[parent][k]
            if outputs[parent] is None and kinds.get(fit["run_id"]) != "dependency":
                raise ValueError(f"{name}: child calibration disagrees with failed parent prediction")
            result = c5._child_output(store, method, fit, pred, inputs[parent], outputs[parent], population, item)
        else:
            method = None
            result = c5._parent_output(store, name, seed, fit, pred, population, train[name], item)
            _parent_evidence(store, name, fit, item, train[name], paired)
        outputs[name] = result
        if result is not None:
            runs[name] = c5._run(item, result["test"], test, method)
    for t, node in guards.items():
        item, fields = c7._guard_record(store, seed, t, node, rows[node["node_id"]], population["validation"],
                                        sources, outputs, roots, failures)
        item["split_seed"] = split
        name = item["system"]
        inputs[name] = item
        if fields is not None:
            runs[name] = c5._run(item, fields, test, None)
    completed = {n: i["prediction_run_id"] for n, i in inputs.items() if i["prediction_status"] == "completed"}
    if (len(inputs) != 17 or completed != {n: r.run_id for n, r in runs.items()}
            or any(r.block_id != seed for r in runs.values())
            or any(i["training_seed"] != seed or i["system"] != n for n, i in inputs.items())):
        raise ValueError(f"{split} {seed}: C prediction inventory disagrees with receipts")
    return runs, inputs


def iter_c_cells(store, datasets=reader.DATASETS, *, workers=4):
    """Yield dataset, split seed, training seed, completed runs, all receipts and the split binding.

    Read-only workers may verify independent attempts concurrently. Results always follow
    the requested dataset order, then ascending split and training seeds.
    """
    store, datasets = Path(store), tuple(datasets)
    if not datasets or len(set(datasets)) != len(datasets) or set(datasets) - set(reader.DATASETS):
        raise ValueError(f"Expected distinct datasets from {reader.DATASETS}")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        cells, rows, kinds, roots, failures, manifest_id, gates = _receipts(store, datasets, pool)
        eg_source = classical._check_eg_source()
        for dataset in datasets:
            data = load_dataset(dataset, root=ROOT)
            for name, digest in data.metadata["source_sha256"].items():
                source = ROOT / "data/sources" / name
                progress.require(sha256_file(source) == digest, source, "source differs from the registered split")
            for split in SPLIT_SEEDS:
                context = cells[dataset, split, TRAINING_SEEDS[0]][2]
                population = d21_blocks._population(data, split, context)
                train = {name: c4._training_arrays(population["train"][:3], name) for name in registry.C_SYSTEMS}
                binding = {"manifest_id": manifest_id, "gates_sha256": gates,
                           "split_manifest_id": context["split_manifest_id"], "split_sha256": context["split_file_sha256"],
                           "test_rows": len(population["test"][0]), "test_entities": len(set(population["test"][3]))}

                def read(seed):
                    return _read_cell(store, split, seed, cells[dataset, split, seed], rows, kinds, roots,
                                      failures, population, train, eg_source)

                for seed, (runs, inputs) in zip(TRAINING_SEEDS, pool.map(read, TRAINING_SEEDS), strict=True):
                    yield dataset, split, seed, runs, inputs, binding
