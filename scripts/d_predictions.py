"""Verify Experiment D's three alternative representations at the fixed B seeds."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from research import registry
from research.artifacts import canonical_hash
from research.data import load_dataset, load_spec, sha256_file
from research.methods import classical
from research.preprocessing import PROTECTED_FEATURE
from research.splits import SPLIT_SEEDS
from scripts import b_predictions, c5_predictions as c5, campaign_predictions as reader
from scripts import check_campaign_progress as progress, d21_blocks
from scripts.controlled_campaign import MANIFEST
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


ALTERNATIVES = {"onehot-out": ("onehot", False), "ordinal-in": ("ordinal", True),
                "ordinal-out": ("ordinal", False)}
REPRESENTATIONS = {"onehot-in": ("onehot", True), **ALTERNATIVES}


def _plan(dataset, condition, split_seed):
    builder = registry._Builder(progress.read_json(ROOT / "research/configs/experiments/paper.yaml"))
    cell = builder.cell(dataset, split_seed - 2000, 0, *ALTERNATIVES[condition])
    pairs, post = builder.whole_cell(cell, "D")
    pairs.update({f"{method}({parent})": pair for (method, parent), pair in post.items()})
    # OFF is the raw CEO(ADB) request, including when that request was blocked.
    guards = {n["spec"]["threshold"]: k for k, n in builder.nodes.items() if n["kind"] == "policy"}
    del builder.nodes[guards.pop("off")]
    return builder.nodes, pairs, guards


def _select(controlled, dataset, condition, split_seed):
    expected, pairs, guards = _plan(dataset, condition, split_seed)
    label = f"{dataset} {condition} {split_seed}"
    if len(expected) != b_predictions.BASE_STAGES or not expected.keys() <= controlled.keys():
        raise ValueError(f"{label}: missing a D stage")
    context = controlled[pairs["ADB"][0]]["context"]
    for key, planned in expected.items():
        node = controlled[key]
        if ("D" not in node["experiments"] or node["context"] != context
                or any(node[k] != planned[k] for k in ("node_id", "kind", "spec", "dependencies"))):
            raise ValueError(f"{label}: incompatible D stage or lineage for {key}")
    for k in ("dataset", "training_seed", "encoding", "include_protected", "repeat_id", "threads"):
        if context[k] != expected[pairs["ADB"][0]]["spec"][k]:
            raise ValueError(f"{label}: inconsistent D context for {k}")
    return ({arm: (controlled[fit], controlled[pred]) for arm, (fit, pred) in pairs.items()},
            {t: controlled[key] for t, key in guards.items()}, context, set(expected))


def _receipts(store, datasets, pool):
    progress.require(not (store / ".executor-lease").exists(), store, "campaign executor lease is present")
    ledger, reg = verified_ledger(FROZEN, require_frozen=True)
    raw = MANIFEST.read_bytes()
    progress.require(sha256(raw).hexdigest() == reg["manifest_sha256"], MANIFEST, "manifest checksum differs")
    manifest = json.loads(raw)
    del raw
    progress.require(manifest["manifest_id"] == reg["manifest_id"], MANIFEST, "manifest identity differs")
    gates = sha256((json.dumps(ledger, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()).hexdigest()
    controlled = {n["node_id"]: n for n in manifest["nodes"] if not n["blocked_by"]}
    blocks, wanted = {}, set()
    for dataset in datasets:
        for seed in SPLIT_SEEDS:
            base = None
            for condition, (encoding, include) in ALTERNATIVES.items():
                pairs, guards, context, keys = _select(controlled, dataset, condition, seed)
                if base is None:
                    base = context
                if context != {**base, "encoding": encoding, "include_protected": include} or keys & wanted:
                    raise ValueError(f"{dataset} {seed}: inconsistent split or duplicate stage across D conditions")
                wanted.update(keys)
                blocks[dataset, condition, seed] = pairs, guards, context
    rows, _, _ = progress.summary_rows(store, manifest["manifest_id"], gates, controlled, wanted, False)
    progress.require(rows.keys() == wanted and len({r["run_id"] for r in rows.values()}) == len(wanted),
                     store, "missing or reused D attempt")

    def verify(key):
        row = rows[key]
        return row["run_id"], progress.read_attempt(store, row, controlled[key], manifest, rows)

    failures = {run: failure for run, failure in pool.map(verify, rows) if failure is not None}
    kinds = progress.failure_types(failures, rows, controlled, store)
    sources = {k: row for k, row in rows.items() if controlled[k]["kind"] != "policy"}
    roots = c5._failure_roots(failures, kinds, sources, controlled)
    return blocks, rows, kinds, roots, failures, manifest["manifest_id"], gates


def _feature_names(spec, categories, encoding, include):
    """Reconstruct the exact predictor order from declared sources and saved train levels."""
    names = [f"numeric__{name}" for name in spec["numeric_features"]]
    for name, levels in zip(spec["categorical_features"], categories or [], strict=True):
        if not levels or levels != sorted(set(levels)):
            raise ValueError(f"{name}: expected sorted unique training categories")
        if encoding == "ordinal":
            names.append(f"categorical__{name}")
        else:
            names.extend(f"categorical__{name}_{level}" for level in levels)
    if include:
        names.append(PROTECTED_FEATURE)
    return names


def verify_representation(store, condition, inputs):
    """Check one B or D block's fitted predictor schema without altering its receipts."""
    store = Path(store)
    encoding, include = REPRESENTATIONS[condition]
    schema, processors = None, {}
    for name in registry.PARENTS:
        item = inputs[name]
        if item["fit_status"] != "success":
            continue
        fit_id = item["fit_run_id"]
        if schema is None:
            config = progress.read_json(store / fit_id / "config.json")
            if canonical_hash(config) != fit_id:
                raise ValueError(f"{name}: fit identity differs")
            schema = load_spec(config["context"]["dataset"], ROOT)
        row = {"run_id": fit_id, "checksums": {"resolved_params.json": item["fit_resolved_params_sha256"],
                                               "diagnostics.json": item["fit_diagnostics_sha256"]}}
        params = c5._checked_json(store, row, "resolved_params.json")
        proc, adapter = params["preprocessing"], params["adapter"]
        expected = _feature_names(schema, proc["categories"], encoding, include)
        scaled = registry.recipe(name)["scale_numeric"]
        if (proc["encoding"] != encoding or proc["include_protected"] is not include
                or proc["fit_partition"] != "train" or proc["scale_numeric"] is not scaled
                or proc["feature_names"] != expected or canonical_hash(proc) != item["preprocessing_sha256"]
                or processors.setdefault(scaled, proc) != proc):
            raise ValueError(f"{name}: fitted preprocessing differs from {condition}")
        if registry.recipe(name)["family"] == "aif360_neural":
            diag = c5._checked_json(store, row, "diagnostics.json")
            if (diag["actual_feature_names"] != expected or diag["actual_feature_count"] != len(expected)
                    or diag["protected_metadata_count"] != 1):
                raise ValueError(f"{name}: neural predictors or protected metadata differ from {condition}")
        elif adapter["feature_names"] != expected:
            raise ValueError(f"{name}: classifier predictors differ from {condition}")


def iter_d_blocks(store, datasets=reader.DATASETS, *, workers=4):
    """Yield dataset, alternative, split seed, completed runs, receipts and binding.

    Each condition has ten ordered splits. All three reuse the same verified row
    vectors for a split. The one-hot, protected-included reference comes from B.
    """
    store, datasets = Path(store), tuple(datasets)
    if not datasets or len(set(datasets)) != len(datasets) or set(datasets) - set(reader.DATASETS):
        raise ValueError(f"Expected distinct datasets from {reader.DATASETS}")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        blocks, rows, kinds, roots, failures, manifest_id, gates = _receipts(store, datasets, pool)
        eg_source = classical._check_eg_source()
        for dataset in datasets:
            data = load_dataset(dataset, root=ROOT)
            for name, digest in data.metadata["source_sha256"].items():
                source = ROOT / "data/sources" / name
                progress.require(sha256_file(source) == digest, source, "source differs from the registered split")
            populations = {s: d21_blocks._population(data, s, blocks[dataset, "onehot-out", s][2])
                           for s in SPLIT_SEEDS}
            for condition in ALTERNATIVES:
                def read(seed):
                    pairs, guards, context = blocks[dataset, condition, seed]
                    population = populations[seed]
                    runs, inputs = d21_blocks._read_block(store, seed, pairs, guards, rows, kinds, roots, failures,
                                                         population, eg_source)
                    b_predictions._direct_evidence(store, population["train"], inputs, rows)
                    verify_representation(store, condition, inputs)
                    if (any(r.block_id != seed for r in runs.values())
                            or any(i["split_seed"] != seed or i["training_seed"] != 1000 or i["system"] != arm
                                   for arm, i in inputs.items())):
                        raise ValueError(f"{dataset} {condition} {seed}: incompatible D run identities")
                    binding = {"manifest_id": manifest_id, "gates_sha256": gates,
                               "split_manifest_id": context["split_manifest_id"],
                               "split_sha256": context["split_file_sha256"],
                               "test_rows": len(population["test"][0]),
                               "test_entities": len(set(population["test"][3]))}
                    return dataset, condition, seed, runs, inputs, binding

                yield from pool.map(read, SPLIT_SEEDS)
