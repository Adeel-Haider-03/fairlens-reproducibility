"""Read the ten COMPAS B blocks for D21, keeping the original fitted and policy states."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from research import registry
from research.artifacts import canonical_hash
from research.data import load_dataset, sha256_file
from research.methods import classical
from research.splits import SPLIT_SEEDS, split_indices
from scripts import c3_predictions as c3, c4_predictions as c4, c5_predictions as c5, c7_predictions as c7
from scripts import campaign_predictions as reader, check_campaign_progress as progress
from scripts.controlled_campaign import MANIFEST
from scripts.review_split_inputs import check_split
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


M0 = 1000


def _plan(split_seed):
    """Regenerate only the main-family DAG with the campaign's planning-only registry."""
    builder = registry._Builder(progress.read_json(ROOT / "research/configs/experiments/paper.yaml"))
    cell = builder.cell("compas", split_seed - 2000, 0)
    pairs = {arm: builder.parent(arm, cell, "B") for arm in registry.PARENTS}
    for parent in registry.CORE:
        for method in ("CEO", "TO"):
            pairs[f"{method}({parent})"] = builder.post(method, pairs[parent], "B")
    guards = {t: builder.guard(pairs[c7.CANDIDATE][1], pairs[c7.FALLBACK][1], "B", t) for t in c7.THRESHOLDS}
    return builder.nodes, pairs, guards


def _select(controlled, split_seed):
    expected, pairs, guards = _plan(split_seed)
    if len(expected) != 60 or not expected.keys() <= controlled.keys():
        raise ValueError(f"COMPAS {split_seed}: missing a main-family B stage")
    context = controlled[pairs["ADB"][0]]["context"]
    for key, planned in expected.items():
        node = controlled[key]
        if ("B" not in node["experiments"] or node["context"] != context
                or any(node[k] != planned[k] for k in ("node_id", "kind", "spec", "dependencies"))):
            raise ValueError(f"COMPAS {split_seed}: incompatible B stage or lineage for {key}")
    for k in ("dataset", "training_seed", "encoding", "include_protected", "repeat_id", "threads"):
        if context[k] != expected[pairs["ADB"][0]]["spec"][k]:
            raise ValueError(f"COMPAS {split_seed}: inconsistent B context for {k}")
    return ({arm: (controlled[fit], controlled[pred]) for arm, (fit, pred) in pairs.items()},
            {t: controlled[key] for t, key in guards.items()}, context)


def _receipts(store):
    progress.require(not (store / ".executor-lease").exists(), store, "campaign executor lease is present")
    ledger, registration = verified_ledger(FROZEN, require_frozen=True)
    raw = MANIFEST.read_bytes()
    progress.require(sha256(raw).hexdigest() == registration["manifest_sha256"], MANIFEST, "manifest checksum differs")
    manifest = json.loads(raw)
    del raw
    progress.require(manifest["manifest_id"] == registration["manifest_id"], MANIFEST, "manifest identity differs")
    ledger_sha = sha256((json.dumps(ledger, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()).hexdigest()
    controlled = {n["node_id"]: n for n in manifest["nodes"] if not n["blocked_by"]}
    blocks = {s: _select(controlled, s) for s in SPLIT_SEEDS}
    wanted = {n["node_id"] for pairs, _, _ in blocks.values() for pair in pairs.values() for n in pair}
    wanted.update(n["node_id"] for _, guards, _ in blocks.values() for n in guards.values())
    rows, _, _ = progress.summary_rows(store, manifest["manifest_id"], ledger_sha, controlled, wanted, False)
    progress.require(rows.keys() == wanted and len({r["run_id"] for r in rows.values()}) == 600,
                     store, "missing or reused main-family COMPAS B attempt")
    failures = {}
    for key, row in rows.items():
        failure = progress.read_attempt(store, row, controlled[key], manifest, rows)
        if failure is not None:
            failures[row["run_id"]] = failure
    kinds = progress.failure_types(failures, rows, controlled, store)
    sources = {k: row for k, row in rows.items() if controlled[k]["kind"] != "policy"}
    roots = c5._failure_roots(failures, kinds, sources, controlled)
    return blocks, rows, kinds, roots, failures, manifest["manifest_id"], ledger_sha


def _population(data, split_seed, context):
    check_split(data, split_seed, context)
    split = progress.read_json(ROOT / context["split_path"])
    progress.require(split["manifest_id"] == context["split_manifest_id"], split_seed, "split identity differs")
    vectors = data.sample_ids, data.labels, data.groups, data.entity_ids
    return {part: tuple(np.asarray(v)[indices] for v in vectors)
            for part, indices in split_indices(split, data).items()}


def _read_block(store, split_seed, pairs, guards, rows, kinds, roots, failures, population, eg_source):
    """Verify training rows, each p0 prediction, actual child parents and full-validation guard copies."""
    train, test = population["train"][:3], population["test"]
    draws = c3._sampling_expectations(train)
    runs, inputs, outputs, sources, preprocessors = {}, {}, {}, {}, {}
    for arm, pair in pairs.items():
        item, fit, pred = c5._record(arm, M0, pair, rows, kinds, roots)
        item["split_seed"] = split_seed
        inputs[arm], sources[arm] = item, pred
        if pair[0]["kind"] == "postprocess_fit":
            method, parent = arm[:-1].split("(")
            for k in c7.PARENT_IDS:
                item["parent_" + k] = inputs[parent][k]
            if outputs[parent] is None and kinds.get(fit["run_id"]) != "dependency":
                raise ValueError(f"{arm}: child fit disagrees with failed parent prediction")
            output = c5._child_output(store, method, fit, pred, inputs[parent], outputs[parent], population, item)
        elif arm in registry.CORE:
            method = None
            training_arrays = c4._training_arrays(train, arm)
            output = c5._parent_output(store, arm, M0, fit, pred, population, training_arrays, item)
        else:
            # The remaining direct arms have no raw postprocessors or active guard dependents.
            if fit["status"] == "success":
                expected = draws[arm] if arm in draws else (c4._training_arrays(train, arm), None)
                c3._verify_fit(store, fit, expected)
                if arm.startswith("EG-"):
                    diag = c5._checked_json(store, fit, "diagnostics.json")
                    params = c5._checked_json(store, fit, "resolved_params.json")
                    c4._verify_recipe(arm, M0, params["adapter"], diag, eg_source)
                    item["preprocessing_sha256"] = canonical_hash(params["preprocessing"])
            if pred["status"] == "success":
                if arm.startswith("EG-"):
                    runs[arm] = c4._eg_run(store, pred, fit["run_id"], split_seed, test, diag)
                else:
                    c5._prediction_state(store, pred, fit, arm)
                    runs[arm] = reader._completed_run(store, pred, fit["run_id"], split_seed, *test)
            continue
        outputs[arm] = output
        if output is not None:
            runs[arm] = replace(c5._run(item, output["test"], test, method), block_id=split_seed)

    for arm, item in inputs.items():
        if arm.endswith(("-LR", "-RF")) and item["fit_status"] == "success":
            family = arm.split("-")[1]
            digest = item["preprocessing_sha256"]
            if preprocessors.setdefault(family, digest) != digest:
                raise ValueError(f"{arm} {split_seed}: preprocessing differs within C4 family")
    for t, node in guards.items():
        item, fields = c7._guard_record(store, M0, t, node, rows[node["node_id"]], population["validation"],
                                        sources, outputs, roots, failures)
        arm = item["system"]
        item["split_seed"] = split_seed
        inputs[arm] = item
        if fields is not None:
            runs[arm] = replace(c5._run(item, fields, test, None), block_id=split_seed)
    completed = {a: i["prediction_run_id"] for a, i in inputs.items() if i["prediction_status"] == "completed"}
    if len(inputs) != 32 or completed != {a: r.run_id for a, r in runs.items()}:
        raise ValueError(f"COMPAS {split_seed}: B runs disagree with the main-family receipts")
    return runs, inputs


def iter_b_blocks(store):
    """Yield split seed, completed runs by system, all receipts by system and the split binding.

    The prediction block ID is the split seed. All training assignments remain m0.
    The D21 test restriction is deliberately applied downstream of every verification.
    """
    store = Path(store)
    blocks, rows, kinds, roots, failures, manifest_id, ledger_sha = _receipts(store)
    data = load_dataset("compas", root=ROOT)
    for name, digest in data.metadata["source_sha256"].items():
        source = ROOT / "data/sources" / name
        progress.require(sha256_file(source) == digest, source, "source differs from the registered split")
    eg_source = classical._check_eg_source()
    for split_seed, (pairs, guards, context) in blocks.items():
        population = _population(data, split_seed, context)
        runs, inputs = _read_block(store, split_seed, pairs, guards, rows, kinds, roots, failures, population, eg_source)
        binding = {"manifest_id": manifest_id, "gates_sha256": ledger_sha,
                   "split_manifest_id": context["split_manifest_id"], "split_sha256": context["split_file_sha256"],
                   "test_rows": len(population["test"][0]), "test_entities": len(set(population["test"][3]))}
        yield split_seed, runs, inputs, binding
