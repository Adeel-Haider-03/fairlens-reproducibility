"""Pair raw CEO and TO predictions through the shared verified C5 parent."""
import numpy as np

from research.registry import CORE
from scripts import c5_predictions


C6_ARMS = {p.lower(): (f"CEO({p})", f"TO({p})") for p in CORE}
TRAINING_SEEDS = c5_predictions.TRAINING_SEEDS
CONTEXT = ("manifest_id", "gates_sha256", "split_manifest_id", "split_sha256", "test_rows", "test_entities")
PARENT_IDS = ("fit_node_id", "fit_run_id", "prediction_node_id", "prediction_run_id")


def _receipts_by_seed(inputs, arm):
    items = [i for i in inputs if i["system"] == arm]
    by_seed = {i["training_seed"]: i for i in items}
    if len(items) != len(by_seed) or by_seed.keys() != set(TRAINING_SEEDS):
        raise ValueError(f"{arm}: expected one receipt for each planned training seed")
    return by_seed


def _check_runs(arm, runs, receipts, semantics, population, test_rows):
    expected = {seed: i["prediction_run_id"] for seed, i in receipts.items() if i["prediction_status"] == "completed"}
    observed = {r.block_id: r.run_id for r in runs}
    if observed != expected or len(runs) != len(expected):
        raise ValueError(f"{arm}: completed prediction attempts disagree with C5 receipts")
    for r in runs:
        vectors = r.observation_ids, r.y_true, r.groups, r.entity_ids
        if (r.score_semantics != semantics or len(r.observation_ids) != test_rows
                or any(not np.array_equal(v, ref) for v, ref in zip(vectors, population))):
            raise ValueError(f"{arm} {r.block_id}: C6 test population or score semantics differ")


def _pair(dataset, tag, ceo, to):
    left, right = C6_ARMS[tag]
    parent = tag.upper()
    common = {name: ceo[4][name] for name in CONTEXT}
    if any(to[4][name] != value for name, value in common.items()):
        raise ValueError(f"{dataset} {tag}: C5 campaign or split bindings differ")
    source = {left: ceo, right: to}
    parent_receipts = _receipts_by_seed(ceo[4]["inputs"], parent)
    if parent_receipts != _receipts_by_seed(to[4]["inputs"], parent):
        raise ValueError(f"{dataset} {tag}: C5 comparisons refer to different parent attempts")
    # Either C5 child can fail on a seed. Their saved dependencies still identify
    # the common parent. All available prediction arrays must use its test order.
    reference = next(iter(ceo[3]), None)
    population = () if reference is None else (reference.observation_ids, reference.y_true,
                                               reference.groups, reference.entity_ids)
    inputs = []
    counts, stability, completed, child_records = {}, {}, {}, {}
    for method, arm in (("CEO", left), ("TO", right)):
        ds, c5_tag, child_runs, parent_runs, account = source[arm]
        if (ds != dataset or c5_tag != f"{method.lower()}-{tag}" or set(account["arms"]) != {arm, parent}
                or len(account["inputs"]) != 2 * len(TRAINING_SEEDS)):
            raise ValueError(f"{dataset} {tag}: unexpected C5 child or parent")
        children = _receipts_by_seed(account["inputs"], arm)
        for seed, child in children.items():
            base = parent_receipts[seed]
            if any(child["parent_" + k] != base[k] for k in PARENT_IDS):
                raise ValueError(f"{arm} {seed}: child does not use the shared parent fit and prediction")
            if child["fit_status"] == "success" and base["prediction_status"] != "completed":
                raise ValueError(f"{arm} {seed}: fitted child lacks a completed parent prediction")
        _check_runs(parent, parent_runs, parent_receipts, "outcome_probability", population, common["test_rows"])
        _check_runs(arm, child_runs, children, c5_predictions.SEMANTICS[method], population, common["test_rows"])
        items = [children[seed] for seed in TRAINING_SEEDS]
        inputs.extend(items)
        counts[arm] = c5_predictions._counts(items)
        if counts[arm] != account["arms"][arm]:
            raise ValueError(f"{arm}: failed, blocked or completed accounting differs from the C5 source")
        stability[arm] = account["seed_stability"][arm]
        completed[arm] = {r.block_id for r in child_runs}
        child_records[arm] = children
    for seed in TRAINING_SEEDS:
        a, b = child_records[left][seed], child_records[right][seed]
        if a["fit_status"] == b["fit_status"] == "success" and a["scored_validation_sha256"] != b["scored_validation_sha256"]:
            raise ValueError(f"{dataset} {tag} {seed}: children used different parent validation inputs")
    paired = sorted(completed[left] & completed[right])
    account = {**common, "arms": counts, "paired_seeds": paired, "excluded_seeds": sorted(set(TRAINING_SEEDS) - set(paired)),
               "inputs": inputs, "seed_stability": stability,
               "shared_parent": {"system": parent, "inputs": [parent_receipts[s] for s in TRAINING_SEEDS]}}
    return dataset, tag, ceo[2], to[2], account


def iter_c6_pairs(store, datasets=c5_predictions.reader.DATASETS, tags=None):
    """Yield independently completed children and accounting for matched CEO-minus-TO estimation."""
    datasets = tuple(datasets)
    tags = tuple(C6_ARMS if tags is None else tags)
    if not tags or len(set(tags)) != len(tags) or set(tags) - set(C6_ARMS):
        raise ValueError(f"Expected distinct C6 parent tags from {tuple(C6_ARMS)}")
    requested = [f"{method}-{tag}" for tag in tags for method in ("ceo", "to")]
    pairs = c5_predictions.iter_c5_pairs(store, datasets, tags=requested)
    for dataset in datasets:
        for tag in tags:
            ceo = next(pairs, None)
            to = next(pairs, None)
            if ceo is None or to is None:
                raise ValueError(f"{dataset} {tag}: missing registered C5 child comparison")
            yield _pair(dataset, tag, ceo, to)
    if next(pairs, None) is not None:
        raise ValueError("Unexpected C5 comparison after selected C6 parents")
