"""Experiment A marginal predictions and matched training seeds for Figure F1."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np

from scripts import c5_predictions as c5, c6_predictions as c6, c7_predictions as c7
from scripts import campaign_predictions as reader, reliability_a, reproduce


SEEDS = tuple(reader.TRAINING_SEEDS)
PAIRS = {(c, t): reproduce.arm_labels(c, t)[0] for c, tags in reliability_a.TAGS.items() for t in tags}
SYSTEMS = {name for arms in PAIRS.values() for name in arms}


def _signature(run, name, population):
    """Compare held-out observations in order. Keep only vector hashes between contrasts."""
    if any(not np.array_equal(getattr(run, k), ref) for k, ref in population.items()):
        raise ValueError(f"{name}: different F1 test population")
    semantics = "decision_probability" if name.startswith(("TO(", "EG-")) else "outcome_probability"
    scores = np.asarray(run.scores, dtype=np.float64)
    decisions = np.asarray(run.decisions)
    if (run.score_semantics != semantics or scores.shape != population["y_true"].shape
            or decisions.shape != scores.shape or not np.isin(decisions, [0, 1]).all()
            or not np.all((0 <= scores) & (scores <= 1))
            or semantics == "outcome_probability" and not np.array_equal(decisions, scores >= .5)):
        raise ValueError(f"{name}: invalid F1 decisions, scores or semantics")
    return sha256(scores.tobytes()).digest(), sha256(decisions.astype(np.int8).tobytes()).digest()


def _check_counts(name, receipts, counts):
    expected = c5._counts(list(receipts.values()))
    # C1–C4 predate explicit blocked-fit and attempted columns.
    if (not {"planned", "completed", "failed", "blocked", "failed_fits"} <= counts.keys()
            or any(expected[k] != counts[k] for k in expected.keys() & counts.keys())
            or sum(expected[k] for k in ("completed", "failed", "blocked")) != len(SEEDS)):
        raise ValueError(f"{name}: inconsistent F1 stage counts")


def _check_stability(name, signatures, evidence):
    n = len(signatures)
    scores = len({v[0] for v in signatures.values()})
    labels = len({v[1] for v in signatures.values()})
    if (evidence["training_seeds_observed"], evidence["distinct_score_vectors"],
            evidence["distinct_decision_vectors"]) != (n, scores, labels):
        raise ValueError(f"{name}: F1 observed vector counts differ from evidence")
    if evidence["training_seed_insensitivity_verified"] and not (
            name.rstrip(")").endswith("-LR") and n == len(SEEDS) and scores == labels == 1
            and evidence["path_evidence"] and evidence["sources"]):
        raise ValueError(f"{name}: unverified training-seed insensitivity")


class _Inventory:
    """Merge independently verified reads of a shared system without changing original receipts."""

    def __init__(self, dataset, attempts):
        self.dataset, self.attempts = dataset, attempts
        self.binding, self.population = None, None
        self.receipts, self.signatures, self.stability = {}, {}, {}
        self.seen = set()

    def _merge(self, name, seed, item):
        if item["system"] != name or item["training_seed"] != seed:
            raise ValueError(f"{name} {seed}: incorrect F1 assignment")
        if name.startswith("Guard["):
            if (item["policy_run_id"] != item["prediction_run_id"]
                    or item["policy_node_id"] != item["prediction_node_id"] or "fit_run_id" in item):
                raise ValueError(f"{name} {seed}: incompatible policy receipt")
        else:
            if item["fit_status"] == "failed" and item["prediction_status"] != "blocked":
                raise ValueError(f"{name} {seed}: prediction not blocked after failed fit")
        for stage in ("prediction", "fit") if not name.startswith("Guard[") else ("prediction",):
            assignment = (self.dataset, name, seed, stage)
            for field in ("node_id", "run_id"):
                key = field, item[f"{stage}_{field}"]
                if self.attempts.setdefault(key, assignment) != assignment:
                    raise ValueError(f"{name} {seed}: F1 attempt reused under another assignment")
        known = self.receipts.setdefault((name, seed), {})
        if any(known[k] != item[k] for k in known.keys() & item.keys()):
            raise ValueError(f"{name} {seed}: conflicting F1 receipts")
        known.update(deepcopy(item))

    def _arm(self, name, runs, account):
        items = c6._receipts_by_seed(account["inputs"], name)
        _check_counts(name, items, account["arms"][name])
        completed = {s: i["prediction_run_id"] for s, i in items.items() if i["prediction_status"] == "completed"}
        if len(runs) != len(completed) or {r.block_id: r.run_id for r in runs} != completed:
            raise ValueError(f"{name}: F1 outputs disagree with the completed seeds")
        for seed, item in items.items():
            self._merge(name, seed, item)
        vectors = {}
        for run in runs:
            if self.population is None:
                self.population = {k: np.asarray(getattr(run, k)).copy()
                                   for k in ("observation_ids", "entity_ids", "y_true", "groups")}
                n = account["test_rows"]
                if (any(v.shape != (n,) for v in self.population.values())
                        or len(set(run.observation_ids)) != n or len(set(run.entity_ids)) != account["test_entities"]):
                    raise ValueError(f"{name}: invalid F1 test row or entity count")
            vectors[run.block_id] = _signature(run, name, self.population)
        if self.signatures.setdefault(name, vectors) != vectors:
            raise ValueError(f"{name}: F1 vectors changed across comparisons")
        if "seed_stability" in account:
            evidence = account["seed_stability"][name]
            _check_stability(name, vectors, evidence)
            if self.stability.setdefault(name, deepcopy(evidence)) != evidence:
                raise ValueError(f"{name}: conflicting F1 seed evidence")
        return items

    def _guard(self, name, items, account):
        threshold = int(name[6:-1])
        if c7._policy_summary(threshold, list(items.values())) != account["policy"]:
            raise ValueError(f"{name}: inconsistent F1 guard summary")
        sources = account["policy_sources"]
        if set(sources) != {c7.CANDIDATE, c7.FALLBACK}:
            raise ValueError(f"{name}: incorrect guard sources")
        by_source = {n: c6._receipts_by_seed(rows, n) for n, rows in sources.items()}
        for seed, item in items.items():
            if item["threshold"] != threshold or item["selected_role"] not in ("candidate", "fallback"):
                raise ValueError(f"{name} {seed}: wrong guard threshold or role")
            for role, source in (("candidate", c7.CANDIDATE), ("fallback", c7.FALLBACK)):
                source_item = by_source[source][seed]
                self._merge(source, seed, source_item)
                if (item[role + "_run_id"] != source_item["prediction_run_id"]
                        or item[role + "_node_id"] != source_item["prediction_node_id"]):
                    raise ValueError(f"{name} {seed}: F1 guard source differs")
            selected = c7.CANDIDATE if item["selected_role"] == "candidate" else c7.FALLBACK
            if (item["selected_run_id"] != by_source[selected][seed]["prediction_run_id"]
                    or item["selected_node_id"] != by_source[selected][seed]["prediction_node_id"]
                    or self.signatures[name].get(seed) != self.signatures[selected].get(seed)):
                raise ValueError(f"{name} {seed}: F1 guard output differs from selected source")

    def check(self, contrast, tag, left, right, account):
        key = (contrast, tag)
        if key not in PAIRS or key in self.seen:
            raise ValueError(f"{self.dataset}: duplicate or unknown F1 comparison {key}")
        self.seen.add(key)
        names = PAIRS[key]
        binding = {k: account[k] for k in c6.CONTEXT}
        if self.binding is None:
            self.binding = binding
        if (binding != self.binding or account["arms"].keys() != set(names)
                or len(account["inputs"]) != 2 * len(SEEDS)):
            raise ValueError(f"{self.dataset} {key}: F1 split or arm inventory differs")
        first, second = (self._arm(n, runs, account) for n, runs in zip(names, (left, right)))
        paired = self.signatures[names[0]].keys() & self.signatures[names[1]].keys()
        if sorted(paired) != account["paired_seeds"] or sorted(set(SEEDS) - paired) != account["excluded_seeds"]:
            raise ValueError(f"{self.dataset} {key}: inconsistent F1 matched inventory")
        if contrast == "C7":
            self._guard(names[0], first, account)
        if contrast in ("C5", "C6"):
            base = names[1] if contrast == "C5" else account["shared_parent"]["system"]
            parents = second if contrast == "C5" else c6._receipts_by_seed(account["shared_parent"]["inputs"], base)
            for seed, parent in parents.items():
                self._merge(base, seed, parent)
                for child in [first[seed]] if contrast == "C5" else [first[seed], second[seed]]:
                    if any(child["parent_" + k] != parent[k] for k in c7.PARENT_IDS):
                        raise ValueError(f"{self.dataset} {key}: F1 parent lineage differs")


def iter_pairs(store, datasets=reader.DATASETS):
    """Yield dataset, contrast, tag, both full marginal run lists and original account.

    Use the reliability reader order so C6 shares C5's exact predictions and
    both C7 sources have already been checked against their other comparisons.
    """
    store, datasets = Path(store), tuple(datasets)
    if not datasets or len(set(datasets)) != len(datasets) or set(datasets) - set(reader.DATASETS):
        raise ValueError(f"Expected distinct datasets from {reader.DATASETS}")
    attempts = {}
    inventory = {ds: _Inventory(ds, attempts) for ds in datasets}
    for contrast, (ds, tag, left, right, account) in reliability_a.comparisons(store, datasets):
        if ds not in inventory:
            raise ValueError(f"Unexpected F1 dataset {ds}")
        inventory[ds].check(contrast, tag, left, right, account)
        yield ds, contrast, tag, left, right, account
    if (len(PAIRS) != 39 or len(SYSTEMS) != 32 or len(attempts) != 2 * 60 * len(SEEDS) * len(datasets)
            or any(i.seen != PAIRS.keys() or i.signatures.keys() != SYSTEMS for i in inventory.values())):
        raise ValueError("Incomplete F1 comparison or attempt inventory")
