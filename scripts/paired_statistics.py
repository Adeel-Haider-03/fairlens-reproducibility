"""Conditional, pointwise uncertainty for saved FairLens predictions and metrics.

The prediction bootstrap supports a marginal mean or one left-minus-right
contrast. Matched blocks require an explicit shared block ID for each run.
The caller establishes the scientific basis for matching. This module never
infers a pair from a training seed or fits a model.
"""
from dataclasses import dataclass
from numbers import Integral, Real
from statistics import NormalDist

import numpy as np

from scripts.bootstrap_metrics import BootstrapMetrics
from scripts.verify_analysis_snapshot import verify_if_frozen


@dataclass(frozen=True)
class PredictionRun:
    run_id: object
    observation_ids: object
    y_true: object
    groups: object
    decisions: object
    block_id: object = None
    entity_ids: object = None
    scores: object = None
    score_semantics: str | None = None


def _integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _id(value):
    if isinstance(value, str) and value.strip():
        return str(value)
    if isinstance(value, Integral) and not isinstance(value, bool):
        return int(value)
    raise ValueError("IDs must be nonempty strings or integers")


def _order(key):
    return (isinstance(key, str), key)


def _vector(values, name, n):
    array = np.asarray(values)
    if array.ndim != 1 or len(array) != n:
        raise ValueError(f"{name} must be a one-dimensional vector with {n} entries")
    return array


def _identifiers(values, name):
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of IDs")
    return [_id(value) for value in values]


def _indexed_runs(runs, *, matched):
    indexed = {}
    ids = set()
    for run in runs:
        run_id = _id(run.run_id)
        key = _id(run.block_id) if matched else run_id
        if key in indexed or run_id in ids:
            raise ValueError("Duplicate run ID or matched block ID within an arm")
        indexed[key] = run
        ids.add(run_id)
    if not indexed:
        raise ValueError("Each arm requires at least one completed run")
    return indexed


def _paired_order(left, right, pairing):
    if pairing not in {"single", "independent", "matched"}:
        raise ValueError("Declare single, independent, or matched run resampling")
    if (right is None) != (pairing == "single"):
        raise ValueError("Single requires one arm; a contrast requires two arms")
    left_keys = sorted((_id(key) for key in left), key=_order)
    right_keys = [] if right is None else sorted((_id(key) for key in right), key=_order)
    if pairing == "matched" and left_keys != right_keys:
        raise ValueError("Matched arms require identical explicit block IDs")
    return left_keys, right_keys


def _align(runs, endpoints):
    canonical_ids = sorted(_identifiers(runs[0].observation_ids, "observation_ids"), key=_order)
    n = len(canonical_ids)
    id_set = set(canonical_ids)
    if not n or len(id_set) != n:
        raise ValueError("Expected unique, nonempty observation IDs")
    kernels = []
    for run in runs:
        ids = _identifiers(run.observation_ids, "observation_ids")
        offsets = {key: i for i, key in enumerate(ids)}
        if len(ids) != n or set(offsets) != id_set:
            raise ValueError("Runs must cover exactly the same unique observation IDs")
        order = [offsets[key] for key in canonical_ids]
        y = _vector(run.y_true, "y_true", n)[order]
        a = _vector(run.groups, "groups", n)[order]
        decisions = _vector(run.decisions, "decisions", n)[order]
        scores = None if run.scores is None else _vector(run.scores, "scores", n)[order]
        entities = None
        if run.entity_ids is not None:
            supplied = _identifiers(run.entity_ids, "entity_ids")
            if len(supplied) != n:
                raise ValueError("Expected one entity ID per observation")
            entities = [supplied[i] for i in order]
        if not kernels:
            truth, groups, entity_ids = y, a, entities
        elif not (np.array_equal(y, truth) and np.array_equal(a, groups) and entities == entity_ids):
            raise ValueError("Labels, groups, and entity IDs must agree after observation-ID alignment")
        kernels.append(BootstrapMetrics(y, a, decisions, scores, run.score_semantics, endpoints))
    return kernels, truth, groups, entity_ids


class _TestSample:
    """Represent a shared test draw by integer multiplicities in canonical row order."""

    def __init__(self, truth, groups, entities, combined, row_seed):
        cells = 2 * groups.astype(np.intp) + truth.astype(np.intp)
        self.cells = cells
        n = len(cells)
        observed = np.bincount(cells, minlength=4)
        self.low = observed.copy()
        self.high = observed.copy()
        self.observed = observed
        self.clustered = entities is not None and len(set(entities)) < n
        if self.clustered:
            units = {key: i for i, key in enumerate(sorted(set(entities), key=_order))}
            self.row_unit = np.array([units[key] for key in entities], dtype=np.intp)
            n_units = len(units)
        else:
            self.row_unit = np.arange(n)
            n_units = n
        unit_cells = np.zeros((n_units, 4), dtype=np.int64)
        np.add.at(unit_cells, (self.row_unit, cells), 1)
        self.unit_cells = unit_cells
        homogeneous = np.all((unit_cells > 0).sum(axis=1) == 1)
        if homogeneous:
            strata = [np.flatnonzero(unit_cells[:, i]) for i in range(4)]
        else:
            strata = [np.arange(n_units)]
        self.strata = [indices for indices in strata if indices.size]
        self.random = [np.random.default_rng(s) for s in row_seed.spawn(len(self.strata))]
        self.probabilities = [np.full(indices.size, 1 / indices.size) for indices in self.strata]
        self.unit = ("entity" if self.clustered else "row") if combined else "fixed"
        self.stratification = ("A_x_y" if homogeneous else "none") if combined else "fixed"
        self.row_counts_may_vary = bool(combined and self.clustered and any(
            np.any(unit_cells[indices] != unit_cells[indices[0]]) for indices in self.strata))
        self.drawn = False

    def draw(self, size):
        counts = np.empty((size, len(self.unit_cells)), dtype=np.int64)
        for rng, indices, probabilities in zip(self.random, self.strata, self.probabilities):
            counts[:, indices] = rng.multinomial(indices.size, probabilities, size=size)
        if self.row_counts_may_vary:
            row_counts = counts @ self.unit_cells
            low, high = row_counts.min(axis=0), row_counts.max(axis=0)
            if self.drawn:
                low, high = np.minimum(self.low, low), np.maximum(self.high, high)
            self.low, self.high = low, high
        self.drawn = True
        return counts[:, self.row_unit] if self.clustered else counts

    def describe(self):
        return {"unit": self.unit, "stratification": self.stratification,
                "observation_count": len(self.cells), "distinct_sampling_units": len(self.unit_cells),
                "cell_order": ["A0_y0", "A0_y1", "A1_y0", "A1_y1"],
                "observed_row_counts": self.observed.tolist(),
                "row_counts_may_vary": self.row_counts_may_vary,
                "min_replicate_row_counts": self.low.tolist(), "max_replicate_row_counts": self.high.tolist()}


def _run_draws(rng, size, replicates):
    return rng.integers(size, size=(replicates, size))


def _streams(replicates, seed):
    _integer(replicates, "replicates", 1)
    _integer(seed, "seed", 0)
    return np.random.SeedSequence(seed).spawn(3)


def _plan(left_count, right_count, pairing, replicates, seed):
    lseed, rseed, row_seed = _streams(replicates, seed)
    left = _run_draws(np.random.default_rng(lseed), left_count, replicates)
    right = None
    if pairing == "matched":
        right = left
    elif pairing == "independent":
        right = _run_draws(np.random.default_rng(rseed), right_count, replicates)
    return left, right, row_seed


def _aggregate(left, right, pairing):
    if pairing == "single":
        return np.mean(left, axis=-1)
    if pairing == "matched":
        return np.mean(left - right, axis=-1)
    return np.mean(left, axis=-1) - np.mean(right, axis=-1)


def _summary(estimate, draws, *, log_di=False):
    finite = draws[np.isfinite(draws)]
    partial = len(finite) != len(draws) or not np.isfinite(estimate)
    bounds = None
    if len(finite) and not (log_di and partial):
        bounds = np.quantile(finite, [.025, .975], method="linear").tolist()
    return {"estimate": float(estimate) if np.isfinite(estimate) else None,
            "interval": None if partial else bounds, "valid_only_interval": bounds,
            "valid_replicates": len(finite), "undefined_replicates": len(draws) - len(finite)}


def _header(pairing, replicates, seed):
    return {"pairing": pairing, "contrast": "single_mean" if pairing == "single" else "left_minus_right",
            "replicates": int(replicates), "seed": int(seed), "confidence_level": .95,
            "interval_method": "pointwise percentile, linear interpolation", "rng": "NumPy PCG64",
            "undefined_policy": "Any undefined sampled run invalidates that replicate. A partial set only supports a labelled valid-only interval. Log-DI requires all rates positive."}


def _di_cases(by_run):
    rate0, rate1 = (np.stack([run[f"group_{group}.selection_rate"] for run in by_run], axis=1)
                    for group in (0, 1))
    return {"missing_group": ~(np.isfinite(rate0) & np.isfinite(rate1)),
            "zero_over_positive": (rate0 == 0) & (rate1 > 0),
            "positive_over_zero": (rate0 > 0) & (rate1 == 0),
            "zero_over_zero": (rate0 == 0) & (rate1 == 0)}


def bootstrap_runs(left, right=None, *, pairing, view, replicates=10_000, seed=4000, endpoints=None):
    """Bootstrap per-run metric means or differences, conditional on the declared design.

    Fixed-test draws resample runs only. Combined draws use one common set of
    row/entity multiplicities across all runs in a replicate. Whole entities
    are drawn whenever an entity ID repeats; mixed-cell entities stay intact.
    """
    verify_if_frozen()
    if view not in {"fixed_test", "combined"}:
        raise ValueError("Select fixed_test or combined uncertainty")
    left = _indexed_runs(left, matched=pairing == "matched")
    right = None if right is None else _indexed_runs(right, matched=pairing == "matched")
    lkeys, rkeys = _paired_order(left, right, pairing)
    if pairing == "independent" and set(lkeys).intersection(rkeys):
        raise ValueError("Independent arms cannot contain the same run identity")
    ordered = [left[key] for key in lkeys] + [right[key] for key in rkeys]
    ldraws, rdraws, row_seed = _plan(len(lkeys), len(rkeys), pairing, replicates, seed)
    endpoints = None if endpoints is None else tuple(endpoints)
    track_di = endpoints is None or bool({"di", "log_di"}.intersection(endpoints))
    metric_names = endpoints
    if endpoints is not None and track_di:
        metric_names = endpoints + tuple(name for name in ("group_0.selection_rate", "group_1.selection_rate")
                                         if name not in endpoints)
    kernels, truth, groups, entities = _align(ordered, metric_names)
    test = _TestSample(truth, groups, entities, view == "combined", row_seed)
    observed_weights = np.ones((1, len(truth)), dtype=np.int64)
    observed = [kernel.evaluate(observed_weights) for kernel in kernels]
    all_draws = {key: np.empty(replicates) for key in (observed[0] if endpoints is None else endpoints)}
    estimates = {}
    for key in all_draws:
        values = np.array([arm[key][0] for arm in observed])
        estimates[key] = _aggregate(values[:len(lkeys)], values[len(lkeys):], pairing)
    di_cases = None
    if track_di:
        di_cases = {case: {"observed_run_count": int(mask.sum()), "replicates_with_any_sampled_run": 0}
                    for case, mask in _di_cases(observed).items()}
    batch_size = min(64, max(1, 262144 // len(truth))) if view == "combined" else max(1, 262144 // len(kernels))
    for start in range(0, replicates, batch_size):
        stop = min(start + batch_size, replicates)
        length = stop - start
        selection = slice(start, stop)
        by_run = observed
        if view == "combined":
            weights = test.draw(length)
            by_run = [kernel.evaluate(weights) for kernel in kernels]
        if track_di:
            sampled_indices = ldraws[selection] if rdraws is None else np.concatenate(
                (ldraws[selection], len(lkeys) + rdraws[selection]), axis=1)
            for case, mask in _di_cases(by_run).items():
                mask = np.broadcast_to(mask, (length, len(kernels)))
                has_case = np.take_along_axis(mask, sampled_indices, axis=1).any(axis=1)
                di_cases[case]["replicates_with_any_sampled_run"] += int(has_case.sum())
        for key, output in all_draws.items():
            values = np.stack([run[key] for run in by_run], axis=1)
            values = np.broadcast_to(values, (length, len(kernels)))
            lvalues = np.take_along_axis(values[:, :len(lkeys)], ldraws[selection], axis=1)
            rvalues = None if rdraws is None else np.take_along_axis(
                values[:, len(lkeys):], rdraws[selection], axis=1)
            output[selection] = _aggregate(lvalues, rvalues, pairing)
    results = {key: _summary(estimates[key], values, log_di=key == "log_di") for key, values in all_draws.items()}
    return {**_header(pairing, replicates, seed), "view": view, "test_resampling": test.describe(),
            "left_run_ids": [_id(left[key].run_id) for key in lkeys],
            "right_run_ids": [_id(right[key].run_id) for key in rkeys],
            "matched_block_ids": lkeys if pairing == "matched" else None,
            "di_rate_cases": di_cases, "endpoints": results}


def _scalar(value):
    if value is None:
        return np.nan
    if not isinstance(value, Real) or isinstance(value, bool) or not np.isfinite(value):
        raise ValueError("Use a finite numeric metric or None for undefined")
    return float(value)


def bootstrap_scalar_runs(left, right=None, *, pairing, replicates=10_000, seed=4000, log_di=False):
    """Resample saved scalar metrics indexed by run IDs or deliberate matched block IDs."""
    verify_if_frozen()
    lkeys, rkeys = _paired_order(left, right, pairing)
    if not lkeys or (right is not None and not rkeys):
        raise ValueError("Each arm requires at least one metric")
    lvalues = np.array([_scalar(left[key]) for key in lkeys])
    rvalues = None if right is None else np.array([_scalar(right[key]) for key in rkeys])
    ldraws, rdraws, _ = _plan(len(lkeys), len(rkeys), pairing, replicates, seed)
    estimate = _aggregate(lvalues, rvalues, pairing)
    draws = _aggregate(lvalues[ldraws], None if rvalues is None else rvalues[rdraws], pairing)
    return {**_header(pairing, replicates, seed), **_summary(estimate, draws, log_di=log_di),
            "resampling_unit": "matched block" if pairing == "matched" else "run"}


def bootstrap_split_differences(left, right, *, replicates=10_000, seed=4000, log_di=False):
    """Resample paired split differences, conditional on this dataset's partition mechanism."""
    result = bootstrap_scalar_runs(left, right, pairing="matched", replicates=replicates, seed=seed, log_di=log_di)
    differences = {}
    for key in sorted(left, key=_order):
        difference = _scalar(left[key]) - _scalar(right[key])
        differences[key] = float(difference) if np.isfinite(difference) else None
    return {**result, "resampling_unit": "split", "conditioning": "finite dataset and partition mechanism",
            "split_differences": differences}


def describe_runs(values, *, attempted=None):
    """Finite, metric-valid runs supply descriptives. None denotes a completed but undefined metric."""
    verify_if_frozen()
    values = np.array([_scalar(value) for value in values])
    n = len(values)
    attempted = n if attempted is None else _integer(attempted, "attempted", n)
    finite = values[np.isfinite(values)]
    quantiles = np.quantile(finite, [.025, .5, .975], method="linear").tolist() if len(finite) else [None] * 3
    return {"attempted": attempted, "completed": n, "failed": attempted-n, "metric_valid": len(finite),
            "completed_metric_undefined": n-len(finite), "conditioning": "completed metric-valid runs",
            "mean": float(finite.mean()) if len(finite) else None,
            "sample_sd": float(finite.std(ddof=1)) if len(finite) > 1 else None, "median": quantiles[1],
            "empirical_quantiles": dict(zip(["0.025", "0.5", "0.975"], quantiles))}


def wilson_interval(successes, trials):
    """Pointwise two-sided 95% Wilson score interval for independent Bernoulli trials."""
    verify_if_frozen()
    trials = _integer(trials, "trials", 0)
    successes = _integer(successes, "successes", 0)
    if successes > trials:
        raise ValueError("successes exceeds trials")
    if not trials:
        return None
    z = NormalDist().inv_cdf(.975)
    p = successes / trials
    denominator = 1 + z**2 / trials
    center = (p + z**2 / (2 * trials)) / denominator
    half = z * np.sqrt(p*(1-p)/trials + z**2/(4*trials**2)) / denominator
    return [0.0 if successes == 0 else float(center-half),
            1.0 if successes == trials else float(center+half)]
