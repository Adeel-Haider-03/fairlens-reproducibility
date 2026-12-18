"""Sufficient frozen decision state for the *saved* validation/test observations.

No fitted Python objects or pickle files are loaded. EG and TO use their saved
positive-decision PMFs; CEO retains both raw mixing/base rates and parent scores.
This is prediction-only replay on fixed observations, not inference on new rows.
The full-recipe audit compares replay with the installed upstream algorithms.
"""
import numpy as np

from research.methods.base import PredictionOutput, check_seed


def decision_state(system, diagnostics):
    if system == "CEO":
        return {"schema_version": 1, "kind": "ceo", "mix_rates": diagnostics["mix_rates"],
                "base_rates": diagnostics["base_rates"], "rng": "numpy.RandomState; group0 then group1; <="}
    if system == "TO" or system.startswith("EG-"):
        return {"schema_version": 1, "kind": "bernoulli", "rng": "numpy.RandomState; probability >= uniform"}
    return {"schema_version": 1, "kind": "deterministic"}


def replay(state, arrays, partition, seed, semantics):
    check_seed(seed, "prediction_seed")
    groups = arrays[f"{partition}_groups"]
    scores = arrays[f"{partition}_scores"].copy()
    extra = {}
    if state["kind"] == "deterministic":
        labels = arrays[f"{partition}_labels"].copy()
    elif state["kind"] == "bernoulli":
        labels = (scores >= np.random.RandomState(seed).rand(len(scores))).astype(int)
    elif state["kind"] == "ceo":
        scores = arrays[f"{partition}_extra_parent_scores"].copy()
        extra["parent_scores"] = scores.copy()
        rng = np.random.RandomState(seed)
        mix = np.array([float(state["mix_rates"][str(g)]) for g in groups])
        base = np.array([float(state["base_rates"][str(g)]) for g in groups])
        for group in (0, 1):
            rows = np.flatnonzero(groups == group)
            chosen = rng.random(len(rows)) <= float(state["mix_rates"][str(group)])
            scores[rows[chosen]] = float(state["base_rates"][str(group)])
        if np.isfinite(mix).all() and ((mix >= 0) & (mix <= 1)).all():
            extra["decision_probabilities"] = (1-mix)*(extra["parent_scores"] >= .5) + mix*(base >= .5)
        labels = (scores >= .5).astype(int)
    else:
        raise ValueError("Unknown frozen prediction state")
    return PredictionOutput(labels, scores, semantics, extra).validate(len(groups))
