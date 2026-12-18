"""Binary endpoint calculations for batches of resampled row multiplicities.

Endpoint names and undefined-value conventions follow research.evaluation.
The caller can count NaN estimates before serializing intervals and diagnostics.
"""
from __future__ import annotations

import numpy as np

from research.evaluation import SCORE_SEMANTICS, _binary_array


COUNTS = ("n", "true_positive", "true_negative", "false_positive", "false_negative",
          "actual_favorable", "actual_adverse", "predicted_favorable", "predicted_adverse")
RATES = ("selection_rate", "favorable_prevalence", "true_positive_rate", "false_positive_rate")
METRICS = ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "specificity",
           "adverse_precision", "adverse_recall", "auroc", "average_precision", "brier_score")
FAIRNESS = ("spd", "di", "log_di", "aod", "eod", "tpr_gap", "fpr_gap", "equalized_odds_gap")
PREFIXES = ("", "group_0.", "group_1.")
ALL_ENDPOINTS = tuple(prefix + name for prefix in PREFIXES for name in (*COUNTS, *RATES, *METRICS)) + FAIRNESS


def _ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full(denominator.shape, np.nan),
                     where=denominator > 0)


def _decision_endpoints(tp, tn, fp, fn):
    favorable, adverse = tp + fn, tn + fp
    selected, rejected = tp + fp, tn + fn
    total = favorable + adverse
    tpr, fpr = _ratio(tp, favorable), _ratio(fp, adverse)
    specificity = _ratio(tn, adverse)
    return {"n": total, "true_positive": tp, "true_negative": tn, "false_positive": fp,
            "false_negative": fn, "actual_favorable": favorable, "actual_adverse": adverse,
            "predicted_favorable": selected, "predicted_adverse": rejected,
            "selection_rate": _ratio(selected, total), "favorable_prevalence": _ratio(favorable, total),
            "true_positive_rate": tpr, "false_positive_rate": fpr,
            "accuracy": _ratio(tp + tn, total), "balanced_accuracy": (tpr + specificity) / 2,
            "precision": _ratio(tp, selected), "recall": tpr, "f1": _ratio(2 * tp, 2 * tp + fp + fn),
            "specificity": specificity, "adverse_precision": _ratio(tn, rejected),
            "adverse_recall": specificity}


class _ScoreOrder:
    """Fixed descending scores and tie boundaries for one run and subgroup."""

    def __init__(self, scores, truth, rows):
        self.rows = rows[np.argsort(scores[rows], kind="stable")[::-1]]
        ordered_scores = scores[self.rows]
        self.starts = np.r_[0, 1 + np.flatnonzero(ordered_scores[:-1] != ordered_scores[1:])]
        self.positive = truth[self.rows]

    def evaluate(self, weights, need_auc, need_ap):
        # Each tie contributes once to the precision-recall step and half
        # credit to positive-negative pairs with the same score for AUROC.
        ordered = np.ascontiguousarray(weights[:, self.rows])
        total = np.add.reduceat(ordered, self.starts, axis=1)
        positive = np.add.reduceat(ordered * self.positive, self.starts, axis=1)
        cumulative_positive = np.cumsum(positive, axis=1)
        positives = cumulative_positive[:, -1]
        result = {}
        if need_auc:
            negative = total - positive
            negatives = negative.sum(axis=1)
            concordant = (negative * (cumulative_positive - 0.5 * positive)).sum(axis=1)
            result["auroc"] = _ratio(concordant, positives * negatives)
        if need_ap:
            cumulative_total = np.cumsum(total, axis=1)
            precision = np.divide(cumulative_positive, cumulative_total, out=np.zeros_like(total),
                                  where=cumulative_total > 0)
            result["average_precision"] = _ratio((positive * precision).sum(axis=1), positives)
        return result


class BootstrapMetrics:
    """Cache one run's alignments and evaluate integer weights shaped (batch, rows)."""

    def __init__(self, y_true, groups, decisions, scores=None, score_semantics=None, endpoints=None):
        truth = _binary_array(y_true, "y_true")
        group = _binary_array(groups, "groups")
        predicted = _binary_array(decisions, "decisions")
        if not truth.size or truth.shape != group.shape or truth.shape != predicted.shape:
            raise ValueError("Truth, groups and decisions must have the same nonzero length")
        if scores is None:
            if score_semantics is not None:
                raise ValueError("Score semantics require supplied scores")
        else:
            scores = np.asarray(scores)
            if (score_semantics not in SCORE_SEMANTICS or scores.shape != truth.shape
                    or scores.dtype.kind not in "biuf" or not np.isfinite(scores).all()):
                raise ValueError("Scores must be finite aligned numbers with declared score semantics")
            scores = scores.astype(np.float64, copy=False)
            if score_semantics != "ranking_score" and ((scores < 0) | (scores > 1)).any():
                raise ValueError("Probability scores must lie in [0, 1]")
        self.endpoints = ALL_ENDPOINTS if endpoints is None else tuple(endpoints)
        if (not self.endpoints or len(set(self.endpoints)) != len(self.endpoints)
                or set(self.endpoints) - set(ALL_ENDPOINTS)):
            raise ValueError("Select one or more unique, known bootstrap endpoints")
        self.n_rows = truth.size
        self.confusion_rows = [
            [np.flatnonzero((group == value) & (truth == label) & (predicted == decision))
             for label, decision in ((1, 1), (0, 0), (0, 1), (1, 0))]
            for value in (0, 1)
        ]
        self.score_orders = {}
        self.brier_errors = {}
        self.requested_scores = {}
        block_rows = (np.arange(self.n_rows), np.flatnonzero(group == 0), np.flatnonzero(group == 1))
        for prefix, rows in zip(PREFIXES, block_rows):
            requested = {name for name in ("auroc", "average_precision", "brier_score")
                         if prefix + name in self.endpoints}
            self.requested_scores[prefix] = requested
            if scores is None or not rows.size:
                continue
            if requested & {"auroc", "average_precision"}:
                self.score_orders[prefix] = _ScoreOrder(scores, truth, rows)
            if "brier_score" in requested and score_semantics == "outcome_probability":
                self.brier_errors[prefix] = (rows, (scores[rows] - truth[rows]) ** 2)

    def evaluate(self, weights):
        weights = np.asarray(weights)
        if (weights.ndim != 2 or weights.shape[1] != self.n_rows or weights.dtype.kind not in "iu"
                or np.any(weights < 0)):
            raise ValueError("Weights must be a batch of aligned, nonnegative integer row multiplicities")
        # Floating arithmetic also avoids integer overflow in pair counts for AUROC.
        weights = weights.astype(np.float64, copy=False)
        group_counts = [np.stack([weights[:, rows].sum(axis=1) for rows in cells])
                        for cells in self.confusion_rows]
        blocks = [_decision_endpoints(*counts) for counts in (group_counts[0] + group_counts[1], *group_counts)]
        overall = {}
        undefined = np.full(weights.shape[0], np.nan)
        for prefix, block in zip(PREFIXES, blocks):
            requested = self.requested_scores[prefix]
            block.update(dict.fromkeys(requested, undefined))
            if prefix in self.score_orders:
                block.update(self.score_orders[prefix].evaluate(weights, "auroc" in requested,
                                                              "average_precision" in requested))
            if prefix in self.brier_errors:
                rows, errors = self.brier_errors[prefix]
                block["brier_score"] = _ratio((weights[:, rows] * errors).sum(axis=1), block["n"])
            overall.update((prefix + key, values) for key, values in block.items())
        group0, group1 = blocks[1:]
        tpr_gap = group0["true_positive_rate"] - group1["true_positive_rate"]
        fpr_gap = group0["false_positive_rate"] - group1["false_positive_rate"]
        di = _ratio(group0["selection_rate"], group1["selection_rate"])
        overall.update({"spd": group0["selection_rate"] - group1["selection_rate"], "di": di,
                        "log_di": np.log(di, out=np.full(di.shape, np.nan), where=di > 0),
                        "aod": (tpr_gap + fpr_gap) / 2, "eod": tpr_gap, "tpr_gap": tpr_gap,
                        "fpr_gap": fpr_gap, "equalized_odds_gap": np.maximum(np.abs(tpr_gap), np.abs(fpr_gap))})
        return {key: overall[key] for key in self.endpoints}
