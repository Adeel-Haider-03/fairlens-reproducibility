"""Replay the two co-primary combined bootstrap intervals against the linked Experiment A estimates.

The registered test draw stream is the same for every comparison on a dataset.
Reusing it allows a check of all 39 comparisons without rerunning the ranking metrics.
The published bounds still come directly from each original C1–C7 report.
"""
import numpy as np

from scripts import paired_statistics as stats
from scripts.bootstrap_metrics import _ratio


BA, GAP = "balanced_accuracy", "equalized_odds_gap"
REPLICATES, SEED = 10000, 4000


def _batch(weights, cells, labels):
    """One exact confusion count per draw, A×y cell and distinct decision vector."""
    totals, favorable = [], []
    for cell in range(4):
        rows = cells == cell
        w = weights[:, rows].astype(np.float64)
        totals.append(w.sum(axis=1, keepdims=True))
        # All entries and sums are integers far below the exact binary64 limit.
        favorable.append(w @ labels[rows])
    fp0, tp0, fp1, tp1 = favorable
    neg0, pos0, neg1, pos1 = totals
    tpr = _ratio(tp0 + tp1, np.broadcast_to(pos0 + pos1, tp0.shape))
    tnr = _ratio(neg0 + neg1 - fp0 - fp1, np.broadcast_to(neg0 + neg1, tp0.shape))
    f0, t0, f1, t1 = (_ratio(v, np.broadcast_to(total, v.shape)) for v, total in zip(favorable, totals))
    return {BA: (tpr + tnr) / 2, GAP: np.maximum(np.abs(t0 - t1), np.abs(f0 - f1))}


class CombinedCheck:
    """Hold one copy of each observed decision vector. Keep the original seed and arm identities."""

    def __init__(self):
        self.index = {}
        self.vectors = {}
        self.order = None

    def add(self, name, runs):
        # The prediction reader has already checked identical row order across arms.
        for r in runs:
            if self.order is None:
                self.order = np.array(sorted(range(len(r.observation_ids)),
                                             key=lambda j: stats._order(r.observation_ids[j])))
                self.truth = np.asarray(r.y_true)[self.order]
                self.groups = np.asarray(r.groups)[self.order]
                self.entities = None if r.entity_ids is None else np.asarray(r.entity_ids)[self.order].tolist()
            vector = np.asarray(r.decisions, dtype=np.uint8)[self.order].tobytes()
            column = self.vectors.setdefault(vector, len(self.vectors))
            if self.index.setdefault((name, r.block_id), column) != column:
                raise ValueError(f"{name} {r.block_id}: inconsistent F1 decisions")

    def _metrics(self, replicates, batch_size):
        labels = np.stack([np.frombuffer(v, dtype=np.uint8) for v in self.vectors], axis=1).astype(float)
        _, _, stream = stats._streams(replicates, SEED)
        test = stats._TestSample(self.truth, self.groups, self.entities, True, stream)
        metrics = {k: np.empty((replicates, len(self.vectors))) for k in (BA, GAP)}
        for start in range(0, replicates, batch_size):
            end = min(replicates, start + batch_size)
            batch = _batch(test.draw(end-start), test.cells, labels)
            for key in metrics:
                metrics[key][start:end] = batch[key]
        return metrics, test.describe()

    def check(self, comparisons, *, replicates=REPLICATES, batch_size=256):
        metrics, design = self._metrics(replicates, batch_size)
        draws = {}
        for row in comparisons:
            paired = row["paired_seeds"]
            n = len(paired)
            if n < 2:
                continue
            if row["test_resampling"]["combined"] != design:
                raise ValueError("Combined test population or sampling units disagree with A")
            if n not in draws:
                draws[n] = stats._plan(n, n, "matched", replicates, SEED)[0]
            cols = [np.array([self.index[row[side], s] for s in paired])[draws[n]] for side in ("left", "right")]
            for key, data in metrics.items():
                left, right = (np.take_along_axis(data, indices, axis=1) for indices in cols)
                values = stats._aggregate(left, right, "matched")
                expected = row["endpoints"][key]["combined"]
                result = stats._summary(expected["estimate"], values)
                if expected != result:
                    raise ValueError(f"Combined interval replay disagrees for {row['contrast']} {row['tag']} {key}")
        return len(self.vectors)
