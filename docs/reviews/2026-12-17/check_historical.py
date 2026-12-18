"""Recheck the three historical numeric exports from their five reported positions.

Uses a frequency table over the possible five-index bootstrap count vectors.
This checks the summary statistics, not the underlying fits or input labels.
"""
import csv
from collections import Counter
from pathlib import Path
import numpy as np


def check():
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(4000, spawn_key=(0,))))
    draws = rng.integers(5, size=(10000, 5))
    counts, repeats = np.unique(np.eye(5, dtype=int)[draws].sum(axis=1), axis=0, return_counts=True)
    for suffix in ("", "-changes", "-d18"):
        path = Path("paper/tables") / f"experiment-t2{suffix}.tsv"
        tally = Counter()
        with path.open(encoding="utf-8", newline="") as f:
            for j, row in enumerate(csv.DictReader(f, delimiter="\t"), 2):
                values = np.array([float(row[f"s{k}"] or "nan") for k in range(5)])
                valid = np.isfinite(values)
                n = int(valid.sum())
                assert n == int(row["metric_valid"]), j
                if n:
                    assert abs(float(row["mean"]) - values[valid].mean()) < 1e-9, j
                else:
                    assert not row["mean"], j
                if n > 1:
                    assert abs(float(row["sample_sd"]) - values[valid].std(ddof=1)) < 1e-9, j
                else:
                    assert not row["sample_sd"], j
                eligible = (counts[:, ~valid].sum(axis=1) == 0)
                draws_valid = int(repeats[eligible].sum())
                assert draws_valid == int(row["valid_replicates"]), j
                assert 10000 - draws_valid == int(row["undefined_replicates"]), j
                if n < 2 or (row["endpoint"] == "log_di" and n < 5):
                    scope = "unavailable"
                    assert not row["low_95"] and not row["high_95"], j
                else:
                    scope = "full" if n == 5 else "valid_only"
                    estimates = (counts[eligible][:, valid] @ values[valid]) / 5
                    order = estimates.argsort()
                    cdf = np.cumsum(repeats[eligible][order])
                    for name, q in (("low_95", .025), ("high_95", .975)):
                        pos = (draws_valid - 1) * q
                        lo, hi = order[np.searchsorted(cdf, [int(pos), int(np.ceil(pos))], side="right")]
                        expected = estimates[lo] + (pos - int(pos)) * (estimates[hi] - estimates[lo])
                        assert abs(expected - float(row[name])) < 1e-9, (j, name)
                assert row["interval_scope"] == scope, j
                tally[scope] += 1
        print(path.name, sum(tally.values()), dict(tally))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    check()
