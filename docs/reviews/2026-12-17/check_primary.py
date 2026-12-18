"""Review the published A/B main contrasts from their saved test labels.

Run from the FairLearn root with the reference Python and the private campaign store.
This reads the reported run assignments but computes the differences independently.
It does not test training, the choice of split or model lineage.
"""
import csv
import io
import json
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np

TABLES = Path("paper/tables")
STORE = Path("artifacts/campaign")
ENDPOINTS = ("balanced_accuracy", "equalized_odds_gap")
TOL = 1e-12
checked_files = set()
draws = {}


def recompute(record, cohort, labels, key):
    if record["prediction_status"] == "blocked":
        assert "predictions_sha256" not in record
        return None
    assert record["prediction_status"] == "completed"
    path = STORE / record["prediction_run_id"] / "predictions.npz"
    payload = path.read_bytes()
    assert sha256(payload).hexdigest() == record["predictions_sha256"]
    checked_files.add(path)
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        y, a, pred, ids = (data["test_" + k].reshape(-1) for k in ("y_true", "groups", "labels", "sample_ids"))
    if not cohort:
        cohort.extend((y, a, ids))
    assert all(np.array_equal(x, z) for x, z in zip((y, a, ids), cohort))
    assert all(np.isin(x, [0, 1]).all() for x in (y, a, pred))

    if labels is not None:
        labels[key] = pred.astype(np.uint8)

    def rate(mask):
        return Fraction(int(np.count_nonzero(pred[mask])), int(np.count_nonzero(mask)))

    ba = (rate(y == 1) + 1 - rate(y == 0)) / 2
    gap = max(abs(rate((y == v) & (a == 0)) - rate((y == v) & (a == 1))) for v in (0, 1))
    return ba, gap, Fraction(int(np.count_nonzero(y == pred)), len(y))


def bounds(values):
    n = len(values)
    if n not in draws:
        draws[n] = np.random.Generator(np.random.PCG64(np.random.SeedSequence(4000, spawn_key=(0,)))).integers(n, size=(10000, n))
    return np.quantile(np.array(values, dtype=float)[draws[n]].mean(axis=1), [.025, .975])


def unit_ids(ds, ids):
    """Reconstruct the registered Adult duplicate keys from the pinned CSV."""
    if ds != "adult":
        return ids
    spec = json.loads(Path("research/configs/datasets/adult.yaml").read_bytes())
    path = Path("data/raw") / spec["raw_file"]
    assert sha256(path.read_bytes()).hexdigest() == spec["raw_sha256"]
    lookup = {int(s.rsplit(":", 1)[1]): j for j, s in enumerate(ids)}
    result = [""] * len(ids)
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        assert next(reader) == spec["expected_columns"]
        for i, row in enumerate(reader):
            if i in lookup:
                vals = [None if x.strip() in spec["missing_tokens"] else x.strip() for x in row]
                key = json.dumps(vals, ensure_ascii=False, separators=(",", ":"))
                result[lookup[i]] = sha256(key.encode()).hexdigest()
    assert all(result) and len(set(result)) == 9758
    return np.asarray(result)


def combined(ds, rows, cohort, labels):
    """Reconstruct the combined seed and stratified test bootstrap for all A contrasts."""
    y, a, ids = cohort
    assert len(set(ids)) == len(ids)
    keys = unit_ids(ds, ids)
    # One column per successful system and seed. A test draw is common to all.
    columns = {name: j for j, name in enumerate(labels)}
    outputs = np.column_stack(list(labels.values()))
    strata = []
    for cell in range(4):
        mask = 2 * a + y == cell
        _, index = np.unique(keys[mask], return_inverse=True)
        size = index.max() + 1
        # Sum rows before resampling duplicate blocks. The last column records size.
        mat = np.zeros((size, len(columns) + 1))
        np.add.at(mat[:, :-1], index, outputs[mask])
        mat[:, -1] = np.bincount(index)
        rng = np.random.default_rng(np.random.SeedSequence(4000, spawn_key=(2, cell)))
        strata.append((rng, size, mat))
    assert sum(s for _, s, _ in strata) == len(set(keys))

    contrasts = []
    for r in rows:
        pairs = [(columns[i, r["left"]], columns[i, r["right"]]) for i in range(30)
                 if (i, r["left"]) in columns and (i, r["right"]) in columns]
        assert len(pairs) == int(r["paired"])
        contrasts.append((np.array(pairs), ENDPOINTS.index(r["endpoint"])))
    results = np.empty((10000, len(rows)))
    for start in range(0, 10000, 125):
        end = start + 125
        totals = []
        rates = []
        for rng, n, mat in strata:
            mult = rng.multinomial(n, np.full(n, 1 / n), size=end - start)
            sums = mult @ mat
            totals.append(sums)
            rates.append(sums[:, :-1] / sums[:, -1:])
        neg = totals[0] + totals[2]
        pos = totals[1] + totals[3]
        ba = (1 + pos[:, :-1] / pos[:, -1:] - neg[:, :-1] / neg[:, -1:]) / 2
        gap = np.maximum(abs(rates[3] - rates[1]), abs(rates[2] - rates[0]))
        for col, (pairs, k) in enumerate(contrasts):
            d = draws[len(pairs)][start:end]
            val = (ba, gap)[k]
            idx = np.arange(end - start)[:, None]
            results[start:end, col] = (val[idx, pairs[d, 0]] - val[idx, pairs[d, 1]]).mean(axis=1)
    for row, actual in zip(rows, np.quantile(results, [.025, .975], axis=0).T):
        expected = [float(row[f"combined_{tail}_95"]) for tail in ("lower", "upper")]
        assert np.allclose(actual, expected, rtol=0, atol=TOL), (ds, row["left"], row["right"], row["endpoint"], actual, expected)
    return len(rows)


def audit(design):
    fixed = design == "A"
    start, size = (1000, 30) if fixed else (2000, 10)
    counts = Counter()
    guard = {t: Counter() for t in (0, 25, 50, 100)}
    for ds in ("german", "compas", "taiwan", "adult"):
        stem = ds + ("-a-reliability" if fixed else "-b")
        report, = TABLES.glob(stem + "-????????????????.json")
        inputs = json.loads(report.read_bytes())["inputs"]
        source = TABLES / ("experiment-a-f1.tsv" if fixed else ds + "-b-endpoints.tsv")
        with source.open(encoding="utf-8", newline="") as f:
            rows = [r for r in csv.DictReader(f, delimiter="\t") if r["dataset"] == ds
                    and r["contrast"].startswith("C") and r["endpoint"] in ENDPOINTS]
        assert len(rows) == 78
        systems = {r[arm] for arm in ("left", "right") for r in rows}
        assert len(systems) == 32
        labels = {} if fixed else None
        values = []
        cohort = []
        for i in range(size):
            key = str(start + i)
            if not fixed:
                cohort = []
            result = {s: recompute(inputs[s][key], cohort, labels, (i, s)) for s in systems}
            values.append(result)
            if fixed:
                for t, tally in guard.items():
                    name = f"Guard[{t}]"
                    selected = inputs[name][key]["selected_role"] == "candidate"
                    candidate, fallback = result["CEO(ADB)"], result["RW-RF"]
                    assert result[name] == (candidate if selected else fallback)
                    if candidate is None:
                        tally["unavailable"] += 1
                        continue
                    ba_worse = candidate[0] < fallback[0]
                    gap_worse = candidate[1] > fallback[1]
                    if selected:
                        tally["accepted"] += 1
                        tally["either"] += ba_worse or gap_worse
                        tally["gap"] += gap_worse
                        tally["both"] += ba_worse and gap_worse
                    else:
                        tally["rejected_evaluable"] += 1
                        tally["rejected_worse_either"] += ba_worse or gap_worse
        if ds == "adult":
            for s in ("ADB", "CEO(ADB)"):
                print(design, ds, s, "mean accuracy %", float(100 * mean(r[s][2] for r in values)))
        for r in rows:
            j = ENDPOINTS.index(r["endpoint"])
            diffs = []
            for i, block in enumerate(values):
                a, b = block[r["left"]], block[r["right"]]
                cell = r[str(start + i) if fixed else f"s{i}"]
                if a is None or b is None:
                    assert not cell, (ds, r["left"], r["right"], i, cell)
                    counts["empty"] += 1
                    continue
                diff = a[j] - b[j]
                assert abs(float(diff) - float(cell)) < TOL, (ds, r["left"], r["right"], i)
                diffs.append(diff)
                counts["checked"] += 1
            assert len(diffs) == int(r["paired" if fixed else "completed"])
            if not diffs:
                assert not r["estimate"]
                continue
            assert abs(float(mean(diffs)) - float(r["estimate"])) < TOL
            counts["means"] += 1
            if fixed and r["verified_fixed"] == "True":
                assert len(set(diffs)) == 1
                counts["fixed"] += 1
                continue
            prefix = "fixed_" if fixed else ""
            limits = [float(r[prefix + k + "_95"]) for k in ("lower", "upper")]
            assert np.allclose(bounds(diffs), limits, rtol=0, atol=TOL), (ds, r["left"], r["right"], j, bounds(diffs), limits)
            counts["intervals"] += 1
        if fixed:
            counts["combined"] += combined(ds, rows, cohort, labels)
        print(design, ds, "passed", flush=True)
    print(design, counts)
    if fixed:
        for t, tally in guard.items():
            print("Threshold", t, dict(tally))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    audit("A")
    audit("B")
    print(len(checked_files), "distinct prediction files")
