"""Registered D21 co-primary comparisons on identical saved runs before and after restriction."""
from fractions import Fraction
from statistics import mean, stdev

from scripts import paired_statistics as stats, reliability_events
from scripts.reproduce import HEADLINES


def _estimate(experiment, runs, values, arms, invariant):
    """Keep the registered bootstrap and compute the sign exactly from evaluator counts."""
    blocks = sorted(runs[arms[0]])
    paired = len(arms) == 2
    if len(blocks) < 2 or any(set(runs[name]) != set(blocks) or set(values[name]) != set(blocks)
                              for name in arms):
        raise ValueError(f"D21 requires the complete registered blocks for {arms}")
    if experiment == "A":
        predictions = [[runs[name][b] for b in blocks] for name in arms]
        fixed = stats.bootstrap_runs(*predictions, pairing="matched" if paired else "single",
                                     view="fixed_test", endpoints=HEADLINES)
    elif experiment != "B":
        raise ValueError("D21 covers only A and B")
    result = {}
    for key in HEADLINES:
        columns = [{b: values[name][b][key] for b in blocks} for name in arms]
        # All four group-by-label cells are populated on every frozen test cohort.
        if any(not isinstance(v, Fraction) for column in columns for v in column.values()):
            raise ValueError(f"Unexpected undefined D21 {key} in {arms}")
        entries = {b: columns[0][b] - columns[1][b] if paired else columns[0][b] for b in blocks}
        exact = mean(entries.values())
        if experiment == "A":
            summary = fixed["endpoints"][key]
        else:
            scalar = [{b: float(v) for b, v in col.items()} for col in columns]
            summary = (stats.bootstrap_split_differences(*scalar) if paired
                       else stats.bootstrap_scalar_runs(*scalar, pairing="single"))
            if paired and any(abs(v - float(entries[b])) > 1e-14
                              for b, v in summary["split_differences"].items()):
                raise ValueError(f"Inconsistent D21 split differences for {arms}")
        if (summary["valid_replicates"] != 10_000 or summary["estimate"] is None
                or abs(summary["estimate"] - float(exact)) > 1e-14):
            raise ValueError(f"Inconsistent D21 estimates or valid draw count for {arms}")
        if invariant and (experiment != "A" or len(set(entries.values())) != 1):
            raise ValueError(f"Contradictory D21 training-seed invariance for {arms}")
        result[key] = {
            "estimate": summary["estimate"], "sign": (exact > 0) - (exact < 0),
            "exact_mean": str(exact), "block_values": {b: float(v) for b, v in entries.items()},
            "interval": None if invariant else summary["interval"],
            "conditional_value": invariant, "valid_replicates": summary["valid_replicates"],
            "undefined_replicates": summary["undefined_replicates"],
            "descriptives": {**stats.describe_runs([float(v) for v in entries.values()]),
                             "sample_sd": stdev(entries.values()),
                             "range": [float(min(entries.values())), float(max(entries.values()))]},
        }
    return result


def compare_signs(full, retained):
    """An exact tie in either population cannot be a strict sign reversal."""
    return [k for k in HEADLINES if full[k]["sign"] * retained[k]["sign"] == -1]


def analyze(experiment, runs, inputs, cohorts, pairs, *, stability=None, full_values=None):
    """Analyze every block once per system and keep the same arms on both populations."""
    seeds = list(range(1000, 1030) if experiment == "A" else range(2000, 2010))
    systems = {}
    restricted = {}
    if not (set(inputs) == set(runs) == {n for arms in pairs.values() for n in arms}):
        raise ValueError("D21 system roster differs from the contrast inventory")
    if experiment == "A" and (stability is None or set(stability) != set(runs)):
        raise ValueError("Missing A training-seed evidence")
    used = set()
    for name, group in runs.items():
        if sorted(group) != seeds or sorted(inputs[name]) != seeds:
            raise ValueError(f"Missing D21 {experiment} block for {name}")
        restricted[name] = {}
        for seed, run in group.items():
            item = inputs[name][seed]
            if (item["prediction_status"] != "completed" or item["system"] != name
                    or item["prediction_run_id"] != run.run_id or run.block_id != seed
                    or item["training_seed"] != (seed if experiment == "A" else 1000)
                    or (experiment == "B" and item["split_seed"] != seed) or run.run_id in used):
                raise ValueError(f"Inconsistent or repeated D21 {experiment} receipt for {name} {seed}")
            used.add(run.run_id)
            split = 2000 if experiment == "A" else seed
            restricted[name][seed] = cohorts[split].restrict(run)
        systems[name] = {"accounting": {"planned": len(seeds), "attempted": len(group),
                                        "completed": len(group), "failed": 0, "blocked": 0}}
        if experiment == "A":
            proof = stability[name]
            counts = {"distinct_decision_vectors": len({r.decisions.tobytes() for r in restricted[name].values()}),
                      "distinct_score_vectors": len({r.scores.tobytes() for r in restricted[name].values()})}
            if proof["training_seed_insensitivity_verified"] and (set(counts.values()) != {1}
                    or not proof.get("path_evidence") or not proof.get("sources")):
                raise ValueError(f"Unsubstantiated training-seed invariance for {name}")
            systems[name].update(seed_stability=proof, retained_vectors=counts)

    comparisons = [{"contrast": c, "tag": tag, "left": left, "right": right}
                   for (c, tag), (left, right) in pairs.items()]
    for cohort, predictions in (("full", runs), ("retained", restricted)):
        evaluated = full_values if cohort == "full" else None
        if evaluated is None:
            evaluated = {name: {s: reliability_events.evaluate_run(run) for s, run in group.items()}
                         for name, group in predictions.items()}
        invariant = {name for name, row in systems.items()
                     if row.get("seed_stability", {}).get("training_seed_insensitivity_verified")}
        for name, system in systems.items():
            system[cohort] = _estimate(experiment, predictions, evaluated, [name], name in invariant)
        for row in comparisons:
            arms = row["left"], row["right"]
            row[cohort] = _estimate(experiment, predictions, evaluated, arms, invariant.issuperset(arms))
    for row in comparisons:
        row["reversals"] = compare_signs(row["full"], row["retained"])
        if experiment == "B":
            # Differences are converted to floats only after subtracting the exact rates.
            row["split_reversals"] = {
                k: [s for s in seeds if row["full"][k]["block_values"][s] * row["retained"][k]["block_values"][s] < 0]
                for k in HEADLINES}
    return {"blocks": seeds, "inputs": inputs, "systems": systems, "comparisons": comparisons,
            "resampling_unit": "training seed" if experiment == "A" else "split",
            "conditioning": ("Fixed test rows on s0 at prediction seed 3000" if experiment == "A"
                             else "Finite dataset and partition mechanism at training seed 1000 and prediction seed 3000"),
            "reversal_counts": {k: sum(k in row["reversals"] for row in comparisons) for k in HEADLINES}}
