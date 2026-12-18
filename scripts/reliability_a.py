"""Recompute Experiment A's main-family reliability tables from verified campaign attempts."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

from research.run import configure_cpu

if __name__ == "__main__":
    configure_cpu(6)

from scripts import campaign_predictions as reader, c3_predictions, c4_predictions, c5_predictions
from scripts import c6_predictions, c7_predictions, reliability_events as events
from scripts.reliability_tables import render_dataset, render_overview
from scripts.reproduce import COMPARISON_ARMS, arm_labels, atomic_write
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


SEEDS = reader.TRAINING_SEEDS
TAGS = {"C1": reader.FAMILIES, "C2": ("NN",), **COMPARISON_ARMS}
READERS = {"C1": reader.iter_c1_pairs, "C2": reader.iter_c2_pairs, "C3": c3_predictions.iter_c3_pairs,
           "C4": c4_predictions.iter_c4_pairs, "C5": c5_predictions.iter_c5_pairs, "C7": c7_predictions.iter_c7_pairs}


def comparisons(store, datasets):
    """Verify C5 once. Pair its children using the same lineage checks as the C6 endpoint driver."""
    ceo = None
    for contrast, read in READERS.items():
        label = "C5 and C6" if contrast == "C5" else contrast
        print(f"Verifying {label} predictions", flush=True)
        for item in read(store, datasets):
            yield contrast, item
            if contrast == "C5":
                dataset, tag = item[:2]
                method, parent = tag.split("-", 1)
                if method == "ceo" and ceo is None:
                    ceo = item
                elif method == "to" and ceo is not None:
                    yield "C6", c6_predictions._pair(dataset, parent, ceo, item)
                    ceo = None
                else:
                    raise ValueError(f"Unexpected C5 child order for {dataset} {parent}")
    if ceo is not None:
        raise ValueError("Unpaired C5 child")


def _record_arm(data, name, runs, account):
    receipts = c6_predictions._receipts_by_seed(account["inputs"], name)
    completed = {s: i["prediction_run_id"] for s, i in receipts.items() if i["prediction_status"] == "completed"}
    if len(runs) != len(completed) or {r.block_id: r.run_id for r in runs} != completed:
        raise ValueError(f"{name} runs disagree with campaign receipts")
    observed = {"training_seeds_observed": len(runs),
                "distinct_score_vectors": len({r.scores.tobytes() for r in runs}),
                "distinct_decision_vectors": len({r.decisions.astype('int8').tobytes() for r in runs})}
    proof = account.get("seed_stability", {}).get(name)
    if proof:
        if any(proof[k] != v for k, v in observed.items()):
            raise ValueError(f"Inconsistent seed evidence for {name}")
        if proof["training_seed_insensitivity_verified"] and not (
                len(runs) == len(SEEDS) and observed["distinct_score_vectors"] == observed["distinct_decision_vectors"] == 1
                and proof["path_evidence"] and proof["sources"]):
            raise ValueError(f"Unverified invariant path for {name}")
        observed = proof
    else:
        observed["training_seed_insensitivity_verified"] = False

    if name in data["inputs"]:
        # Different readers can add checks to shared receipts. All common fields must agree.
        for seed, item in receipts.items():
            old = data["inputs"][name][seed]
            if any(old[k] != item[k] for k in old.keys() & item.keys()):
                raise ValueError(f"{name} {seed} has conflicting input receipts")
            old.update(item)
        stability = data["stability"][name]
        fields = ("training_seeds_observed", "distinct_score_vectors", "distinct_decision_vectors")
        if any(stability[k] != observed[k] for k in fields):
            raise ValueError(f"{name} has inconsistent saved outputs")
        if proof and "path_evidence" in stability and (
                proof["training_seed_insensitivity_verified"] != stability["training_seed_insensitivity_verified"]):
            raise ValueError(f"{name} has inconsistent training-seed classifications")
        if proof is None:
            return
    else:
        data["inputs"][name] = {s: dict(i) for s, i in receipts.items()}
        values = {r.block_id: events.evaluate_run(r) for r in runs}
        values.update({s: events.unavailable(i) for s, i in receipts.items() if s not in completed})
        data["values"][name] = values
    data["stability"][name] = observed


def collect(store, datasets):
    """Keep one receipt and one evaluation per system and seed across all matched uses."""
    data = {d: {"inputs": {}, "stability": {}, "values": {}, "pairs": {}, "policies": {}} for d in datasets}
    for contrast, (dataset, tag, left, right, account) in comparisons(store, datasets):
        row = data[dataset]
        binding = {key: account[key] for key in c6_predictions.CONTEXT}
        if row.setdefault("binding", binding) != binding:
            raise ValueError(f"{dataset} comparison belongs to a different split or campaign")
        names, _ = arm_labels(contrast, tag)
        if (contrast, tag) in row["pairs"] or set(names) != set(account["arms"]):
            raise ValueError(f"Duplicate or unexpected arms in {dataset} {contrast} {tag}")
        for name, runs in zip(names, (left, right)):
            _record_arm(row, name, runs, account)
        paired = {r.block_id for r in left} & {r.block_id for r in right}
        if sorted(paired) != account["paired_seeds"] or sorted(set(SEEDS) - paired) != account["excluded_seeds"]:
            raise ValueError(f"Unexpected paired seeds in {dataset} {contrast} {tag}")
        row["pairs"][contrast, tag] = names
        if contrast == "C7":
            if row["policies"].setdefault(names[0], account["policy"]) != account["policy"]:
                raise ValueError(f"Guard decision counts differ between comparisons for {names[0]}")
    return data


def analyze(dataset, data):
    inputs, values, policies = data["inputs"], data["values"], data["policies"]
    expected = [(contrast, tag) for contrast, tags in TAGS.items() for tag in tags]
    if (len(expected) != 39 or set(expected) != data["pairs"].keys() or len(inputs) != 32
            or policies.keys() != {f"Guard[{t}]" for t in c7_predictions.THRESHOLDS}):
        raise ValueError(f"Incomplete Experiment A inventory for {dataset}")

    # A failed fit may recur in several contrasts and thresholds. Count each actual stage once.
    attempts = [i[key] for rows in inputs.values() for i in rows.values()
                for key in ("fit_run_id", "prediction_run_id") if key in i]
    if len(attempts) != len(set(attempts)):
        raise ValueError(f"{dataset} reuses an attempt under different systems or training seeds")
    systems = {name: events.system_events(rows, values[name], data["stability"][name], policy=name in policies)
               for name, rows in inputs.items()}
    guards = []
    candidate, fallback = c7_predictions.CANDIDATE, c7_predictions.FALLBACK
    for name, policy in policies.items():
        for seed, item in inputs[name].items():
            for role, source in (("candidate", candidate), ("fallback", fallback)):
                if item[role + "_run_id"] != inputs[source][seed]["prediction_run_id"]:
                    raise ValueError(f"{name} {seed} refers to a different {role}")
            if item["selected_run_id"] != item[item["selected_role"] + "_run_id"]:
                raise ValueError(f"{name} {seed} has an inconsistent selection")
        guards.append(events.guard_events(policy, inputs[name], values[candidate], values[fallback]))
    results = []
    for contrast, tag in expected:
        left, right = data["pairs"][contrast, tag]
        reason = None
        if all(data["stability"][name]["training_seed_insensitivity_verified"] for name in (left, right)):
            reason = "Both systems have verified training-seed-invariant paths at prediction seed 3000"
        elif contrast == "C7" and right == fallback and policies[left]["structural_support_rejection"]:
            reason = "Insufficient validation support forces the guard to copy this comparator"
        pair = events.paired_events(values[left], values[right], reason)
        results.append({"contrast": contrast, "tag": tag, "left": left, "right": right, **pair})
    return {"dataset": dataset, **data["binding"], "systems": systems, "comparisons": results,
            "guards": guards, "inputs": inputs}


def _code_digests():
    modules = ("reliability_a", "reliability_events", "reliability_tables", "reproduce", "campaign_predictions",
               "c3_predictions", "c4_predictions", "c5_predictions", "c6_predictions", "c7_predictions",
               "check_campaign_progress", "run_bootstrap_pilot", "review_split_inputs", "controlled_campaign",
               "verify_analysis_snapshot", "paired_statistics")
    return {f"scripts/{m}.py": sha256((ROOT / "scripts" / f"{m}.py").read_bytes()).hexdigest() for m in modules}


def reproduce(store, output_dir):
    _, registration = verified_ledger(FROZEN, require_frozen=True)
    provenance = {"report_version": 1, "analysis_version": registration["plan"]["version"],
                  "analysis_snapshot": registration["snapshot"], "report_code_sha256": _code_digests(),
                  "experiment": "A", "split": "s0", "prediction_seed": 3000, "training_seeds": list(SEEDS),
                  "sampler_seed": 5000, "margin": 0.02,
                  "conditioning": "Training seeds on fixed test rows and draws, pointwise Wilson 95% intervals",
                  "comparison_rule": "Exact fractions of registered confusion counts before thresholding"}
    data = collect(store, reader.DATASETS)
    reports = {}
    for dataset, row in data.items():
        if row["binding"]["manifest_id"] != registration["manifest_id"]:
            raise ValueError(f"{dataset} differs from the registered campaign")
        reports[dataset] = {**provenance, **analyze(dataset, row)}
    if _code_digests() != provenance["report_code_sha256"]:
        raise ValueError("Reporting code changed during analysis")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    overview = render_overview(reports)
    for dataset, report in reports.items():
        stem = f"{dataset}-a-reliability"
        content = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        evidence = f"{stem}-{sha256(content).hexdigest()[:16]}.json"
        table = render_dataset(report, evidence)
        atomic_write(output_dir / evidence, content)
        atomic_write(output_dir / f"{stem}.md", table.encode())
    index = output_dir / "experiment-a-reliability.md"
    atomic_write(index, overview.encode())
    return index


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-results", type=Path, default=ROOT / "artifacts/campaign")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper/tables")
    args = parser.parse_args(argv)
    try:
        print(reproduce(args.from_results, args.output_dir).resolve())
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Reliability analysis failed: {exc}\n")


if __name__ == "__main__":
    main()
