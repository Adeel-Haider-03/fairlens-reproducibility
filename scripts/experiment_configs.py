"""Validate the released experiment configurations or export a filtered plan without training."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from research import registry

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ("A", "B", "C", "D", "F", "G", "P", "L")
MANIFEST = "data/prepared/campaign/manifest-0b2a403dd197c243.json"
MANIFEST_HASH = "c26db2024a4925ed2780a890931f6f5b1c61987a094d00657744d8ad956be293"
BINDINGS = "docs/phase2/legacy_bindings_2026-12-13.json"
BINDINGS_HASH = "80df99661d19b26265f9dddb9198157d1996fce9b206578ea96d0ec40bf89f39"
LOCK = "research/environments/windows-cp311.lock.txt"
PAPER = "research/configs/experiments/paper.yaml"
FILTERS = {"dataset": str, "split_seed": int, "training_seed": int, "repeat_id": int,
           "prediction_seed": int, "family": str, "legacy_seed": int, "rung": str}


def _checked(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {path.name}")
    return raw


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate configuration key {key}")
        result[key] = value
    return result


def _distinct(values):
    # Deduplicate compound settings in their first appearance order in the manifest.
    return list({_json(value): value for value in values}.values())


def _counts(nodes):
    return dict(sorted(Counter(node["kind"] for node in nodes).items()))


class Campaign:
    """Join the reviewed registry, bound controlled stages and historical task bindings."""

    def __init__(self, root=ROOT):
        manifest = json.loads(_checked(root / MANIFEST, MANIFEST_HASH))
        history = json.loads(_checked(root / BINDINGS, BINDINGS_HASH))
        self.manifest_id = manifest["manifest_id"]
        self.environment_id = manifest["environment_id"]
        self.lock_hash = manifest["environment"]["lock_sha256"]
        _checked(root / LOCK, self.lock_hash)
        context = history["context"]
        if (context["manifest_id"] != self.manifest_id or context["manifest_sha256"] != MANIFEST_HASH
                or context["environment_id"] != self.environment_id):
            raise ValueError("Historical bindings refer to another campaign")
        for source in (manifest["provenance"]["code_and_config_sha256"], context["source_files_sha256"]):
            for path, digest in source.items():
                _checked(root / path, digest)
        self.paper = json.loads((root / PAPER).read_bytes())
        planned = registry.build_registry(self.paper).nodes
        self.nodes = {}
        self.split_seeds = {}
        self.members = {key: set() for key in EXPERIMENTS}
        for expected, node in zip(planned, manifest["nodes"], strict=True):
            key = node["node_id"]
            fields = ("node_id", "kind", "spec", "dependencies", "memberships", "experiments")
            if any(node[field] != expected[field] for field in fields):
                raise ValueError(f"Registry mismatch for {key}")
            self.nodes[key] = node
            for label in node["experiments"]:
                self.members["L" if label == "L_D18" else label].add(key)
            if node["kind"] == "fit":
                split = node["context"]["split_manifest_id"]
                seed = node["spec"]["split_seed"]
                if self.split_seeds.setdefault(split, seed) != seed:
                    raise ValueError(f"Conflicting split seed for {key}")
        self.bindings = {task["node_id"]: task for task in history["tasks"]}
        if len(self.bindings) != len(history["tasks"]) or self.bindings.keys() != self.members["L"]:
            raise ValueError("Historical bindings must cover each Track L and D18 task exactly once")

    def closure(self, selected):
        """Walk backwards once, since the validated registry is in dependency order."""
        included = set(selected)
        for key in reversed(self.nodes):
            if key in included:
                included.update(self.nodes[key]["dependencies"])
        return [self.nodes[key] for key in self.nodes if key in included]

    def _controlled(self, nodes):
        fits = [n["spec"] for n in nodes if n["kind"] == "fit"]
        predictions = [n["spec"] for n in nodes if n["kind"] == "prediction"]
        posts, policies = [], []
        for node in nodes:
            spec = node["spec"]
            if node["kind"] == "postprocess_fit":
                parent = self.nodes[spec["parent_fit_id"]]["spec"]["system"]
                posts.append({"parent": parent, **{k: v for k, v in spec.items()
                              if k not in {"parent_fit_id", "parent_prediction_id"}}})
            if node["kind"] == "policy":
                fallback = spec["fallback_prediction_id"]
                if fallback:
                    fit = self.nodes[fallback]["spec"]["fitted_id"]
                    fallback = self.nodes[fit]["spec"]["system"]
                policies.append({"fallback": fallback, **{k: v for k, v in spec.items()
                                 if k not in {"fallback_prediction_id", "candidate_prediction_id", "candidates"}}})
        return {
            "split_seeds": sorted({s["split_seed"] for s in fits}),
            "training_seeds": sorted({s["training_seed"] for s in fits}),
            "prediction_seeds": sorted({s["prediction_seed"] for s in predictions}),
            "sampler_seeds": sorted({s["sampler_seed"] for s in fits if "sampler_seed" in s}),
            "repeat_ids": sorted({s["repeat_id"] for s in fits}),
            "representations": _distinct({k: s[k] for k in ("encoding", "include_protected")} for s in fits),
            "threads": sorted({s["threads"] for s in fits}),
            "recipes": _distinct({"system": s["system"], **s["recipe"]} for s in fits),
            "postprocessors": _distinct(posts),
            "policies": _distinct(policies),
        }

    def _historical(self):
        tasks = list(self.bindings.values())
        main = next(self.nodes[t["node_id"]]["spec"] for t in tasks if t["kind"] == "legacy_task")
        d18 = next(self.nodes[t["node_id"]]["spec"] for t in tasks if t["kind"] == "legacy_fit")
        return {
            "bindings": BINDINGS, "bindings_sha256": BINDINGS_HASH,
            "legacy_seeds": sorted({t["legacy_seed"] for t in tasks}),
            "families": sorted({t["family"] for t in tasks}),
            "rungs": list(registry.LADDER),
            "required_outputs": main["required_outputs"],
            "d18": {k: d18[k] for k in ("dataset", "branch", "sampling", "sampler_seed",
                                       "validation_and_test_balanced")},
        }

    def config(self, experiment):
        if experiment not in EXPERIMENTS:
            raise ValueError("Unknown experiment")
        targets = self.members[experiment]
        nodes = self.closure(targets)
        return {
            "schema_version": 1, "experiment": experiment, "select": {},
            "manifest": MANIFEST, "manifest_sha256": MANIFEST_HASH,
            "environment_lock": LOCK, "environment_lock_sha256": self.lock_hash,
            "datasets": sorted({(n["context"] or n["spec"])["dataset"] for n in nodes}),
            "analysis_bootstrap_seed": self.paper["bootstrap_seed"],
            "design": self._historical() if experiment == "L" else self._controlled(nodes),
            "targets_by_kind": _counts(self.nodes[k] for k in targets),
            "additional_dependencies": len(nodes) - len(targets),
        }

    def _matches(self, key, filters):
        node = self.nodes[key]
        if key in self.bindings:
            task = self.bindings[key]
            if "rung" in filters and filters["rung"] not in (task["rungs"] or [task["rung"]]):
                return False
            values = task
        else:
            context = node["context"]
            values = {**context, "split_seed": self.split_seeds[context["split_manifest_id"]],
                      "prediction_seed": node["spec"].get("prediction_seed")}
        return all(values[k] == v for k, v in filters.items() if k != "rung")

    def resolve(self, path, filters=None, expected=None):
        config = json.loads(path.read_bytes(), object_pairs_hook=_unique)
        if not isinstance(config, dict) or not isinstance(config.get("select"), dict):
            raise ValueError("Expected a configuration object with a select object")
        experiment = config.get("experiment")
        if expected is not None and (experiment != expected or config["select"]):
            raise ValueError(f"Expected the complete configuration for {expected}")
        if _json({**config, "select": {}}) != _json(self.config(experiment)):
            raise ValueError(f"Configuration differs from the released design for {experiment}")
        selection = dict(config["select"])
        for name, value in (filters or {}).items():
            if name in selection and selection[name] != value:
                raise ValueError(f"Conflicting filter for {name}")
            selection[name] = value
        allowed = {"dataset", "family", "legacy_seed", "rung"} if experiment == "L" else {
            "dataset", "training_seed", "split_seed", "repeat_id"}
        if experiment == "P":
            allowed.add("prediction_seed")
        for name, value in selection.items():
            if name not in allowed or type(value) is not FILTERS[name]:
                raise ValueError(f"Invalid filter {name} for {experiment}")
        selected = {key for key in self.members[experiment] if self._matches(key, selection)}
        if not selected:
            raise ValueError("No registered tasks match the filters")
        nodes = self.closure(selected)
        summary = {"schema_version": 1, "purpose": "experiment_plan", "experiment": experiment,
                   "select": selection, "manifest_id": self.manifest_id, "environment_id": self.environment_id,
                   "targets": len(selected), "additional_dependencies": len(nodes) - len(selected),
                   "total": len(nodes), "total_by_kind": _counts(nodes)}
        records = []
        for node in nodes:
            key = node["node_id"]
            record = {**node, "role": "target" if key in selected else "dependency"}
            if key in self.bindings:
                record["historical_binding"] = self.bindings[key]
            else:
                record["split_seed"] = self.split_seeds[node["context"]["split_manifest_id"]]
            records.append(record)
        return {**summary, "nodes": records}


def write_plan(plan, output):
    """Create a new file exclusively, never replacing another plan or source file."""
    if output.suffix.lower() != ".json":
        raise ValueError("Choose a new .json file")
    target = output.resolve()
    root = ROOT.resolve()
    if target.is_relative_to(root) and not target.is_relative_to(root / "rebuilt"):
        raise ValueError("Inside the repository, write plans under rebuilt/")
    payload = json.dumps(plan, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Verify all eight unfiltered configurations")
    mode.add_argument("--config", type=Path, help="Resolve one JSON configuration")
    for key, kind in FILTERS.items():
        parser.add_argument("--" + key.replace("_", "-"), type=kind)
    parser.add_argument("--output", type=Path, help="Write the resolved plan to a new JSON file")
    args = parser.parse_args(argv)
    filters = {k: vars(args)[k] for k in FILTERS if vars(args)[k] is not None}
    if args.check and (filters or args.output):
        parser.error("Filters and --output require --config")
    try:
        campaign = Campaign()
        if args.check:
            for experiment in EXPERIMENTS:
                plan = campaign.resolve(ROOT / "configs" / f"{experiment}.json", expected=experiment)
                print(f"{experiment}: {plan['targets']} targets, "
                      f"{plan['additional_dependencies']} additional dependencies")
            print(f"Verified {len(EXPERIMENTS)} configurations covering {len(campaign.nodes)} distinct nodes.")
        else:
            plan = campaign.resolve(args.config, filters)
            if args.output:
                write_plan(plan, args.output)
            print(json.dumps({k: v for k, v in plan.items() if k != "nodes"}, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Experiment plan failed: {exc}\n")


if __name__ == "__main__":
    main()
