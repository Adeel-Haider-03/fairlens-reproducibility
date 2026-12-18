"""Check the 40 saved controlled splits against the reviewed campaign, without model outputs."""
import argparse
import json
from pathlib import Path

from research.data import DATASET_IDS, PROJECT_ROOT, load_dataset, sha256_file
from research.splits import PARTITIONS, SPLIT_SEEDS, load_split_manifest


# File digest recorded in docs/phase2/campaign_gate_check_after_legacy_accounting_2026-11-21.json.
CAMPAIGN = PROJECT_ROOT / "data/prepared/campaign/manifest-0b2a403dd197c243.json"
CAMPAIGN_SHA256 = "c26db2024a4925ed2780a890931f6f5b1c61987a094d00657744d8ad956be293"
CONTEXT_FIELDS = ("split_path", "split_manifest_id", "split_file_sha256", "raw_sha256",
                  "dataset_spec_sha256", "source_sha256", "dataset_fingerprint")


def split_bindings(nodes):
    bindings = {}
    for node in nodes:
        if node["kind"] != "fit":
            continue
        dataset, seed = node["spec"]["dataset"], node["spec"]["split_seed"]
        context = node["context"]
        binding = {key: context[key] for key in CONTEXT_FIELDS}
        if context["dataset"] != dataset or bindings.setdefault((dataset, seed), binding) != binding:
            raise ValueError(f"{dataset} {seed}: inconsistent campaign input bindings")
    if set(bindings) != {(dataset, seed) for dataset in DATASET_IDS for seed in SPLIT_SEEDS}:
        raise ValueError("The campaign must bind four datasets and all ten controlled split seeds")
    return bindings


def check_split(data, seed, binding):
    dataset = data.dataset_id
    relative = f"data/prepared/foundation-smoke/splits/{dataset}/s{seed - 2000}.json"
    path = PROJECT_ROOT / relative
    if binding["split_path"] != relative or sha256_file(path) != binding["split_file_sha256"]:
        raise ValueError(f"{dataset} {seed}: split path or file SHA-256 differs from the campaign")
    # Recompute the dataset fingerprint, exhaustive row coverage, entity disjointness and A×Y support.
    split = load_split_manifest(path, data)
    if (split["manifest_id"] != binding["split_manifest_id"] or split["split_seed"] != seed
            or split["dataset_fingerprint"] != binding["dataset_fingerprint"]
            or split["split_id"] != path.stem):
        raise ValueError(f"{dataset} {seed}: split identity differs from the campaign")
    for key, data_key in (("raw_sha256", "raw_sha256"), ("dataset_spec_sha256", "spec_sha256"),
                          ("source_sha256", "source_sha256")):
        if binding[key] != data.metadata[data_key]:
            raise ValueError(f"{dataset} {seed}: {key} differs from the prepared dataset")

    # Export aggregate counts and hashes only; saved manifests carry individual sample IDs.
    return {"split_seed": seed, "split_manifest_id": split["manifest_id"],
            "split_file_sha256": binding["split_file_sha256"], "method": split["method"],
            "entity_blocking_used": split["entity_blocking_used"],
            "partitions": {name: {key: split["partitions"][name][key]
                                  for key in ("row_count", "entity_count", "group_label_counts")}
                           for name in PARTITIONS}}


def build_report():
    if sha256_file(CAMPAIGN) != CAMPAIGN_SHA256:
        raise ValueError("Campaign file differs from the published review identity")
    campaign = json.loads(CAMPAIGN.read_text(encoding="utf-8"))
    bindings = split_bindings(campaign["nodes"])
    datasets = {}
    for dataset in DATASET_IDS:
        data = load_dataset(dataset)
        for name, digest in data.metadata["source_sha256"].items():
            if sha256_file(PROJECT_ROOT / "data/sources" / name) != digest:
                raise ValueError(f"{dataset}: source file {name} differs from its specification")
        datasets[dataset] = [check_split(data, seed, bindings[dataset, seed]) for seed in SPLIT_SEEDS]
    count = sum(len(rows) for rows in datasets.values())
    return {"kind": "automated_review_split_inputs", "schema_version": 1,
            "campaign_file_sha256": CAMPAIGN_SHA256, "campaign_manifest_id": campaign["manifest_id"],
            "registry_sha256": campaign["registry_sha256"], "environment_id": campaign["environment_id"],
            "code_and_config_sha256": campaign["provenance"]["code_and_config_sha256"],
            "split_manifests_checked": count, "partitions_checked": count * len(PARTITIONS),
            "datasets": datasets}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Destination for aggregate split checks")
    args = parser.parse_args()
    report = build_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{report['split_manifests_checked']} reviewed manifests, {report['partitions_checked']} partitions")


if __name__ == "__main__":
    main()
