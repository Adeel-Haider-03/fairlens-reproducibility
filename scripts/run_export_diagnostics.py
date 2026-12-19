"""Optional internal check of ranking changes between the G audit and campaign."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.run_results import (
    SCORES, read, repeatability_report, require, sha, verified_rows,
)


def _check_pair(root, audit, early, late):
    """Read private arrays locally. Return only counts and the largest absolute change."""
    run = early["run_id"]
    require(run == late["run_id"] == audit["run_id"], "Different stage identities")
    a = root / "phase2-eg-contract" / run / "predictions.npz"
    b = root / "campaign" / run / "predictions.npz"
    status = read(b.with_name("status.json"),
                  b.with_name("status.sha256").read_text(encoding="ascii").strip())
    for row, path, checksums in ((early, a, audit["checksums"]), (late, b, status["checksums"])):
        require(checksums["metrics.json"] == row["evidence_sha256"]
                and sha(path.read_bytes()) == checksums["predictions.npz"], "Evidence mismatch")

    changed, peak = 0, 0.0
    with np.load(a, allow_pickle=False) as x, np.load(b, allow_pickle=False) as y:
        for prefix in ("validation_", "test_"):
            require(all(np.array_equal(x[prefix + k], y[prefix + k])
                        for k in ("sample_ids", "labels", "y_true")), "Order or labels changed")
            sx, sy = x[prefix + "scores"], y[prefix + "scores"]
            peak = max(peak, float(np.max(np.abs(sx - sy))))
            # Sorted unique score codes compare both order and exact ties.
            ranks_differ = not np.array_equal(np.unique(sx, return_inverse=True)[1],
                                              np.unique(sy, return_inverse=True)[1])
            changed_metrics = {k for k in SCORES if k.startswith(prefix) and early[k] != late[k]}
            require(changed_metrics <= {prefix + "auroc", prefix + "average_precision"},
                    "Non-ranking metric changed")
            require(bool(changed_metrics) == ranks_differ, "Unexpected ranking change")
            changed += int(ranks_differ)
            for key, measure in (("auroc", roc_auc_score), ("average_precision", average_precision_score)):
                for row, values in ((early, sx), (late, sy)):
                    observed = measure(x[prefix + "y_true"], values)
                    require(abs(observed - float(row[prefix + key])) < 1e-13,
                            "Saved ranking metric differs from recalculation")
    return changed, peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path, help="Private artifact root, read only")
    args = parser.parse_args()
    campaign = {r["node_id"]: r for r in verified_rows("controlled")}
    audit = {r["node_id"]: r for r in repeatability_report()["verified_runs"]}
    differences = []
    for early in verified_rows("repeatability"):
        key = early["node_id"]
        late = campaign[key]
        if early["evidence_sha256"] != late["evidence_sha256"]:
            differences.append(_check_pair(args.artifacts, audit[key], early, late))
    require(len(differences) == 26, "Unexpected number of affected pairs")
    print(f"Matched labels and order in {2 * len(differences)} partitions.")
    print(f"Partitions with rank or tie changes and changed metrics: {sum(d[0] for d in differences)}")
    print(f"Maximum absolute score difference: {max(d[1] for d in differences):.6g}")


if __name__ == "__main__":
    main()
