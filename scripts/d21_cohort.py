"""Bind the D21 evaluation mask to COMPAS source IDs and the frozen test splits."""
from dataclasses import dataclass, replace
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from research.artifacts import canonical_hash
from research.data import load_spec, prepare_frame, read_raw, read_source_file
from research.splits import SPLIT_SEEDS, split_indices
from scripts.review_split_inputs import CAMPAIGN, CAMPAIGN_SHA256, check_split, split_bindings
from scripts.verify_analysis_snapshot import FROZEN, ROOT, verified_ledger


CUTOFF = "2014-04-01"
DATE = "compas_screening_date"
SOURCE = "compas-scores-two-years.csv"


@dataclass(frozen=True)
class Cohort:
    population: tuple
    mask: np.ndarray
    evidence: dict

    def restrict(self, run):
        """Require full, aligned predictions before applying the same mask to every vector."""
        vectors = run.observation_ids, run.y_true, run.groups, run.entity_ids
        if any(not np.array_equal(v, expected) for v, expected in zip(vectors, self.population, strict=True)):
            raise ValueError("D21 test IDs, labels, groups or source IDs differ from the verified split order")
        decisions = np.asarray(run.decisions)
        if decisions.shape != self.mask.shape or not np.isin(decisions, (0, 1)).all():
            raise ValueError("D21 requires one binary prediction per full test row")
        scores = None if run.scores is None else np.asarray(run.scores)
        if scores is not None and (scores.shape != self.mask.shape or scores.dtype.kind not in "fiu"
                                   or not np.isfinite(scores).all()):
            raise ValueError("D21 requires aligned finite scores when supplied")
        ids, y, groups, entities = (v[self.mask] for v in self.population)
        return replace(run, observation_ids=ids, y_true=y, groups=groups, entity_ids=entities,
                       decisions=decisions[self.mask], scores=None if scores is None else scores[self.mask])


def _source_mask(data, raw, source):
    """Join by the campaign's COMPAS entity key. Source row numbers need not match."""
    if (len(set(data.entity_ids)) != len(data.entity_ids) or len(raw) != len(data.entity_ids)
            or not np.array_equal("compas:id:" + raw["id"], data.entity_ids)):
        raise ValueError("D21 requires one prepared COMPAS entity for each unique local ID")
    entities = "compas:id:" + source["id"]
    if (not entities.is_unique or source["id"].isna().any() or source["id"].str.strip().eq("").any()
            or set(entities) != set(data.entity_ids)):
        raise ValueError("D21 requires an exact one-to-one match to COMPAS source IDs")
    aligned = source.set_index(entities).loc[data.entity_ids]
    for name in (DATE, "two_year_recid", "race"):
        if not np.array_equal(aligned[name], raw[name]):
            raise ValueError(f"D21 source and local {name} differ after the source ID join")
    if (not aligned["two_year_recid"].isin(("0", "1")).all()
            or not np.array_equal(aligned["two_year_recid"] == "0", data.labels)
            or not np.array_equal(aligned["race"] == "Caucasian", data.groups)):
        raise ValueError("D21 label or group orientation differs from the source")
    dates = pd.to_datetime(aligned[DATE], format="%Y-%m-%d", errors="coerce")
    if dates.isna().any() or not dates.dt.strftime("%Y-%m-%d").eq(aligned[DATE]).all():
        raise ValueError("D21 requires valid ISO screening dates")
    return (dates <= pd.Timestamp(CUTOFF)).to_numpy(dtype=bool)


def _counts(y, groups):
    counts = {f"a{a}_y{v}": int(((groups == a) & (y == v)).sum()) for a in (0, 1) for v in (0, 1)}
    return {"row_count": len(y), "group_label_counts": counts}


def load_cohorts(manifest=None):
    """Return one verified test population per split seed. Only evidence is publishable."""
    _, report = verified_ledger(FROZEN, require_frozen=True)
    if manifest is None:
        content = CAMPAIGN.read_bytes()
        if sha256(content).hexdigest() != CAMPAIGN_SHA256:
            raise ValueError("D21 campaign differs from the reviewed split binding")
        manifest = json.loads(content)
    elif canonical_hash({k: v for k, v in manifest.items() if k != "manifest_id"}) != manifest["manifest_id"]:
        raise ValueError("D21 campaign manifest content differs from its identity")
    if manifest["manifest_id"] != report["manifest_id"]:
        raise ValueError("D21 campaign differs from the frozen registration")
    bindings = split_bindings(manifest["nodes"])
    spec = load_spec("compas")
    raw = read_raw(spec)
    data = prepare_frame("compas", raw, spec)
    source = pd.read_csv(read_source_file(spec, SOURCE, ROOT), dtype=str, keep_default_na=False,
                         usecols=["id", DATE, "two_year_recid", "race"])
    keep = _source_mask(data, raw, source)
    if (len(keep) != 7214 or keep.sum() != 6216 or data.labels[~keep].any()
            or raw.loc[data.labels == 1, DATE].max() != CUTOFF):
        raise ValueError("D21 source coverage or cutoff differs from the registered cohort")
    provenance = {"manifest_id": manifest["manifest_id"], "source_sha256": data.metadata["source_sha256"],
                  "raw_sha256": data.metadata["raw_sha256"], "source_rows": len(keep),
                  "source_retained": int(keep.sum()), "join_key": "id", "date_column": DATE,
                  "cutoff": CUTOFF, "cutoff_inclusive": True}
    cohorts = {}
    for seed in SPLIT_SEEDS:
        binding = bindings["compas", seed]
        checked = check_split(data, seed, binding)
        split = json.loads((ROOT / binding["split_path"]).read_bytes())
        if split["manifest_id"] != checked["split_manifest_id"]:
            raise ValueError("D21 split identity changed during verification")
        test = split_indices(split, data)["test"]
        population = tuple(v[test] for v in (data.sample_ids, data.labels, data.groups, data.entity_ids))
        mask = keep[test]
        for vector in (*population, mask):
            vector.setflags(write=False)
        _, y, groups, _ = population
        evidence = {**provenance, "split_seed": seed, "split_manifest_id": checked["split_manifest_id"],
                    "split_sha256": checked["split_file_sha256"], "full": _counts(y, groups),
                    "retained": _counts(y[mask], groups[mask])}
        cohorts[seed] = Cohort(population, mask, evidence)
    return cohorts
