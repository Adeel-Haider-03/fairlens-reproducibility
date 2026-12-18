"""Publish T3's synthetic, fit-level and paired campaign evidence with separate denominators."""
import csv
from hashlib import sha256
from io import StringIO
from statistics import mean

from research.registry import CORE, FAMILIES
from scripts import experiment_t3 as t3
from scripts.b_tables import _number
from scripts.d_tables import _table
from scripts.experiment_a_f1 import BA, GAP, DATASETS, SEEDS, _content, _linked, stem
from scripts.reproduce import DATASET_NAMES, atomic_write
from scripts.t3_pairs import PAIRS, SPLITS
from scripts.verify_analysis_snapshot import FROZEN, verified_ledger


OUTCOMES = "experiment-t3.tsv"
FITS = "experiment-t3-fits.tsv"
DRAWS = "experiment-t3-sampling.tsv"
LINKS = "experiment-t3-lineage.tsv"
PARTS = ("validation", "test")
METHODS = ("CEO", "TO")
VIEWS = {"A": ("fixed_test", "combined"), "B": ("split",)}
EVENTS = ("joint_improvement", "recall_deterioration")
EG = ("oracle_calls", "dummy_calls", "retained_predictors", "active_predictors", "audited_predictors",
      "unequal_audits", "nonuniform_audits", "active_nonuniform_audits", "support_weight_audits_sha256")
FIT_FIELDS = ("system", "fit_node_id", "fit_run_id", "fit_training_sha256", "fit_resolved_params_sha256",
              "fit_diagnostics_sha256", "preprocessing_sha256", "paired_settings_sha256", "fit_predictions_sha256",
              "implementation_sha256", "optimizer_steps", "rows_omitted_per_epoch", "sampling")
CELLS = ("a0_y0", "a0_y1", "a1_y0", "a1_y1")
PREFIX = ["dataset", "split_seed", "training_seed", "in_A", "in_B"]


def _validate(ds, report, reg):
    if (report["dataset"] != ds or report["table"] != "T3" or report["analysis_snapshot"] != reg["snapshot"]
            or report["manifest_id"] != reg["manifest_id"] or report["environment_id"] != reg["environment_id"]
            or report["sampler_seed"] != 5000 or report["prediction_seed"] != 3000
            or report["fixture"]["stages_verified"] != 37 or not report["fixture"]["synthetic"]):
        raise ValueError("Unexpected T3 design or fixture")
    w = report["weight_audit"]
    t3._index(w["fits"], "system", t3.FIT_KEYS)
    t3._index(report["parent_links"], "parent", t3.LINK_KEYS)
    if set(w["splits"]) != set(map(str, SPLITS)) or report["representation_draws"]["checked_training_files"] != 80:
        raise ValueError("Wrong T3 split or D17 coverage")
    for sp in w["splits"].values():
        n = sp["training_rows"]
        if (sum(sp["source_group_label_counts"].values()) != n or sp["weights"]["count"] != n
                or sp["sampling"]["sampler_seed"] != 5000):
            raise ValueError("T3 original rows disagree with weights")
        for method in ("uniform", "weighted"):
            sample = sp["sampling"][method]
            if (sample["distinct_rows"] + sample["repeat_draws"] != n
                    or sum(sample["sampled_group_label_counts"].values()) != n):
                raise ValueError("T3 draw does not preserve the training size")
    for row, (key, arms) in zip(report["comparisons"], PAIRS.items(), strict=True):
        if (row["contrast"], row["tag"], row["left"], row["right"]) != (*key, *arms):
            raise ValueError("Unexpected T3 comparison order")
        for exp, ids in (("A", SEEDS), ("B", SPLITS)):
            item = row[exp]
            if item["verified_fixed"] != (exp == "A" and key == ("C1", "LR")):
                raise ValueError("Wrong T3 invariant path")
            for k in (BA, GAP):
                e = item["endpoints"][k]
                if (set(e["block_values"]) != set(map(str, ids)) or
                        abs(mean(e["block_values"].values())-e["estimate"]) > 1e-14):
                    raise ValueError("T3 matched estimates disagree")
                for view in VIEWS[exp]:
                    v = e[view]
                    if (v["valid_replicates"] != 10000 or v["undefined_replicates"] or not v["interval"]
                            or abs(v["estimate"]-e["estimate"]) > 1e-14):
                        raise ValueError("Incomplete T3 bootstrap")
            for kind in EVENTS:
                event = item["events"][kind]
                if (event["evaluable"] != len(ids) or event["excluded"]
                        or len(_hits(item, exp, kind)) != event["numerator"]):
                    raise ValueError("Inconsistent T3 reliability coverage")


def verified_reports(folder):
    _, reg = verified_ledger(FROZEN, require_frozen=True)
    for ds in DATASETS:
        r, _ = _linked(folder, ds+"-t3")
        _validate(ds, r, reg)
        yield ds, r


def _writer(header):
    buf = StringIO()
    writer = csv.writer(buf, delimiter="\t", lineterminator="\n")
    writer.writerow(header)
    return buf, writer


def _cell(ds, record):
    s, m = record["split_seed"], record["training_seed"]
    return [ds, s, m, s == 2000, m == 1000]


def _route(system):
    if system == "RW-TabNet":
        return "weighted_sampler"
    if system.startswith("RW-"):
        return "sample_weight"
    if system.startswith("EG-"):
        return "signed_cost_oracle"
    if system in ("RRS-ADB", "URS-ADB"):
        return "weighted_rows" if system == "RRS-ADB" else "uniform_rows"
    return "original_rows"


def _hits(item, exp, kind):
    return set(item["events"][kind]["positive_seeds" if exp == "A" else "positive_splits"])


def _both(item, exp):
    x, y = [_hits(item, exp, kind) for kind in EVENTS]
    return len(x & y)


def _view(item, k, view):
    if view not in item["endpoints"][k] or (view == "fixed_test" and item["verified_fixed"]):
        return [None, None, None]
    v = item["endpoints"][k][view]
    return [*v["interval"], v["valid_replicates"]]


def _exports(reports):
    outcomes, w = _writer(["dataset", "contrast", "tag", "left", "right", "experiment", "endpoint", "paired",
        "verified_fixed", "estimate", *(v+"_"+col for v in ("fixed_test", "combined", "split")
            for col in ("lower_95", "upper_95", "valid_draws")),
        *(kind+"_"+col for kind in EVENTS for col in ("hits", "evaluable", "single_value", "wilson_lower_95", "wilson_upper_95")),
        "joint_and_recall_loss", "evidence_file", "sha256"])
    fits, wf = _writer([*PREFIX, "route", *FIT_FIELDS, *EG])
    draws, wd = _writer(["dataset", "split_seed", "training_rows", "sampler_seed", "common_uniforms_sha256",
        "same_positions", "min_weight", "max_weight", "weights_sha256", *("source_"+k for k in CELLS),
        *(kind+"_"+field for kind in ("uniform", "weighted") for field in
          ("distinct_rows", "repeat_draws", "repeated_rows", "max_multiplicity", "draw_indices_sha256", *CELLS))])
    links, wl = _writer([*PREFIX, "parent", "parent_fit_run_id", "parent_prediction_run_id", "parent_predictions_sha256",
        "method", "fit_run_id", "prediction_run_id", "prediction_status", "scored_validation_sha256",
        "calibration_rule_sha256", "predictions_sha256", "changed_test_labels", "mix_rate_0_on_failure",
        "mix_rate_1_on_failure", "failure_sha256"])
    for ds, r in reports.items():
        audit = r["weight_audit"]
        for fit in audit["fits"]:
            wf.writerow([*_cell(ds, fit), _route(fit["system"]), *(fit.get(k) for k in FIT_FIELDS),
                         *(fit.get("oracle", {}).get(k) for k in EG)])
        for split, sp in sorted(audit["splits"].items()):
            s = sp["sampling"]
            values = [ds, split, sp["training_rows"], s["sampler_seed"], s["common_uniforms_sha256"], s["same_positions"],
                      *(sp["weights"][k] for k in ("min", "max", "sha256_float64")),
                      *(sp["source_group_label_counts"][k] for k in CELLS)]
            for kind in ("uniform", "weighted"):
                draw = s[kind]
                values.extend(draw[k] for k in ("distinct_rows", "repeat_draws", "repeated_rows",
                                                "max_multiplicity", "draw_indices_sha256"))
                values.extend(draw["sampled_group_label_counts"][k] for k in CELLS)
            wd.writerow(values)
        for link in r["parent_links"]:
            for method in METHODS:
                child = link[method]
                wl.writerow([*_cell(ds, link), link["parent"], link["fit_run_id"], link["prediction_run_id"],
                    link["predictions_sha256"], method, *(child.get(k) for k in ("fit_run_id", "prediction_run_id",
                    "prediction_status", "scored_validation_sha256", "calibration_rule_sha256", "predictions_sha256",
                    "changed_test_labels")), *(child.get("mix_rates", {}).get(k) for k in ("0", "1")),
                    child.get("failure_sha256")])
        for row in r["comparisons"]:
            for exp in VIEWS:
                item = row[exp]
                src = item["source"] if exp == "A" else r["sources"]["B"]
                for k in (BA, GAP):
                    w.writerow([ds, *(row[col] for col in ("contrast", "tag", "left", "right")), exp, k,
                        len(item["endpoints"][k]["block_values"]), item["verified_fixed"], item["endpoints"][k]["estimate"],
                        *(x for v in ("fixed_test", "combined", "split") for x in _view(item, k, v)),
                        *(x for kind in EVENTS for ev in [item["events"][kind]] for x in
                          (ev["numerator"], ev["evaluable"], ev.get("single_value"), *(ev.get("wilson95") or (None, None)))),
                        _both(item, exp), src["file"], src["sha256"]])
    return {OUTCOMES: outcomes.getvalue(), FITS: fits.getvalue(), DRAWS: draws.getvalue(), LINKS: links.getvalue()}


DESIGN = (
    "Experiment A uses 30 training seeds on split s0. Its fixed-test interval resamples training-seed pairs. "
    "Its combined interval also resamples the same test rows for both arms and all seeds, within group and "
    "outcome, keeping Adult duplicate blocks intact. Experiment B uses ten splits at training seed 1000. "
    "Its interval resamples paired splits conditional on the dataset and split procedure. Test sets overlap. "
    "Both designs use prediction seed 3000 and share s0 at training seed 1000. All bootstrap intervals "
    "are pointwise 95% percentile intervals from 10,000 draws with PCG64 seed 4000."
)
DIRECTION = (
    "Differences are first minus second in percentage points. Higher balanced accuracy (BA) and a smaller "
    "equalized-odds gap (EO gap) favor the first system. The gap is the larger absolute group difference in "
    "true-positive or false-positive rates."
)
SAMPLING = (
    "RRS-ADB samples training rows in proportion to their reweighing weights. URS-ADB samples uniformly. "
    "Both draw with replacement in stable source-ID order using the same uniform random numbers at sampler "
    "seed 5000. ADB uses the original rows. All three pass unit instance weights to the neural network."
)
EVENT_TEXT = (
    "Joint improvement means a smaller gap with a BA loss of at most two points or a gain. Recall loss "
    "means either group’s recall fell by more than two points. The final column counts blocks where the two events "
    "coincided. B counts are descriptive. Verified invariant A paths show a single outcome. The export "
    "includes Wilson 95% intervals for the two individual A events on other paths."
)
REPRO = [
    "## Reproduction", "",
    "Run in the reference environment with the frozen synthetic fixture, prepared splits, campaign store "
    "and linked A, F1, B and D evidence. This command reads saved outputs, replays the checks and rebuilds "
    "the tables without training.", "",
    "~~~powershell", r".\.venvs\fairlens-reference\Scripts\python.exe -B -m scripts.experiment_t3", "~~~", "",
]


def _interval(e, view):
    lo, hi = e[view]["interval"]
    return f"[{_number(lo)}, {_number(hi)}]"


def _result(item, k, exp):
    e = item["endpoints"][k]
    view = "combined" if exp == "A" else "split"
    return f"{_number(e['estimate'])} {_interval(e, view)}"


def _event_cells(item, exp):
    if item["verified_fixed"]:
        return ["Yes" if item["events"][k]["single_value"] else "No" for k in EVENTS] + [
            "Yes" if _both(item, exp) else "No"]
    return [f"{item['events'][k]['numerator']}/{item['events'][k]['evaluable']}" for k in EVENTS] + [
        f"{_both(item, exp)}/{item['events'][EVENTS[0]]['evaluable']}"]


def _row(r, tag):
    row, = [x for x in r["comparisons"] if x["tag"] == tag]
    return row


def _parents(links):
    out = []
    for method in METHODS:
        children = [link[method] for link in links]
        completed = [c for c in children if c["prediction_status"] == "completed"]
        out += [len(completed), len(children)-len(completed), sum(c["changed_test_labels"] > 0 for c in completed)]
    return out


def _dataset(r, file):
    ds = r["dataset"]
    w = r["weight_audit"]
    lines = [
        f"# {DATASET_NAMES[ds]} · T3 weight and score checks", "",
        f"[Overview](experiment-t3.md) · [Full evidence]({file}) · [A distributions]({ds}-a-f1.md) · "
        f"[B split results]({ds}-b.md) · [Postprocessors]({ds}-t5.md)", "", DESIGN, "", DIRECTION, "",
        "## C1 · Did reweighing change test outputs?", "",
        "Each pair uses the same preprocessing and estimator settings. The counts show pairs with at least one different "
        "test score or decision in the indicated column. The last two columns count distinct pairs after "
        "removing the shared s0/m0 pair.", ""]
    families = []
    for family in FAMILIES:
        cells = [w["counts"][exp]["families"][family] for exp in ("A", "B", "unique")]
        families.append([family, *(f"{c[k]}/{c['paired_fits']}" for c in cells for k in
                                   ("score_pairs_differing", "decision_pairs_differing"))])
    lines += _table(["Family", "A scores", "A decisions", "B scores", "B decisions", "Distinct scores", "Distinct decisions"],
                    families)
    lines += [
        "## C1–C3 · Matched test results", "",
        "B and RW in model names denote baseline and reweighted training. NN is the matched neural control "
        "and ADB is adversarial debiasing. C1 compares each reweighted model with its baseline. C2 changes "
        "the debiasing switch. C3 changes the rows supplied to ADB.", "", SAMPLING, "",
        "Each A row links to its original analysis. Each B row links to the complete split results. "
        "The means use 30 pairs in A and ten in B. Fixed marks a single conditional difference between "
        "two verified training-seed-invariant logistic paths. A dash means the column applies only to A.", ""]
    values, events = [], []
    for row in r["comparisons"]:
        label = f"{row['contrast']} · {row['left']} − {row['right']}"
        for exp in VIEWS:
            item = row[exp]
            dest = stem(ds, row["contrast"], row["tag"]) if exp == "A" else ds+"-b"
            cells = [f"[{label}]({dest}.md)", exp]
            for k in (BA, GAP):
                e = item["endpoints"][k]
                fixed = "—" if exp == "B" else "Fixed" if item["verified_fixed"] else _interval(e, "fixed_test")
                cells.extend([_number(e["estimate"]), fixed, _interval(e, "combined" if exp == "A" else "split")])
            values.append(cells)
            events.append([label, exp, *_event_cells(item, exp)])
    lines += _table(["Comparison", "Design", "BA", "A fixed test", "A combined or B splits",
                     "EO gap", "A fixed test", "A combined or B splits"], values, 2)
    lines += ["### How often did the gap narrow within the accuracy margin?", "", EVENT_TEXT, ""]
    lines += _table(["Comparison", "Design", "Joint", "Recall loss", "Both"], events, 2)
    lines += [
        "## C3 · Which rows entered training?", "",
        "Each draw contains as many positions as the training set. Distinct counts refer to source row IDs. "
        "Repeat draws count positions beyond the first occurrence of each selected ID. Same position counts "
        "matches between the uniform and weighted draws at the same draw index. ADB shuffles each epoch and "
        "uses full batches of 256. The remainder gives the number of shuffled positions omitted each epoch.", ""]
    draws = []
    for key, split in sorted(w["splits"].items()):
        n, weights, s = split["training_rows"], split["weights"], split["sampling"]
        draws.append([f"s{int(key)-2000}", f"{n:,}", f"{weights['min']:.4f}–{weights['max']:.4f}",
                      *(f"{s[kind][k]:,}" for kind in ("uniform", "weighted") for k in ("distinct_rows", "repeat_draws")),
                      f"{s['same_positions']:,}", n % 256])
    lines += _table(["Split", "Rows", "Weight range", "URS distinct", "URS repeat draws",
                     "RRS distinct", "RRS repeat draws", "Same position", "Remainder"], draws)
    lines += [
        f"The [sampling export]({DRAWS}) includes the group and outcome counts before and after each draw. "
        f"The same ordered training IDs, labels, groups and unit weights were verified across "
        f"[all four representation conditions]({ds}-d.md).", "",
        "## Which fitted scores did the postprocessors use?", "",
        "Each parent contributes 39 distinct split and training seed combinations. CEO is calibrated equalized "
        "odds and TO is threshold optimization. Completed fits used the listed parent’s validation scores "
        "and then used that parent’s held-out scores for the test decisions. The changed columns count successful children "
        "that changed at least one test label relative to their own parent.", ""]
    lines += _table(["Parent", "CEO completed", "CEO failed", "CEO changed", "TO completed", "TO failed", "TO changed"],
                    [[n, *_parents([link for link in r["parent_links"] if link["parent"] == n])] for n in CORE])
    if ds == "german":
        lines += ["The strict CEO fits that failed had a mixing rate above one. Each blocked its own prediction. "
                  "The fitted parent remains available. The [lineage export](experiment-t3-lineage.tsv) gives the "
                  "failed fit IDs and the recorded rates.", ""]
    return "\n".join(lines + REPRO)


def _eg_rows(reports):
    data = []
    for ds, r in reports.items():
        for name in ("EG-LR", "EG-RF"):
            records = [f["oracle"] for f in r["weight_audit"]["fits"] if f["system"] == name]
            data.append([DATASET_NAMES[ds], name, len(records), f"{sum(v['oracle_calls'] for v in records):,}",
                         sum(v["retained_predictors"] for v in records),
                         sum(v["active_predictors"] for v in records),
                         sum(v["nonuniform_audits"] > 0 for v in records),
                         sum(v["active_nonuniform_audits"] > 0 for v in records)])
    return data


def _fixture(fixture):
    rows = []
    for key, label in (("adb", "Adversarial debiasing"), ("lr", "Logistic regression")):
        for part in PARTS:
            out = fixture[key][part]
            rows.append([label, part, fixture["rows"][part], out["changed_scores"],
                         f"{out['max_abs_score_change']:.5f}", out["changed_labels"]])
    return _table(["Method", "Partition", "Rows", "Changed scores", "Largest absolute change", "Changed decisions"], rows, 2)


def _comparisons(reports, tags):
    values = []
    for ds, r in reports.items():
        for tag in tags:
            row = _row(r, tag)
            for exp in VIEWS:
                item = row[exp]
                values.append([DATASET_NAMES[ds], f"{row['left']} − {row['right']}", exp,
                               _result(item, BA, exp), _result(item, GAP, exp), *_event_cells(item, exp)])
    return _table(["Dataset", "Comparison", "Design", "BA, 95%", "EO gap, 95%", "Joint", "Recall loss", "Both"], values, 3)


def _overview(reports):
    fixture = reports["german"]["fixture"]
    paths, coverage = [], []
    for family in FAMILIES:
        facts = [r["weight_audit"]["counts"]["unique"]["families"][family] for r in reports.values()]
        route = fixture["routes"]["RW-"+family]
        if family == "TabNet":
            route = "WeightedRandomSampler"
        paths.append([family, route, *(sum(c[k] for c in facts) for k in
                                     ("paired_fits", "score_pairs_differing", "decision_pairs_differing"))])
    for ds, r in reports.items():
        w = r["weight_audit"]
        coverage.append([f"[{DATASET_NAMES[ds]}]({ds}-t3.md)", w["counts"]["unique"]["fits"],
                         len(r["parent_links"]), *_parents(r["parent_links"])])
    weights = fixture["weights"]
    lines = [
        "# Table T3 · Where did the weights and fitted scores go?", "",
        f"[C1–C3 outcomes and events]({OUTCOMES}) · [Parent fits]({FITS}) · [Training draws]({DRAWS}) · "
        f"[Postprocessor lineage]({LINKS}) · [Analysis plan](../../research/analysis_plan.md#14-planned-outputs)", "",
        "**The pinned adversarial debiasing implementation did not use instance weights in its losses.** "
        "The adapter put weights on the dataset. AIF360 0.6.1 fitted a new neural network using unweighted "
        "mean losses for the classifier and adversary. It received no previously fitted baseline model. "
        "Reweighing could change this network’s inputs through the separate training-row resampling experiment.", "",
        "## What the synthetic control established", "",
        "The [registered full-recipe check](../../"+fixture["report"]+") completed all 37 synthetic stages, "
        "including 12 postprocessor links. It used 1,024 training rows, training seed 1000 and prediction seed "
        f"3000. Reconstructed training weights ranged from {weights['min']:.5f} to {weights['max']:.5f}. "
        "The table compares the saved outputs for unit and nonunit weights. Score changes are on the 0–1 scale.", "",
        *_fixture(fixture),
        "The logistic regression control shows that the weight vector could change a fitted model on these rows. "
        "The ADB results are exact for this fixture. The source check establishes the scope of the finding. "
        "The [adapter](../../research/methods/aif_bridge.py) sets instance weights, while the pinned "
        "[neural path](../../research/methods/neural.py) calls the AIF360 fit routine, which reads features, "
        "labels and protected attributes and computes both losses without those weights. The adversary loss "
        "coefficient of 0.1 controls the training objective separately.", "",
        "The synthetic training files retain row indices, labels and groups. The verifier reconstructs the "
        "weight vector from those inputs and checks the adapter, the saved nonunit flag and the original "
        "validator. The campaign files retain the actual training weight arrays. "
        "[Fixture verifier and pinned source checks](../../scripts/t3_fixture.py)", "",
        "## How reweighing reached the estimators", "",
        "The [instrumented fixture](../../scripts/validate_full_recipes.py) observed the library fit calls "
        "and TabNet sampler. In the campaign, each paired baseline and reweighted fit used the same training "
        "rows, preprocessing, family settings and training seed. The weights were recomputed from training "
        "counts alone and checked against the saved vectors. Changed pairs differ on at least one test row.", "",
        *_table(["Family", "Weight input", "Distinct pairs", "Changed scores", "Changed decisions"], paths, 2),
        "The first four families pass a weight for each training example to the estimator. TabNet samples "
        "with replacement using the weights, drawing one training set’s worth of positions per epoch. "
        "Its baseline uses shuffled batches. These checks distinguish how weights reach the model. "
        "A change in predictions alone gives no direction for either test metric. "
        "[Reweighing results](experiment-a-c1.md) · [Estimator adapters](../../research/methods/classical.py)", "",
        "## What changed when ADB trained on resampled rows?", "", SAMPLING, "",
        "The draw stays fixed across the 30 training seeds and all four representation conditions on a split. "
        "The draws change the examples seen by both networks. ADB shuffles the selected positions and uses "
        "only complete batches of 256 each epoch. The experiment measures the effect of the sampling rule "
        "with that fixed draw procedure. It cannot estimate sampler-seed variation or what a weighted ADB "
        "loss would have done.", "",
        "**Weighted resampling had a smaller mean gap than uniform resampling in all eight dataset and design "
        "combinations.** The original training rows give a different comparison. On Adult Census across "
        "splits, weighted resampling raised balanced accuracy by 1.94 points and narrowed the gap by 11.43 "
        "points relative to uniform sampling. Relative to the original rows, balanced accuracy fell by 1.10 "
        "points and the gap widened by 5.99 points. The weighted method had lower balanced accuracy than "
        "original-row ADB on all ten splits.", "",
        DIRECTION, "", DESIGN, "",
        "The table gives A combined and B split intervals. The dataset pages also give A fixed-test "
        "intervals and the matched neural control (C2).", "", EVENT_TEXT, "",
        *_comparisons(reports, ("rrs-urs", "rrs-adb", "urs-adb")),
        "On Adult Census the weighted-versus-uniform comparison met the joint criterion while recall fell "
        "by more than two points in at least one group on 25 of 30 A assignments and seven of ten B splits. "
        "The margin concerns overall BA. A smaller gap can coexist with lower group recall. "
        "[Adult Census details](adult-t3.md) · [COMPAS historical cohort limitation](compas-d21.md)", "",
        "## Which models received weights inside Exponentiated Gradient?", "",
        "Exponentiated Gradient (EG) calls an estimator repeatedly with weights derived from signed costs. "
        "These weights arise from the reduction. The reweighing vector used by RW plays no part in EG. "
        "The campaign recorded 18,279 estimator calls in 312 fits and kept weight summaries for 2,526 "
        "retained predictors. The logs cannot establish the weight spread for calls whose predictors were discarded.", "",
        "The last two columns count **fits** with at least one qualifying predictor. Active means positive "
        "mixture mass. For this audit, a nonuniform vector has a maximum minus minimum above 10⁻¹². "
        "The export also reports exact floating-point inequality. Of 2,284 summaries with unequal extrema, "
        "2,214 exceeded the tolerance. This display rule has no effect on the models or outcome estimates.", "",
        *_table(["Dataset", "EG model", "Fits", "Calls", "Retained", "Active", "Fits with nonuniform weights",
                 "Fits with active nonuniform weights"], _eg_rows(reports), 2),
        "For example, the German Credit EG forest at s0 and training seed 1000 made 254 calls and retained "
        "one predictor. Its weight vector was all ones. All 39 distinct German EG forest fits had no "
        "retained predictor above the spread tolerance. [EG comparisons and limitations](experiment-t5.md)", "",
        "## Where did the fitted scores go?", "",
        "The six parent models were baseline and reweighted logistic regression and random forest, "
        "the neural control and ADB. Calibrated equalized odds (CEO) and threshold optimization (TO) used "
        "the actual parent’s validation scores to fit their rules. For each completed child we verified "
        "the parent IDs, validation rows and stored parent scores on validation and test, then replayed the "
        "fitted rule at prediction seed 3000. Each parent stayed fixed. TO outputs favorable-decision "
        "probabilities. CEO transforms scores under a weighted error-cost constraint. "
        "[Calibration checks](experiment-a-calibration.md) · [Direct postprocessor comparisons](experiment-t5.md)", "",
        "Each dataset has 39 distinct combinations of training seed and split after counting the shared "
        "reference run once. The Fits column includes all 16 upstream systems. The Parents column counts the six systems supplying "
        "scores. The Changed columns count completed children that changed at least one test decision relative to "
        "their parent. Dataset links open the detailed tables and supporting JSON.", "",
        *_table(["Dataset", "Fits", "Parents", "CEO completed", "CEO failed", "CEO changed", "TO completed",
                 "TO failed", "TO changed"], coverage),
        "Of 936 CEO attempts, 878 completed. Each of the 58 German failures had a mixing rate above one "
        "and blocked its prediction. The parent was still available. All 936 TO fits completed. The count "
        "of changed decisions measures output differences, while the score hashes establish which parent was used.", "",
        "## Reading the evidence", "",
        f"- [Paired outcomes]({OUTCOMES}) give the two metrics in their original units. Multiply by 100 "
        "for percentage points. Empty interval columns belong to the other design or a verified single "
        "fixed-test value. Event counts repeat across the two metric rows.",
        f"- [Parent fits]({FITS}) give the route, settings, hashes, neural batch counts and EG diagnostics. "
        "Fields that apply only to other estimators are empty. A and B flags identify the shared runs.",
        f"- [Training draws]({DRAWS}) give one row per dataset and split, with group and outcome counts before "
        "and after sampling. The source row IDs and draws remain in the campaign store.",
        f"- [Postprocessor links]({LINKS}) identify each child, its actual parent and the successful rule or "
        "failed fit. Failed requests have no test decision count.", "",
        *REPRO]
    return "\n".join(lines)


def publish(reports, folder):
    if set(reports) != set(DATASETS):
        raise ValueError("T3 requires four datasets")
    _, reg = verified_ledger(FROZEN, require_frozen=True)
    ordered = {}
    for ds in DATASETS:
        r, name = reports[ds]
        data = _content(r)
        if name != f"{ds}-t3-{sha256(data).hexdigest()[:16]}.json" or (folder / name).read_bytes() != data:
            raise ValueError(f"T3 evidence changed for {ds}")
        if r["fixture"] != reports["german"][0]["fixture"]:
            raise ValueError("Conflicting T3 fixture evidence")
        _validate(ds, r, reg)
        ordered[ds] = r
    files = _exports(ordered)
    for ds, r in ordered.items():
        files[f"{ds}-t3.md"] = _dataset(r, reports[ds][1])
    files["experiment-t3.md"] = _overview(ordered)
    for name, value in files.items():
        atomic_write(folder / name, value.encode())
    return folder / "experiment-t3.md"
