"""The claim register checker passes matching evidence and reports every kind of mismatch."""
from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import claim_evidence as checker
from scripts import claim_aggregates as aggregates


def _row(**fields):
    row = {"claim_id": "X-01", "rq": "RQ1", "output": "T2", "claim": "claim", "status": "supported",
           "source": "table.md", "check": "text", "evidence": "", "note": ""}
    row.update(fields)
    return row


class ClaimEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "table.md").write_text("**240/384 means matched**\nat   four decimals. | 0.8516 |\n",
                                            encoding="utf-8")
        (self.root / "record.json").write_text(json.dumps(
            {"overall": {"stages": 32468, "done": True}, "items": [{"name": "RW-RF"}]}), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def check(self, **fields):
        return checker.check_row(_row(**fields), root=self.root)

    def test_text_ignores_bold_and_whitespace(self):
        self.assertEqual(self.check(evidence="240/384 means matched at four decimals. && | 0.8516 |"), [])

    def test_changed_number_fails(self):
        self.assertEqual(len(self.check(evidence="241/384 means matched")), 1)

    def test_empty_snippet_fails(self):
        self.assertEqual(len(self.check(evidence="240/384 &&  ")), 1)

    def test_json_paths_and_types(self):
        self.assertEqual(self.check(source="record.json", check="json",
                                    evidence="overall.stages=32468;overall.done=true;items[0].name=RW-RF"), [])
        problems = self.check(source="record.json", check="json", evidence="overall.stages=32467;overall.missing=1")
        self.assertEqual(len(problems), 2)

    def test_glob_counts_files(self):
        self.assertEqual(self.check(check="glob", evidence="*.md=1"), [])
        self.assertEqual(len(self.check(check="glob", evidence="*.md=2")), 1)
        self.assertEqual(len(self.check(check="glob", evidence="*.md=1;*.png=1")), 1)

    def test_open_items_are_excluded_from_evidence_count(self):
        register = self.root / "claims.csv"
        with register.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, checker.COLUMNS)
            writer.writeheader()
            writer.writerow(_row(source=str(self.root / "table.md"), evidence="240/384"))
            writer.writerow(_row(claim_id="X-02", status="open", check="none"))
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(checker.main(["--register", str(register)]), 0)
        self.assertIn("1/1 evidence checks passed. 1 open item skipped. 2 register rows", output.getvalue())

    def test_aggregate_checks_all_recall_triggers_and_required_fields(self):
        report = self.root / "compas-a-reliability-example.json"
        triggers = {"1000": ["group_1_recall"], "1001": ["group_1_recall"]}
        data = {"comparisons": [{"left": "RW-RF", "right": "B-RF",
                                 "joint_improvement": {"evaluable": 2, "numerator": 2},
                                 "recall_deterioration": {"positive_seeds": [1000, 1001], "numerator": 2,
                                                          "triggered_by_seed": triggers}}]}
        report.write_text(json.dumps(data), encoding="utf-8")
        evidence = "compas_recall pairs=2;joint=2;losses=2;reference_only=2"
        check = lambda spec: self.check(source=".", check="aggregate", evidence=spec)
        self.assertEqual(check(evidence), [])
        self.assertTrue(check("compas_recall pairs=2"))
        self.assertTrue(check(evidence + ";pairs=2"))
        self.assertTrue(check("missing pairs=2"))
        triggers["1001"] = ["group_0_recall"]
        report.write_text(json.dumps(data), encoding="utf-8")
        self.assertEqual(check(evidence), ["compas_recall.reference_only is 1, expected 2"])

    def test_rejected_candidates_reverse_the_guard_comparison_and_skip_missing(self):
        def directions(ba, gap):
            return {"endpoints": {aggregates.BA: {"direction": ba}, aggregates.GAP: {"direction": gap}}}

        pairs = {("Guard[0]", "RW-RF"): directions({"a": -1}, {"a": 1}),
                 ("Guard[0]", "CEO(ADB)"): directions({"b": 1, "c": -1, "d": None},
                                                       {"b": -1, "c": 1, "d": None})}
        choices = {"Guard[0]": {"a": {"selected_role": "candidate"}, "b": {"selected_role": "fallback"},
                                "c": {"selected_role": "fallback"},
                                "d": {"selected_role": "fallback", "candidate_status": "failed"}}}
        self.assertEqual(aggregates._guard_counts(pairs, choices, 0),
                         dict(evaluated=3, accepted=1, wider=1, both=1, worse=2, rejected_worse=1, missing=1))

    def test_duplicate_endpoint_fails_even_when_file_and_row_counts_are_unchanged(self):
        path = self.root / "endpoints.tsv"
        path.write_text("dataset\tkind\tendpoint\ngerman\tdid\taccuracy\ngerman\tdid\taccuracy\n",
                        encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate endpoint"):
            aggregates._endpoint_groups(path, "german")

    def test_joint_flags_distinguish_fixed_checks_and_missing_blocks(self):
        header = "experiment\tcontrast\tdataset\tleft\t"
        fixed = "A\tC5\tadult\tCEO(B-LR)\t"
        variable = "A\tC5\tadult\tCEO(ADB)\t"
        (self.root / "experiment-t5.tsv").write_text(
            header + "verified_fixed\n" + fixed + "True\n" + variable + "False\n", encoding="utf-8")
        (self.root / "experiment-t5-blocks.tsv").write_text(
            header + "matched\tjoint_improvement\n" + fixed + "True\tFalse\n" +
            variable + "True\tTrue\n" + variable + "False\t\n", encoding="utf-8")
        self.assertEqual(aggregates.joint_events(self.root),
                         dict(CEO_fixed=1, CEO_fixed_joint=0, CEO_variable=1, CEO_variable_joint=1))

    def test_missing_source_and_status_rules(self):
        self.assertEqual(self.check(source="gone.md", evidence="x"), ["missing source gone.md"])
        self.assertEqual(len(self.check(check="none")), 1)
        self.assertEqual(self.check(check="none", status="open"), [])
        self.assertEqual(len(self.check(status="maybe", evidence="240/384")), 1)

    def test_repository_register_matches_sources(self):
        rows = checker.load()
        failures = {row["claim_id"]: checker.check_row(row) for row in rows}
        self.assertEqual({k: v for k, v in failures.items() if v}, {})
        self.assertTrue(all(row["status"] == "open" for row in rows if row["check"] == "none"))


if __name__ == "__main__":
    unittest.main()
