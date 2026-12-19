"""Portable analysis must recognize old training records without admitting new attempts."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from scripts import historical_replay as replay, t3_fixture


class HistoricalReplayTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.artifacts = self.root / "artifacts"
        self.artifacts.mkdir()
        self.archive = self.root / "archive.zip"

    def test_bad_archive_and_missing_store_are_rejected_without_creating_them(self):
        self.archive.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "preservation ZIP"):
            replay.validate_history(self.artifacts, self.archive)
        with self.assertRaisesRegex(ValueError, "artifacts directory"):
            replay.validate_history(self.root / "new" / "artifacts", self.archive)
        self.assertEqual(list(self.artifacts.iterdir()), [])
        self.assertFalse((self.root / "new").exists())

    def test_rejects_runner_changes_and_partial_status_inventory_before_analysis(self):
        with (patch.object(replay, "_paths", return_value=(self.artifacts, self.archive)),
              patch.object(replay.run_legacy, "admit", side_effect=AssertionError("training admission")),
              patch.object(replay.t2_inputs, "load_inputs", side_effect=AssertionError("analysis"))):
            with patch.object(replay.run_legacy, "_sources", return_value={}):
                with self.assertRaisesRegex(ValueError, "runner sources"):
                    replay.validate_history(self.artifacts, self.archive)
            (self.artifacts / "track-l-v1").mkdir()
            with self.assertRaisesRegex(ValueError, "status inventory"):
                replay.validate_history(self.artifacts, self.archive)

    def test_store_change_is_local_to_historical_readers_and_restored_on_error(self):
        original = replay.t2_inputs.ROOT, replay.t2_sources.ARCHIVE
        training = replay.run_legacy.STORE, replay.bind.ARCHIVE
        with self.assertRaisesRegex(ValueError, "interrupted"):
            with replay._locations(self.artifacts, self.archive):
                self.assertEqual((replay.t2_inputs.ROOT, replay.t2_sources.ARCHIVE), (self.root, self.archive))
                self.assertEqual((replay.run_legacy.STORE, replay.bind.ARCHIVE), training)
                raise ValueError("interrupted")
        self.assertEqual((replay.t2_inputs.ROOT, replay.t2_sources.ARCHIVE), original)

    def test_replay_cannot_overwrite_reference_or_input_stores(self):
        with patch.object(replay, "_paths", return_value=(self.artifacts, self.archive)):
            for target in (self.artifacts / "track-l-v1", replay.ROOT / "paper/tables"):
                with self.subTest(target=target), self.assertRaisesRegex(ValueError, "separate output"):
                    replay.replay_t2(target, self.artifacts, self.archive)

    def test_source_pins_match_all_released_fixture_implementations(self):
        paths = list((replay.ROOT / "paper/tables").glob("*-t3-*.json"))
        self.assertEqual(len(paths), 4)
        self.assertEqual(len(replay.FIXTURE_SOURCES), 5)
        for path in paths:
            hashes = json.loads(path.read_bytes())["fixture"]["implementation"]["source_sha256"]
            for (_, relative), expected in replay.FIXTURE_SOURCES.items():
                self.assertEqual(hashes[relative], expected)

    def test_local_record_cannot_authorize_an_altered_implementation(self):
        package, relative = next(iter(replay.FIXTURE_SOURCES))
        ref = {"installed_file_integrity": {"original": True}}
        local = {"local": True}
        reader = Mock(return_value=b"unregistered file with matching local RECORD")
        with self.assertRaisesRegex(ValueError, "fixture implementation"):
            replay._fixture_source(reader, local, ref, package, relative)
        reader.assert_called_once_with({"installed_file_integrity": local}, package, relative)
        self.assertEqual(ref["installed_file_integrity"], {"original": True})
        reader.side_effect = ValueError("mismatched local RECORD")
        with self.assertRaisesRegex(ValueError, "mismatched local RECORD"):
            replay._fixture_source(reader, local, ref, package, relative)

    def test_fixture_context_rejects_another_reference_and_restores_the_readers(self):
        old = t3_fixture.portable.REFERENCE_STORE, t3_fixture._installed
        target = self.artifacts / "full-recipes-eg-contract"
        target.mkdir()
        expected = json.loads(t3_fixture.portable.REFERENCE_ENV.read_bytes())["environment"]
        with (patch.object(replay.environment, "isolated", return_value=True),
              patch.object(replay.environment, "environment_identity", return_value=expected),
              patch.object(replay.environment, "verify_record_files") as check):
            with self.assertRaisesRegex(ValueError, "registered T3 environment"):
                with replay.fixture_store(self.artifacts):
                    self.assertEqual(t3_fixture.portable.REFERENCE_STORE, target)
                    t3_fixture._installed({}, "aif360", t3_fixture.ADB_SOURCE)
            check.assert_not_called()
        self.assertEqual((t3_fixture.portable.REFERENCE_STORE, t3_fixture._installed), old)


if __name__ == "__main__":
    unittest.main()
