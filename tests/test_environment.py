import json
import base64
import hashlib
import importlib.metadata
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from research.artifacts import canonical_hash, _file_hash
from research.environment import environment_identity, check_environment_report, verify_record_files


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest = self.root / "wheels.json"
        self.lock = self.root / "lock.txt"
        self.lock.write_text("example==1")
        self.manifest.write_text(json.dumps({"python":"3.11.0", "system":"Windows", "machine":"AMD64",
                                            "packages":{"example":"1"}}))

    def tearDown(self):
        self.temp.cleanup()

    def identity(self, distributions=None, python="3.11.0"):
        if distributions is None:
            distributions = [SimpleNamespace(metadata={"Name":"example"},version="1")]
        with patch("research.environment.LOCK", self.lock), patch("research.environment.WHEELS", self.manifest), \
             patch("research.environment.metadata.distributions", return_value=distributions), \
             patch("research.environment.platform.python_version", return_value=python), \
             patch("research.environment.platform.system", return_value="Windows"), \
             patch("research.environment.platform.machine", return_value="AMD64"):
            return environment_identity()

    def test_exact_closure_and_lock_hash(self):
        first = self.identity()
        self.lock.write_text("changed")
        self.assertNotEqual(first, self.identity())

    def test_extra_missing_and_wrong_version_rejected(self):
        for packages in ([], [SimpleNamespace(metadata={"Name":"example"},version="2")],
                         [SimpleNamespace(metadata={"Name":"example"},version="1"),SimpleNamespace(metadata={"Name":"extra"},version="1")]):
            with self.assertRaisesRegex(RuntimeError, "closure differs"):
                self.identity(packages)

    def test_different_python_is_separate_environment_block(self):
        with self.assertRaisesRegex(RuntimeError, "Python/platform"):
            self.identity(python="3.11.9")

    def test_report_must_match_environment_and_pass_isolation(self):
        identity = self.identity()
        path = self.root / "report.json"
        report = {"status":"passed", "environment":identity, "environment_id":canonical_hash(identity),
                  "isolated":True,"pip_check_returncode":0,"kind":"reference_environment",
                  "validator_sha256":_file_hash(Path(__file__).resolve().parents[1]/"scripts/validate_reference_environment.py"),
                  "installed_file_integrity":{"hashed_files_verified":1},"imports":{}}
        with patch("research.environment.environment_identity",return_value=identity), \
             patch("research.environment.isolated",return_value=True), \
             patch("research.environment.scientific_imports",return_value={}), \
             patch("research.environment.verify_record_files",return_value={"hashed_files_verified":1}):
            path.write_text(json.dumps(report))
            self.assertEqual(check_environment_report(path),identity)
            with patch("research.environment.isolated",return_value=False):
                with self.assertRaisesRegex(RuntimeError,"Current scientific imports"):
                    check_environment_report(path)
            with patch("research.environment.scientific_imports",return_value={"numpy":"outside"}):
                with self.assertRaisesRegex(RuntimeError,"Current scientific imports"):
                    check_environment_report(path)
            report["isolated"]=False
            path.write_text(json.dumps(report))
            with self.assertRaises(RuntimeError):
                check_environment_report(path)

    def test_lock_export_rejects_wrong_direct_pin(self):
        from scripts.build_reference_lock import closure
        with patch("scripts.build_reference_lock.metadata.version",return_value="0.0.0"):
            with self.assertRaisesRegex(ValueError,"direct dependency"):
                closure()

    def test_record_audit_checks_source_and_separates_regenerable_bytecode(self):
        source = self.root / "example.py"
        source.write_bytes(b"source")
        entries=[]
        for name in ("example.py","example.pyc"):
            entry=importlib.metadata.PackagePath(name)
            digest=base64.urlsafe_b64encode(hashlib.sha256(b"source").digest()).rstrip(b"=").decode()
            entry.hash=importlib.metadata.FileHash("sha256="+digest)
            entries.append(entry)
        dist=SimpleNamespace(metadata={"Name":"example"},files=entries,
                             locate_file=lambda p:self.root/p,read_text=lambda name:"fixture record")
        with patch("research.environment.metadata.distributions",return_value=[dist]):
            result=verify_record_files()
            self.assertEqual(result["hashed_files_verified"],1)
            self.assertEqual(result["regenerable_bytecode_entries"],1)
            source.write_bytes(b"changed source")
            with self.assertRaisesRegex(RuntimeError,"differs from RECORD"):
                verify_record_files()
    def test_shared_launcher_requires_matching_record_and_identical_entry_point(self):
        folder=self.root/"Scripts"
        folder.mkdir()
        (folder/"tool.exe").write_bytes(b"generated launcher")
        distributions=[]
        for name,content in (("earlier",b"earlier launcher"),("later",b"generated launcher")):
            entry=importlib.metadata.PackagePath("tool.exe")
            digest=base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode()
            entry.hash=importlib.metadata.FileHash("sha256="+digest)
            ep=importlib.metadata.EntryPoint(name="tool",value="module:main",group="console_scripts")
            distributions.append(SimpleNamespace(metadata={"Name":name},files=[entry],entry_points=[ep],
                locate_file=lambda p:folder/p,read_text=lambda name:"record"))
        with patch("research.environment.metadata.distributions",return_value=distributions), \
             patch("research.environment.sys.prefix",str(self.root)):
            result=verify_record_files()
            self.assertEqual(result["hashed_files_verified"],1)
            self.assertEqual(result["shared_generated_launchers"]["tool.exe"]["matching_record_owners"],["later"])
            distributions[0].entry_points=[importlib.metadata.EntryPoint(name="tool",value="different:main",group="console_scripts")]
            with self.assertRaisesRegex(RuntimeError,"differs from RECORD"):
                verify_record_files()
            for dist in distributions:
                dist.entry_points=[importlib.metadata.EntryPoint(name="tool",value="",group="console_scripts")]
            with self.assertRaisesRegex(RuntimeError,"differs from RECORD"):
                verify_record_files()
            for dist in distributions:
                dist.entry_points=[importlib.metadata.EntryPoint(name="tool",value="module:main",group="console_scripts")]
            with patch("research.environment.sys.prefix",str(self.root/"different")):
                with self.assertRaisesRegex(RuntimeError,"differs from RECORD"):
                    verify_record_files()


if __name__ == "__main__":
    unittest.main()
