import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.resource_monitor import ResourceMonitor, logical_storage, host_memory_snapshot


class StorageTests(unittest.TestCase):
    def test_logical_size_is_file_payload_not_resident_memory(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            (folder/"a").write_bytes(b"abc")
            (folder/"sub").mkdir()
            (folder/"sub"/"b").write_bytes(b"12345")
            self.assertEqual(logical_storage(folder),{"file_count":2,"logical_bytes":8})
            with self.assertRaises(ValueError):
                logical_storage(folder/"a")


@unittest.skipUnless(os.name=="nt","Windows reference native API")
class ResourceTests(unittest.TestCase):
    def test_callback_failure_retains_failed_measurement(self):
        def bad_callback(*args):
            raise ValueError("observer fixture")
        monitor = ResourceMonitor(.03, bad_callback).start()
        result = monitor.stop()
        self.assertEqual(result["status"], "failed")
        self.assertIn("observer fixture", result["errors"][0])
        self.assertGreater(result["final"]["resident_bytes"], 0)

    def test_fresh_child_reports_native_peak_after_touched_allocation(self):
        code='''
from scripts.resource_monitor import ResourceMonitor
import json,time
m=ResourceMonitor(.03).start()
block=bytearray(32*1024*1024)
for i in range(0,len(block),4096): block[i]=1
time.sleep(.15)
result=m.stop()
print(json.dumps(result))
'''
        completed=subprocess.run([sys.executable,"-c",code],cwd=Path(__file__).resolve().parents[1],capture_output=True,text=True,check=True)
        result=json.loads(completed.stdout)
        self.assertEqual(result["status"],"passed")
        self.assertGreater(result["final"]["resident_bytes"]-result["baseline"]["resident_bytes"],24*1024*1024)
        self.assertGreaterEqual(result["native_lifetime_peak_resident_bytes"],result["final"]["resident_bytes"])
        self.assertGreaterEqual(result["sample_count"],3)
        self.assertGreaterEqual(result["cpu_seconds"],0)
        self.assertIn("lifetime",result["native_peak_scope"])

    def test_host_memory_is_bounded_and_unavailable_is_never_zero_filled(self):
        snapshot=host_memory_snapshot()
        self.assertGreater(snapshot["total_physical_bytes"],0)
        self.assertGreaterEqual(snapshot["available_physical_bytes"],0)
        self.assertLessEqual(snapshot["available_physical_bytes"],snapshot["total_physical_bytes"])
        from scripts.resource_monitor import process_snapshot
        with self.assertRaises(OSError):
            process_snapshot(0x7fffffff)


if __name__=="__main__":
    unittest.main()
