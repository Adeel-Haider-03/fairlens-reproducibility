import os
from copy import deepcopy
import unittest
from unittest.mock import patch

from scripts import pilot_tree_memory as memory


def counters(pid, rss, created=None):
    return {"pid": pid, "resident_bytes": rss, "creation_filetime_100ns": str(created or pid)}


class TreeMemoryTests(unittest.TestCase):
    def test_independent_process_peaks_are_never_added_across_polls(self):
        monitor = memory.ProcessTreeMonitor()
        monitor.pid = 10
        first = {10: counters(10, 90), 20: counters(20, 15), 30: counters(30, 35)}
        second = {10: counters(10, 25), 20: counters(20, 5), 30: counters(30, 80)}
        with patch.object(memory, "_children", return_value={10: [20], 20: [30]}):
            for snapshots in (first, second):
                with patch.object(memory, "process_snapshot", side_effect=snapshots.__getitem__):
                    monitor._poll()
        summary = monitor.summary(20)
        self.assertEqual(summary["worker_tree_peak"]["resident_bytes"], 140)
        self.assertEqual(summary["adb_tree_peak"]["resident_bytes"], 85)
        self.assertEqual(summary["adb_tree_peak"]["poll"], 2)
        memory.validate_tree_summary(summary, 10, 20)
        for key in ("worker_tree_peak", "adb_tree_peak"):
            changed = deepcopy(summary)
            changed[key]["processes"][-1]["resident_bytes"] += 1
            with self.assertRaises(ValueError):
                memory.validate_tree_summary(changed, 10, 20)

    def test_missing_and_recycled_children_are_reported_without_guessing(self):
        monitor = memory.ProcessTreeMonitor()
        monitor.pid = 10
        with patch.object(memory, "_children", return_value={10: [7, 20]}):
            for born in (20, 200):
                def read(pid):
                    if pid == 7:
                        raise OSError("already exited")
                    return counters(pid, 100, born if pid == 20 else 10)
                with patch.object(memory, "process_snapshot", side_effect=read):
                    monitor._poll()
        summary = monitor.summary(20)
        self.assertEqual(summary["unreadable_branches"], 2)
        self.assertIsNone(summary["adb_tree_peak"])
        memory.validate_tree_summary(summary, 10, 20)

    @unittest.skipUnless(os.name == "nt", "requires Windows Toolhelp")
    def test_windows_snapshot_reads_current_worker(self):
        with memory.ProcessTreeMonitor() as monitor:
            pass
        evidence = monitor.summary(None)
        memory.validate_tree_summary(evidence, os.getpid(), None)
        self.assertGreater(evidence["worker_tree_peak"]["resident_bytes"], 0)
