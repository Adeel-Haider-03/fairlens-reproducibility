"""Sample Windows working sets for a timing worker and its live descendants during the adapter call."""
import ctypes
from collections import defaultdict
from functools import lru_cache
import math
import os
import threading
from time import perf_counter

from scripts.resource_monitor import process_snapshot


SCOPE = "adapter interval, working sets read successively within each poll; shared pages can be counted more than once"


# Layout of PROCESSENTRY32W in tlhelp32.h, including ULONG_PTR on 64-bit Windows.
class ProcessEntry(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint32), ("usage", ctypes.c_uint32), ("pid", ctypes.c_uint32),
        ("heap_id", ctypes.c_size_t), ("module_id", ctypes.c_uint32), ("threads", ctypes.c_uint32),
        ("parent", ctypes.c_uint32), ("priority", ctypes.c_int32), ("flags", ctypes.c_uint32),
        ("executable", ctypes.c_wchar * 260),
    ]


@lru_cache(maxsize=1)
def _kernel():
    dll = ctypes.WinDLL("kernel32", use_last_error=True)
    dll.CreateToolhelp32Snapshot.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    dll.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    for function in (dll.Process32FirstW, dll.Process32NextW):
        function.argtypes = [ctypes.c_void_p, ctypes.POINTER(ProcessEntry)]
        function.restype = ctypes.c_int
    dll.CloseHandle.argtypes = [ctypes.c_void_p]
    dll.CloseHandle.restype = ctypes.c_int
    return dll


def _children():
    kernel = _kernel()
    handle = kernel.CreateToolhelp32Snapshot(0x2, 0)  # TH32CS_SNAPPROCESS
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    children = defaultdict(list)
    try:
        entry = ProcessEntry()
        entry.size = ctypes.sizeof(entry)
        found = kernel.Process32FirstW(handle, ctypes.byref(entry))
        while found:
            children[entry.parent].append(entry.pid)
            found = kernel.Process32NextW(handle, ctypes.byref(entry))
        if ctypes.get_last_error() != 18:  # ERROR_NO_MORE_FILES
            raise ctypes.WinError(ctypes.get_last_error())
        return children
    finally:
        kernel.CloseHandle(handle)


def _witness(poll, rows):
    return {"poll": poll, "resident_bytes": sum(row["resident_bytes"] for row in rows), "processes": rows}


class ProcessTreeMonitor:
    def __init__(self, interval=.5):
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("Expected a positive polling interval")
        self.interval = interval
        self.pid = os.getpid()
        self.polls = self.missed_polls = self.missed_branches = 0
        self.peak = None
        self.child_peaks = {}
        self.last = None
        self.max_gap = 0.
        self.stop = threading.Event()
        self.observer_error = None

    def _poll(self):
        now = perf_counter()
        if self.last is not None:
            self.max_gap = max(self.max_gap, now - self.last)
        self.last = now
        self.polls += 1
        try:
            children = _children()
            root = process_snapshot(self.pid)
        except OSError:
            self.missed_polls += 1
            return
        rows = []
        branches = defaultdict(list)
        visited = {self.pid}
        pending = [(root, None, None)]
        while pending:
            snap, parent, branch = pending.pop()
            pid = snap["pid"]
            row = {k: snap[k] for k in ("pid", "creation_filetime_100ns", "resident_bytes")}
            rows.append({**row, "parent_pid": parent})
            if branch is not None:
                branches[branch].append(rows[-1])
            for child in children.get(pid, ()):
                if child in visited:
                    continue
                visited.add(child)
                try:
                    child_snap = process_snapshot(child)
                except OSError:  # A descendant may exit between enumeration and the counter read.
                    self.missed_branches += 1
                    continue
                if int(child_snap["creation_filetime_100ns"]) < int(snap["creation_filetime_100ns"]):
                    self.missed_branches += 1
                    continue
                identity = branch or (child, child_snap["creation_filetime_100ns"])
                pending.append((child_snap, pid, identity))
        worker = _witness(self.polls, rows)
        if self.peak is None or worker["resident_bytes"] > self.peak["resident_bytes"]:
            self.peak = worker
        for identity, members in branches.items():
            peak = _witness(self.polls, members)
            old = self.child_peaks.get(identity)
            if old is None or peak["resident_bytes"] > old["resident_bytes"]:
                self.child_peaks[identity] = peak

    def _loop(self):
        try:
            while not self.stop.wait(self.interval):
                self._poll()
        except Exception as error:
            self.observer_error = error

    def __enter__(self):
        self._poll()
        self.thread = threading.Thread(target=self._loop, name="tree-memory-observer", daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        if self.observer_error is not None:
            raise RuntimeError("Adapter process-tree observer failed") from self.observer_error
        self._poll()

    def summary(self, adb_child_pid):
        matching = [v for (pid, _), v in self.child_peaks.items() if pid == adb_child_pid]
        return {"scope": SCOPE,
                "worker_pid": self.pid, "adb_child_pid": adb_child_pid, "interval_seconds": self.interval,
                "polls": self.polls, "failed_polls": self.missed_polls, "unreadable_branches": self.missed_branches,
                "max_poll_gap_seconds": self.max_gap, "worker_tree_peak": self.peak,
                "adb_tree_peak": matching[0] if len(matching) == 1 else None}


def validate_tree_summary(summary, worker_pid, adb_pid):
    """Check each retained peak against the per-process readings from its winning poll."""
    def require(ok):
        if not ok:
            raise ValueError("Invalid sampled adapter process-tree evidence")

    require(summary["scope"] == SCOPE and summary["worker_pid"] == worker_pid and summary["adb_child_pid"] == adb_pid)
    polls = summary["polls"]
    require(type(polls) is int and polls >= 2)
    require(type(summary["failed_polls"]) is int and 0 <= summary["failed_polls"] <= polls)
    require(type(summary["unreadable_branches"]) is int and summary["unreadable_branches"] >= 0)
    require(all(math.isfinite(summary[k]) and summary[k] > 0 for k in ("interval_seconds", "max_poll_gap_seconds")))
    worker, adb = summary["worker_tree_peak"], summary["adb_tree_peak"]
    require((worker is None) == (summary["failed_polls"] == polls))
    for peak, root, parent in ((worker, worker_pid, None), (adb, adb_pid, worker_pid)):
        if peak is None:
            continue
        require(type(peak["poll"]) is int and 1 <= peak["poll"] <= polls and root is not None)
        rows = peak["processes"]
        require(bool(rows) and rows[0]["pid"] == root and rows[0]["parent_pid"] == parent)
        seen = {}
        for row in rows:
            pid, born = row["pid"], row["creation_filetime_100ns"]
            require(type(pid) is int and pid > 0 and pid not in seen)
            require(isinstance(born, str) and born.isdecimal() and type(row["resident_bytes"]) is int and row["resident_bytes"] > 0)
            if pid != root:
                ppid = row["parent_pid"]
                require(ppid in seen and seen[ppid] <= int(born))
            seen[pid] = int(born)
        require(sum(row["resident_bytes"] for row in rows) == peak["resident_bytes"])
    if adb is not None:
        require(worker is not None and adb["resident_bytes"] <= worker["resident_bytes"])
