"""Read-only Windows CPU-worker resource measurements; no dependency changes.

Native working-set peaks are process-lifetime peaks, never stage-exclusive peaks.
Interval RSS maxima are sampled lower bounds and include retained allocations.
Sources: https://learn.microsoft.com/windows/win32/api/psapi/ns-psapi-process_memory_counters_ex
and https://learn.microsoft.com/windows/win32/api/processthreadsapi/nf-processthreadsapi-getprocesstimes
"""
from __future__ import annotations

import ctypes
from ctypes import c_uint32, c_uint64, c_size_t, c_void_p
import os
from pathlib import Path
import threading
import time


class MemoryCounters(ctypes.Structure):
    _fields_ = [("cb", c_uint32), ("PageFaultCount", c_uint32)] + [
        (name, c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
        "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage",
        "PeakPagefileUsage", "PrivateUsage")]


class FileTime(ctypes.Structure):
    _fields_ = [("low", c_uint32), ("high", c_uint32)]

    @property
    def ticks(self):
        return (int(self.high) << 32) | int(self.low)


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", c_uint32), ("load_percent", c_uint32)] + [
        (name, c_uint64) for name in ("total_physical", "available_physical", "total_pagefile",
        "available_pagefile", "total_virtual", "available_virtual", "available_extended_virtual")]


def _libraries():
    if os.name != "nt":
        raise RuntimeError("This resource probe is validated only on the Windows reference")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.restype = c_void_p
    kernel.OpenProcess.argtypes = [c_uint32, ctypes.c_int, c_uint32]
    kernel.OpenProcess.restype = c_void_p
    kernel.CloseHandle.argtypes = [c_void_p]
    kernel.CloseHandle.restype = ctypes.c_int
    kernel.GetProcessTimes.argtypes = [c_void_p] + [ctypes.POINTER(FileTime)]*4
    kernel.GetProcessTimes.restype = ctypes.c_int
    kernel.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MemoryStatus)]
    kernel.GlobalMemoryStatusEx.restype = ctypes.c_int
    psapi.GetProcessMemoryInfo.argtypes = [c_void_p, ctypes.POINTER(MemoryCounters), c_uint32]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    return kernel, psapi


def process_snapshot(pid=None):
    kernel, psapi = _libraries()
    current = pid is None or pid == os.getpid()
    handle = kernel.GetCurrentProcess() if current else kernel.OpenProcess(0x0400 | 0x0010, False, int(pid))
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        memory = MemoryCounters()
        memory.cb = ctypes.sizeof(memory)
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(memory), memory.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        created, exited, kernel_time, user_time = (FileTime() for _ in range(4))
        if not kernel.GetProcessTimes(handle, *[ctypes.byref(t) for t in (created, exited, kernel_time, user_time)]):
            raise ctypes.WinError(ctypes.get_last_error())
        return {"pid": os.getpid() if current else int(pid), "creation_filetime_100ns": str(created.ticks),
                "resident_bytes": int(memory.WorkingSetSize),
                "native_lifetime_peak_resident_bytes": int(memory.PeakWorkingSetSize),
                "private_commit_bytes": int(memory.PrivateUsage),
                "native_lifetime_peak_private_commit_bytes": int(memory.PeakPagefileUsage),
                "cpu_seconds": (kernel_time.ticks + user_time.ticks)/10_000_000,
                "page_fault_count": int(memory.PageFaultCount)}
    finally:
        if not current:
            kernel.CloseHandle(handle)


def host_memory_snapshot():
    kernel, _ = _libraries()
    memory = MemoryStatus()
    memory.length = ctypes.sizeof(memory)
    if not kernel.GlobalMemoryStatusEx(ctypes.byref(memory)):
        raise ctypes.WinError(ctypes.get_last_error())
    return {"total_physical_bytes": int(memory.total_physical),
            "available_physical_bytes": int(memory.available_physical), "memory_load_percent": int(memory.load_percent)}


def logical_storage(path):
    path = Path(path)
    if not path.exists():
        return {"file_count": 0, "logical_bytes": 0}
    if not path.is_dir() or path.is_symlink():
        raise ValueError("Storage accounting requires a directory without a symbolic-link root")
    count, total = 0, 0
    for child in path.rglob("*"):
        if child.is_symlink():
            raise ValueError("Storage accounting does not follow symbolic links")
        if child.is_file():
            count += 1
            total += child.stat().st_size
    return {"file_count": count, "logical_bytes": total}


class ResourceMonitor:
    """Current-process monitor. Use a fresh worker for a cell-level native peak."""

    def __init__(self, interval_seconds=.2, on_sample=None):
        if not .02 <= interval_seconds <= 5:
            raise ValueError("Sampling interval must be between .02 and 5 seconds")
        self.interval = float(interval_seconds)
        self.callback = on_sample
        self.errors = []
        self.count, self.peak, self.max_gap = 0, 0, 0.
        self.started = False

    def _sample(self):
        stamp = time.perf_counter()
        snapshot = process_snapshot()
        if snapshot["creation_filetime_100ns"] != self.baseline["creation_filetime_100ns"]:
            raise RuntimeError("Process identity changed during measurement")
        self.count += 1
        self.peak = max(self.peak, snapshot["resident_bytes"])
        self.max_gap = max(self.max_gap, stamp-self.last_stamp)
        self.last_stamp, self.last = stamp, snapshot
        if self.callback:
            try:
                self.callback(snapshot, stamp-self.start_stamp)
            except Exception as error:
                self.errors.append(f"Observer {type(error).__name__}: {error}")
                self.callback = None

    def _loop(self):
        while not self.event.wait(self.interval):
            try:
                self._sample()
            except Exception as error:
                self.errors.append(f"{type(error).__name__}: {error}")
                # Do not let a failed observer create an unbounded error log.
                break

    def start(self):
        if self.started:
            raise RuntimeError("A monitor cannot be restarted")
        self.started = True
        self.baseline = process_snapshot()
        self.host_before = host_memory_snapshot()
        self.start_stamp = self.last_stamp = time.perf_counter()
        self.last = self.baseline
        self.event = threading.Event()
        self._sample()
        self.thread = threading.Thread(target=self._loop, name="resource-observer", daemon=True)
        self.thread.start()
        return self

    def stop(self):
        if not self.started or hasattr(self, "result"):
            raise RuntimeError("Monitor must be running exactly once")
        self.event.set()
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            raise RuntimeError("Resource observer did not stop; measurement is incomplete")
        try:
            self._sample()
        except Exception as error:
            self.errors.append(f"Final sample {type(error).__name__}: {error}")
        try:
            host_after = host_memory_snapshot()
        except Exception as error:
            self.errors.append(f"Host sample {type(error).__name__}: {error}")
            host_after = None
        self.result = {"schema_version": 1, "status": "passed" if not self.errors else "failed",
            "scope": "current worker process; child processes excluded",
            "native_peak_scope": "process lifetime through final self-snapshot, including imports/gates/retained allocations",
            "sampled_peak_scope": "interval maximum process RSS; sampled lower bound, not stage-exclusive memory",
            "elapsed_seconds": time.perf_counter()-self.start_stamp,
            "cpu_seconds": self.last["cpu_seconds"]-self.baseline["cpu_seconds"],
            "native_lifetime_peak_resident_bytes": self.last["native_lifetime_peak_resident_bytes"],
            "native_lifetime_peak_private_commit_bytes": self.last["native_lifetime_peak_private_commit_bytes"],
            "sampled_interval_peak_resident_bytes": self.peak, "sample_count": self.count,
            "requested_sample_interval_seconds": self.interval, "max_sample_gap_seconds": self.max_gap,
            "baseline": self.baseline, "final": self.last, "host_before": self.host_before,
            "host_after": host_after, "errors": self.errors}
        return self.result

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, traceback):
        self.stop()
