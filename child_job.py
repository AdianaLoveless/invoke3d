"""Bind a single local worker and its descendants to Invoke's lifetime on Windows."""
import ctypes as c
from ctypes import wintypes as w
import os


class _Limits(c.Structure):
    _fields_ = [
        ("ProcessTime", c.c_int64), ("JobTime", c.c_int64), ("LimitFlags", w.DWORD),
        ("WorkingSetMin", c.c_size_t), ("WorkingSetMax", c.c_size_t),
        ("ActiveProcessLimit", w.DWORD), ("Affinity", c.c_size_t),
        ("PriorityClass", w.DWORD), ("SchedulingClass", w.DWORD),
    ]


class _ExtendedLimits(c.Structure):
    _fields_ = [
        ("BasicLimitInformation", _Limits), ("IoInfo", c.c_uint64 * 6),
        ("ProcessMemoryLimit", c.c_size_t), ("JobMemoryLimit", c.c_size_t),
        ("PeakProcessMemoryUsed", c.c_size_t), ("PeakJobMemoryUsed", c.c_size_t),
    ]


def track(proc, log):
    """Return a close callback. Keep direct process cancellation on restrictive hosts."""
    if os.name != "nt":
        return lambda: None
    dll = c.WinDLL("kernel32", use_last_error=True)
    create = dll.CreateJobObjectW
    create.argtypes, create.restype = [c.c_void_p, w.LPCWSTR], w.HANDLE
    configure = dll.SetInformationJobObject
    configure.argtypes, configure.restype = [w.HANDLE, c.c_int, c.c_void_p, w.DWORD], w.BOOL
    assign = dll.AssignProcessToJobObject
    assign.argtypes, assign.restype = [w.HANDLE, w.HANDLE], w.BOOL
    close = dll.CloseHandle
    close.argtypes, close.restype = [w.HANDLE], w.BOOL
    limits = _ExtendedLimits()
    limits.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    job = create(None, None)
    if job and configure(job, 9, c.byref(limits), c.sizeof(limits)) and assign(job, int(proc._handle)):
        return lambda: close(job)
    err = c.get_last_error()
    if job:
        close(job)
    log.write(f"Job object unavailable ({err}). Using direct child cancellation.\n")
    return lambda: None
