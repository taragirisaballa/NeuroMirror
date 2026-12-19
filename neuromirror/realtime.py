import ctypes
import ctypes.util
import gc
import os
import sys
import threading
from contextlib import contextmanager

THREAD_TIME_CONSTRAINT_POLICY = 2


class _Timebase(ctypes.Structure):
    _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]


class _TimeConstraint(ctypes.Structure):
    _fields_ = [
        ("period", ctypes.c_uint32),
        ("computation", ctypes.c_uint32),
        ("constraint", ctypes.c_uint32),
        ("preemptible", ctypes.c_int),
    ]


def promote_current_thread(period, computation, constraint):
    if not 0 < computation <= constraint:
        raise ValueError("need 0 < computation <= constraint")
    try:
        if sys.platform == "darwin":
            return _promote_mach(period, computation, constraint)
        if sys.platform.startswith("linux"):
            priority = os.sched_get_priority_min(os.SCHED_FIFO)
            os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(priority))
            return True
    except (OSError, AttributeError):
        return False
    return False


def _promote_mach(period, computation, constraint):
    libc = ctypes.CDLL(ctypes.util.find_library("c"))
    timebase = _Timebase()
    libc.mach_timebase_info(ctypes.byref(timebase))

    def ticks(seconds):
        return min(int(seconds * 1e9 * timebase.denom / timebase.numer), 2**32 - 1)

    policy = _TimeConstraint(ticks(period), ticks(computation), ticks(constraint), 1)
    libc.pthread_self.restype = ctypes.c_void_p
    libc.pthread_mach_thread_np.argtypes = [ctypes.c_void_p]
    libc.pthread_mach_thread_np.restype = ctypes.c_uint32
    libc.thread_policy_set.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    thread = libc.pthread_mach_thread_np(libc.pthread_self())
    count = ctypes.sizeof(policy) // ctypes.sizeof(ctypes.c_uint32)
    return libc.thread_policy_set(thread, THREAD_TIME_CONSTRAINT_POLICY, ctypes.byref(policy), count) == 0


_quiet = threading.Lock()
_holders = 0


@contextmanager
def quiet_gc():
    global _holders
    with _quiet:
        if _holders == 0:
            gc.collect()
        gc.freeze()
        _holders += 1
    try:
        yield
    finally:
        with _quiet:
            _holders -= 1
            if _holders == 0:
                gc.unfreeze()
