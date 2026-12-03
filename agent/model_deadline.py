"""Wait for loopback I/O with a monotonic deadline on Windows."""

from concurrent.futures import Future
from math import ceil
import sys
import threading
import time

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create_timer = kernel.CreateWaitableTimerExW
    create_timer.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD)
    create_timer.restype = wintypes.HANDLE
    set_timer = kernel.SetWaitableTimer
    set_timer.argtypes = (wintypes.HANDLE, ctypes.POINTER(ctypes.c_longlong), wintypes.LONG,
                          wintypes.LPVOID, wintypes.LPVOID, wintypes.BOOL)
    set_timer.restype = wintypes.BOOL
    create_event = kernel.CreateEventW
    create_event.argtypes = (wintypes.LPVOID, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR)
    create_event.restype = wintypes.HANDLE
    set_event = kernel.SetEvent
    set_event.argtypes = (wintypes.HANDLE,)
    set_event.restype = wintypes.BOOL
    wait = kernel.WaitForMultipleObjects
    wait.argtypes = (wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE), wintypes.BOOL, wintypes.DWORD)
    wait.restype = wintypes.DWORD
    close = kernel.CloseHandle
    close.argtypes = (wintypes.HANDLE,)
    close.restype = wintypes.BOOL

    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION = 0x00000002
    SYNCHRONIZE = 0x00100000
    TIMER_MODIFY_STATE = 0x0002
    INFINITE = 0xFFFFFFFF
    COMPLETED = 0  # WAIT_OBJECT_0, the first handle in the wait set.
    TIMER_SIGNALED = 1


def windows_exchange(deadline, exchange, abort):
    """Return None when a high-resolution wait is unavailable before starting I/O."""
    if sys.platform != "win32":
        return None
    timer = create_timer(None, None, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, SYNCHRONIZE | TIMER_MODIFY_STATE)
    if not timer:
        return None
    done = create_event(None, False, False, None)
    if not done:
        close(timer)
        return None

    def arm():
        # Win32 uses negative relative intervals in 100 ns units.
        ticks = ctypes.c_longlong(-max(1, ceil((deadline - time.perf_counter()) * 10_000_000)))
        return set_timer(timer, ctypes.byref(ticks), 0, None, None, False)

    outcome = Future()
    handle_lock = threading.Lock()
    waiter_open = True

    def worker():
        try:
            outcome.set_result(exchange())
        except BaseException as exc:
            outcome.set_exception(exc)
        finally:
            with handle_lock:
                if waiter_open:
                    set_event(done)

    try:
        if not arm():
            return None
        thread = threading.Thread(target=worker, name="ollama-http", daemon=True)
        try:
            thread.start()
        except RuntimeError:
            return None

        handles = (wintypes.HANDLE * 2)(done, timer)
        try:
            while True:
                signal = wait(2, handles, False, INFINITE)
                if signal == COMPLETED:
                    return outcome.result()
                if signal != TIMER_SIGNALED:
                    raise ctypes.WinError(ctypes.get_last_error())
                if time.perf_counter() >= deadline or not arm():
                    raise TimeoutError
        except BaseException:
            if not outcome.done():
                abort()
            raise
    finally:
        with handle_lock:
            waiter_open = False
            close(done)
        close(timer)
