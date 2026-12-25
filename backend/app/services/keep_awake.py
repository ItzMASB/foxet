"""Windows 10/11 sleep prevention helper using SetThreadExecutionState."""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional

logger = logging.getLogger("foxet.keep_awake")

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def _win32_set_thread_execution_state(flags: int) -> int:
    """Call kernel32.SetThreadExecutionState safely on Windows."""
    try:
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        result = kernel32.SetThreadExecutionState(ctypes.c_uint(flags))
        return int(result)
    except Exception as exc:
        logger.debug("SetThreadExecutionState(0x%08x) failed: %s", flags, exc)
        return 0


class WindowsKeepAwakeGuard:
    """Thread-safe ref-counted keep-awake guard (no-op on non-Windows)."""

    def __init__(
        self,
        *,
        platform_name: Optional[str] = None,
        set_state_fn: Optional[Callable[[int], Any]] = None,
    ) -> None:
        self._platform_name = platform_name
        self._set_state_fn = set_state_fn
        self._lock = threading.Lock()
        self._active_count = 0

    def _effective_platform(self) -> str:
        return self._platform_name if self._platform_name is not None else sys.platform

    def _invoke(self, flags: int) -> None:
        fn = self._set_state_fn or _win32_set_thread_execution_state
        try:
            fn(flags)
        except Exception as exc:
            logger.debug("Keep-awake callback failed for flags=0x%08x: %s", flags, exc)

    def acquire(self) -> None:
        if self._effective_platform() != "win32":
            return
        with self._lock:
            self._active_count += 1
            should_set = self._active_count == 1
        if should_set:
            self._invoke(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)

    def release(self) -> None:
        if self._effective_platform() != "win32":
            return
        with self._lock:
            self._active_count = max(0, self._active_count - 1)
            should_reset = self._active_count == 0
        if should_reset:
            self._invoke(ES_CONTINUOUS)

    @contextmanager
    def hold(self) -> Iterator[None]:
        self.acquire()
        try:
            yield
        finally:
            self.release()


_DEFAULT_GUARD = WindowsKeepAwakeGuard()


@contextmanager
def keep_system_awake(
    *,
    platform_name: Optional[str] = None,
    set_state_fn: Optional[Callable[[int], Any]] = None,
) -> Iterator[None]:
    """Prevent Windows idle sleep while an export or generation job is running."""
    if platform_name is None and set_state_fn is None:
        with _DEFAULT_GUARD.hold():
            yield
        return

    isolated_guard = WindowsKeepAwakeGuard(
        platform_name=platform_name,
        set_state_fn=set_state_fn,
    )
    with isolated_guard.hold():
        yield
