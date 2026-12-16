"""Stage-aware EMA ETA tracking that suppresses noisy early estimates and excludes wait pauses."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Callable, Iterator, Optional


class StageEtaTracker:
    """Tracks Exponential Moving Average (EMA) item throughput within a single pipeline/export stage."""

    def __init__(
        self,
        total_items: int,
        *,
        alpha: float = 0.3,
        min_samples: Optional[int] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.total_items = max(0, int(total_items))
        self.alpha = min(1.0, max(0.05, float(alpha)))
        if min_samples is None:
            self.min_samples = 3 if self.total_items >= 6 else 2
        else:
            self.min_samples = max(1, int(min_samples))
        if self.total_items > 0:
            self.min_samples = min(self.min_samples, self.total_items)

        self._clock = clock
        self._started_at = float(self._clock())
        self._paused_total_sec = 0.0
        self._pause_started_at: Optional[float] = None
        self._pause_depth = 0
        self._last_active_mark = 0.0

        self.completed_items = 0
        self.sample_count = 0
        self.ema_sec_per_item: Optional[float] = None

    def active_elapsed(self) -> float:
        """Return active stage seconds elapsed excluding rate-limit/backoff wait pauses."""
        now = float(self._clock())
        paused = self._paused_total_sec
        if self._pause_started_at is not None:
            paused += max(0.0, now - self._pause_started_at)
        return max(0.0, (now - self._started_at) - paused)

    def pause(self) -> None:
        """Pause throughput measurement (reentrant for nested waits)."""
        self._pause_depth += 1
        if self._pause_started_at is None:
            self._pause_started_at = float(self._clock())

    def resume(self) -> None:
        """Resume throughput measurement when pause depth returns to zero."""
        if self._pause_depth <= 0:
            self._pause_depth = 0
            return
        self._pause_depth -= 1
        if self._pause_depth == 0 and self._pause_started_at is not None:
            now = float(self._clock())
            self._paused_total_sec += max(0.0, now - self._pause_started_at)
            self._pause_started_at = None

    @contextmanager
    def paused(self) -> Iterator[None]:
        """Context manager pausing ETA throughput measurement during waits."""
        self.pause()
        try:
            yield
        finally:
            self.resume()

    def record_pause(self, seconds: float) -> None:
        """Subtract a known wait duration from the current active slice."""
        if seconds <= 0.0:
            return
        now = float(self._clock())
        active_now = max(0.0, (now - self._started_at) - self._paused_total_sec)
        max_deductible = max(0.0, active_now - self._last_active_mark)
        self._paused_total_sec += min(float(seconds), max_deductible)

    def record_completion(
        self,
        items: int = 1,
        *,
        active_duration_sec: Optional[float] = None,
    ) -> Optional[float]:
        """Record completion of `items` units and return updated ETA seconds (or None if still warming up)."""
        count = max(1, int(items))
        elapsed = self.active_elapsed()
        if active_duration_sec is not None:
            delta = max(0.001, float(active_duration_sec))
        else:
            delta = max(0.001, elapsed - self._last_active_mark)
        self._last_active_mark = elapsed

        self.completed_items = min(self.total_items, self.completed_items + count) if self.total_items > 0 else self.completed_items + count
        self.sample_count += 1

        per_item = max(0.001, delta / count)
        if self.ema_sec_per_item is None:
            self.ema_sec_per_item = per_item
        else:
            self.ema_sec_per_item = (
                self.alpha * per_item + (1.0 - self.alpha) * self.ema_sec_per_item
            )

        return self.eta_seconds()

    def eta_seconds(self) -> Optional[float]:
        """Return estimated remaining seconds in the current stage, or None until warm-up completes."""
        if self.total_items <= 0:
            return None
        remaining = max(0, self.total_items - self.completed_items)
        if remaining == 0 and self.completed_items > 0:
            return 0.0
        if self.sample_count < self.min_samples or self.ema_sec_per_item is None:
            return None
        return round(remaining * self.ema_sec_per_item, 2)
