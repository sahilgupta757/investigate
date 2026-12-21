"""In-memory run limits: per visitor per UTC day, per UTC day overall, and concurrent runs.

Counters live in this process, so they reset on restart. The real spending backstop is the
credit limit on the OpenRouter key itself.
"""

import threading
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import Literal

BUSY_RETRY_S = 30


def utc_now() -> datetime:
    """The current time in UTC."""
    return datetime.now(UTC)


class LimitExceeded(Exception):
    """A run was refused by a limit."""

    def __init__(self, reason: Literal["visitor", "day", "busy"], retry_after_s: int) -> None:
        super().__init__(f"limit reached: {reason}")
        self.reason = reason
        self.retry_after_s = retry_after_s


class Slot:
    """A started run. Release it when the run ends; refund it if no model call was made."""

    def __init__(self, limiter: "RunLimiter", visitor: str, day: date) -> None:
        self._limiter = limiter
        self._visitor = visitor
        self._day = day
        self._released = False
        self._refunded = False

    def release(self) -> None:
        """Free the concurrency slot. Safe to call more than once."""
        with self._limiter._lock:
            if not self._released:
                self._released = True
                self._limiter._running -= 1

    def refund(self) -> None:
        """Release, and give the visitor and daily counts back. Safe to call more than once."""
        self.release()
        with self._limiter._lock:
            if self._refunded:
                return
            self._refunded = True
            if self._limiter._day == self._day:
                self._limiter._day_count -= 1
                self._limiter._visitor_counts[self._visitor] -= 1


class RunLimiter:
    """Thread-safe counters for runs per visitor, per day, and at once."""

    def __init__(
        self,
        per_visitor: int = 5,
        per_day: int = 50,
        concurrent: int = 2,
        now: Callable[[], datetime] = utc_now,
    ) -> None:
        self.per_visitor = per_visitor
        self.per_day = per_day
        self.concurrent = concurrent
        self._now = now
        self._lock = threading.Lock()
        self._day: date | None = None
        self._day_count = 0
        self._visitor_counts: dict[str, int] = {}
        self._running = 0

    def _seconds_to_midnight(self, now: datetime) -> int:
        midnight = datetime.combine(now.date() + timedelta(days=1), datetime.min.time(), UTC)
        return max(1, int((midnight - now).total_seconds()))

    def try_start(self, visitor: str) -> Slot:
        """Count a run and take a slot, or raise LimitExceeded (checks busy, day, visitor)."""
        now = self._now()
        with self._lock:
            if self._day != now.date():
                self._day, self._day_count, self._visitor_counts = now.date(), 0, {}
            if self._running >= self.concurrent:
                raise LimitExceeded("busy", BUSY_RETRY_S)
            if self._day_count >= self.per_day:
                raise LimitExceeded("day", self._seconds_to_midnight(now))
            if self._visitor_counts.get(visitor, 0) >= self.per_visitor:
                raise LimitExceeded("visitor", self._seconds_to_midnight(now))
            self._running += 1
            self._day_count += 1
            self._visitor_counts[visitor] = self._visitor_counts.get(visitor, 0) + 1
            return Slot(self, visitor, now.date())
