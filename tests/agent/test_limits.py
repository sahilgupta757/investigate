from datetime import UTC, datetime

import pytest

from investigate.agent.limits import LimitExceeded, RunLimiter


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


def test_sixth_run_from_one_visitor_refused():
    lim = RunLimiter()
    for _ in range(5):
        lim.try_start("a").release()
    with pytest.raises(LimitExceeded) as e:
        lim.try_start("a")
    assert e.value.reason == "visitor"
    lim.try_start("b").release()


def test_day_cap():
    lim = RunLimiter(per_visitor=100, per_day=3)
    for v in "abc":
        lim.try_start(v).release()
    with pytest.raises(LimitExceeded) as e:
        lim.try_start("d")
    assert e.value.reason == "day"


def test_busy():
    lim = RunLimiter()
    first = lim.try_start("a")
    lim.try_start("b")
    with pytest.raises(LimitExceeded) as e:
        lim.try_start("c")
    assert e.value.reason == "busy" and e.value.retry_after_s == 30
    first.release()
    lim.try_start("c")


def test_busy_refusal_does_not_count_a_run():
    lim = RunLimiter(per_visitor=1, concurrent=1)
    slot = lim.try_start("a")
    with pytest.raises(LimitExceeded):
        lim.try_start("b")
    slot.release()
    lim.try_start("b")


def test_refund_gives_the_run_back():
    lim = RunLimiter(per_visitor=1, per_day=1)
    lim.try_start("a").refund()
    lim.try_start("a")


def test_refund_after_release_still_refunds_once():
    lim = RunLimiter(per_visitor=1)
    slot = lim.try_start("a")
    slot.release()
    slot.refund()
    slot.refund()
    lim.try_start("a").release()
    with pytest.raises(LimitExceeded):
        lim.try_start("a")


def test_counts_reset_at_utc_midnight():
    clock = Clock(datetime(2026, 12, 22, 23, 59, tzinfo=UTC))
    lim = RunLimiter(per_visitor=1, now=clock)
    lim.try_start("a").release()
    with pytest.raises(LimitExceeded):
        lim.try_start("a")
    clock.t = datetime(2026, 12, 23, 0, 1, tzinfo=UTC)
    lim.try_start("a")


def test_retry_after_is_time_to_midnight():
    lim = RunLimiter(per_visitor=1, now=Clock(datetime(2026, 12, 22, 23, 0, tzinfo=UTC)))
    lim.try_start("a").release()
    with pytest.raises(LimitExceeded) as e:
        lim.try_start("a")
    assert e.value.retry_after_s == 3600


def test_release_twice_is_harmless():
    lim = RunLimiter(concurrent=1)
    slot = lim.try_start("a")
    slot.release()
    slot.release()
    lim.try_start("b")
    with pytest.raises(LimitExceeded):
        lim.try_start("c")
