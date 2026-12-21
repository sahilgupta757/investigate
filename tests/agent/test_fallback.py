from datetime import UTC, datetime

import pytest

from investigate.agent.fallback import (
    BUSY_REST_S,
    FALLBACK_TIMEOUT_S,
    GEMINI_FREE_CHAIN,
    LIMIT_REST_S,
    THINKING_ROOM_TOKENS,
    FallbackLLM,
    ModelSlot,
    gemini_free_chain,
)
from investigate.agent.llm import LLMError, LLMReply

# 21 Dec 2026 12:00 UTC is 04:00 in California, so the Pacific day is 21 Dec.
NOON_UTC = datetime(2026, 12, 21, 12, 0, tzinfo=UTC).timestamp()


class FakeClient:
    """Answers with its own model name, or raises the errors it was given, in order.
    An error given as (seconds, error) takes that long on the clock before it is raised."""

    def __init__(self, model, errors=(), clock=None):
        self.model, self.errors, self.timeouts, self.clock = model, list(errors), [], clock

    def chat(self, messages, *, tools=None, json_mode=False, timeout_s=30):
        self.timeouts.append(timeout_s)
        if self.errors:
            error = self.errors.pop(0)
            if isinstance(error, tuple):
                self.clock.t += error[0]
                error = error[1]
            raise error
        return LLMReply(content="ok", model=self.model)


class Clock:
    def __init__(self, t=NOON_UTC):
        self.t = t

    def __call__(self):
        return self.t


def chain(*slots, errors=None, clock=None):
    clock = clock or Clock()
    clients = {s.model: FakeClient(s.model, (errors or {}).get(s.model, ()), clock) for s in slots}
    return FallbackLLM(list(slots), clients, now=clock), clients


A = ModelSlot("a", per_minute=2, per_day=3)
B = ModelSlot("b", per_minute=5, per_day=20)
BUSY = LLMError("Model call failed: APIStatusError 503", try_another_model=True, status=503)
LIMITED = LLMError("Model call failed: RateLimitError 429", try_another_model=True, status=429)


def test_first_model_answers_when_it_has_room():
    llm, _ = chain(A, B)
    assert llm.chat([]).model == "a"


def test_model_at_its_per_minute_limit_is_skipped_until_the_minute_passes():
    clock = Clock()
    llm, _ = chain(A, B, clock=clock)
    assert [llm.chat([]).model for _ in range(3)] == ["a", "a", "b"]
    clock.t += 61
    assert llm.chat([]).model == "a"


def test_model_at_its_daily_limit_is_skipped_until_the_next_pacific_day():
    clock = Clock()
    llm, _ = chain(A, B, clock=clock)
    for _ in range(3):
        llm.chat([])
        clock.t += 61
    assert llm.chat([]).model == "b"  # a used 3 of 3 today
    clock.t = datetime(2026, 12, 22, 8, 1, tzinfo=UTC).timestamp()  # 00:01 in California
    assert llm.chat([]).model == "a"


def test_busy_model_falls_through_and_goes_to_the_back_for_a_short_rest():
    clock = Clock()
    llm, clients = chain(A, B, errors={"a": [BUSY]}, clock=clock)
    assert llm.chat([]).model == "b"
    clock.t += BUSY_REST_S - 1
    assert llm.chat([]).model == "b"  # a is resting, so b goes first
    clock.t += 2
    assert llm.chat([]).model == "a"
    assert len(clients["a"].timeouts) == 2


def test_model_at_a_rate_limit_rests_longer_than_a_busy_one():
    clock = Clock()
    llm, _ = chain(A, B, errors={"a": [LIMITED]}, clock=clock)
    llm.chat([])
    clock.t += BUSY_REST_S + 1
    assert llm.chat([]).model == "b"
    clock.t += LIMIT_REST_S
    assert llm.chat([]).model == "a"


def test_resting_models_are_still_tried_when_no_other_model_is_left():
    llm, _ = chain(A, B, errors={"a": [BUSY], "b": [BUSY]})
    with pytest.raises(LLMError):
        llm.chat([])
    assert llm.chat([]).model == "a"  # both resting: best first again, not a refusal


def test_one_call_stops_trying_when_its_time_is_used():
    slow = (25, LLMError("Model call failed: APITimeoutError", try_another_model=True))
    llm, clients = chain(A, B, errors={"a": [slow]})
    llm.chat([], timeout_s=30)
    assert clients["b"].timeouts == [5]  # 30 s budget, 25 s already spent on a
    llm2, clients2 = chain(A, B, errors={"a": [(30, BUSY)]})
    with pytest.raises(LLMError, match="out of time"):
        llm2.chat([], timeout_s=30)
    assert clients2["b"].timeouts == []


def test_later_models_get_a_shorter_wait():
    llm, clients = chain(A, B, errors={"a": [BUSY]})
    llm.chat([], timeout_s=30)
    assert clients["a"].timeouts == [FALLBACK_TIMEOUT_S]
    assert clients["b"].timeouts == [FALLBACK_TIMEOUT_S]


def test_error_another_model_cannot_fix_is_raised_at_once():
    bad = LLMError("Model call failed: BadRequestError 400", try_another_model=False)
    llm, clients = chain(A, B, errors={"a": [bad]})
    with pytest.raises(LLMError, match="400"):
        llm.chat([])
    assert clients["b"].timeouts == []


def test_all_models_busy_names_each_reason():
    llm, _ = chain(A, B, errors={"a": [BUSY], "b": [BUSY]})
    with pytest.raises(LLMError) as exc:
        llm.chat([])
    assert "a: APIStatusError 503" in str(exc.value) and "b: APIStatusError 503" in str(exc.value)
    assert exc.value.try_another_model is True


def test_limits_hold_even_when_no_other_model_is_left():
    llm, _ = chain(A)
    llm.chat([])
    llm.chat([])
    with pytest.raises(LLMError, match="a: 2 requests in the last minute"):
        llm.chat([])


def test_gemini_chain_puts_the_tested_flash_lite_models_first(mocker):
    make = mocker.patch("investigate.agent.fallback.ChatLLM")
    llm = gemini_free_chain("key", max_tokens=1500)
    models = [s.model for s in GEMINI_FREE_CHAIN]
    assert models[:2] == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
    assert len(models) >= 6
    assert isinstance(llm, FallbackLLM)
    first = make.call_args_list[0]
    # 1500 for the answer plus room for hidden thinking, which Gemini counts in the same cap
    assert first.args == ("key", "gemini-3.5-flash-lite", 1500 + THINKING_ROOM_TOKENS, "gemini")
    assert first.kwargs == {"retries": 0}


def test_a_hanging_first_model_leaves_time_for_the_next():
    hang = (
        FALLBACK_TIMEOUT_S,
        LLMError("Model call failed: APITimeoutError", try_another_model=True),
    )
    llm, clients = chain(A, B, errors={"a": [hang]})
    assert llm.chat([], timeout_s=30).model == "b"
    assert clients["a"].timeouts == [FALLBACK_TIMEOUT_S]
    assert clients["b"].timeouts == [30 - FALLBACK_TIMEOUT_S]
