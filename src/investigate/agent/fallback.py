"""Spread requests over several free models, best first, inside each model's free limits.

Free tiers limit every model separately, per minute and per day. FallbackLLM keeps its own
count for each model and skips one that is at a limit, before the provider has to refuse it.
A model that answers busy, over limit or too slowly goes to the back of the queue for a short
rest, and the same request goes straight to the next model. Resting is a preference, not a
ban: when every model is resting they are tried again, best first. Gemini models accept a
conversation another Gemini model started, so a run can change model between steps.
"""

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from zoneinfo import ZoneInfo

from investigate.agent.llm import LLM, ChatLLM, LLMError, LLMReply

BUSY_REST_S = 20  # 503 "high demand" passes quickly
LIMIT_REST_S = 60  # a 429 means the provider's per-minute count is full
# Gemini's thinking models count hidden thinking in the output cap; without this room a long
# answer from Gemini 3 Flash was cut off mid-JSON (eval run, 21 Dec 2026).
THINKING_ROOM_TOKENS = 2500
FALLBACK_TIMEOUT_S = 20  # later models get less time: an overloaded model tends to hang
_PACIFIC = ZoneInfo("America/Los_Angeles")  # Google resets daily quotas at midnight Pacific


@dataclass(frozen=True)
class ModelSlot:
    """One model and its free-tier limits."""

    model: str
    per_minute: int
    per_day: int


# Best first. Limits are the free tier of the investigate-demo project, read in AI Studio on
# 21 Dec 2026. The two Flash-Lite models passed the eval cases and allow 500 requests a day;
# the larger models allow 20 a day and were often overloaded, so they only take overflow.
# Not listed: 2.5 Flash-Lite (closed to new users) and Gemma 4 (16K tokens a minute is less
# than one research run sends).
GEMINI_FREE_CHAIN = [
    ModelSlot("gemini-3.5-flash-lite", per_minute=15, per_day=500),
    ModelSlot("gemini-3.1-flash-lite", per_minute=15, per_day=500),
    ModelSlot("gemini-3-flash-preview", per_minute=5, per_day=20),
    ModelSlot("gemini-3.8-flash", per_minute=5, per_day=20),
    ModelSlot("gemini-3.6-flash", per_minute=5, per_day=20),
    ModelSlot("gemini-helium", per_minute=5, per_day=20),
    ModelSlot("gemini-4-hydrogen", per_minute=5, per_day=20),
]


class FallbackLLM:
    """An LLM that answers with the first model in the list that has room and is not busy."""

    def __init__(
        self,
        slots: list[ModelSlot],
        clients: dict[str, LLM],
        now: Callable[[], float] = time.time,
    ) -> None:
        self._slots = slots
        self._clients = clients
        self._now = now
        self._lock = threading.Lock()  # web requests run on several threads
        self._last_minute: dict[str, deque[float]] = {s.model: deque() for s in slots}
        self._day: dict[str, tuple[date, int]] = {}
        self._resting_until: dict[str, float] = {}

    def chat(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        json_mode: bool = False,
        timeout_s: float = 30,
    ) -> LLMReply:
        """Send the request to the best model with room; raise LLMError if none can answer."""
        deadline = self._now() + timeout_s
        reasons: list[str] = []
        first_attempt = True
        for slot in self._in_order():
            time_left = deadline - self._now()
            if time_left < 1:
                reasons.append("out of time")
                break
            reason = self._take_turn(slot)
            if reason:
                reasons.append(f"{slot.model}: {reason}")
                continue
            wait = time_left if first_attempt else min(time_left, FALLBACK_TIMEOUT_S)
            first_attempt = False
            try:
                return self._clients[slot.model].chat(
                    messages, tools=tools, json_mode=json_mode, timeout_s=wait
                )
            except LLMError as exc:
                if not exc.try_another_model:
                    raise
                rest = LIMIT_REST_S if exc.status == 429 else BUSY_REST_S
                with self._lock:
                    self._resting_until[slot.model] = self._now() + rest
                reasons.append(f"{slot.model}: {str(exc).removeprefix('Model call failed: ')}")
        raise LLMError(
            "Every free model is busy or at its limit: " + "; ".join(reasons),
            try_another_model=True,
        )

    def _in_order(self) -> list[ModelSlot]:
        """Best first, with resting models moved to the back (still best first among them)."""
        now = self._now()
        with self._lock:
            resting = {m for m, until in self._resting_until.items() if now < until}
        return [s for s in self._slots if s.model not in resting] + [
            s for s in self._slots if s.model in resting
        ]

    def _take_turn(self, slot: ModelSlot) -> str | None:
        """Count one request for this model and return None, or say why it must be skipped."""
        with self._lock:
            now = self._now()
            minute = self._last_minute[slot.model]
            while minute and minute[0] <= now - 60:
                minute.popleft()
            if len(minute) >= slot.per_minute:
                return f"{slot.per_minute} requests in the last minute"
            today = datetime.fromtimestamp(now, _PACIFIC).date()
            day, used = self._day.get(slot.model, (today, 0))
            if day != today:
                used = 0
            if used >= slot.per_day:
                return f"{slot.per_day} requests today"
            minute.append(now)
            self._day[slot.model] = (today, used + 1)
            return None


def gemini_free_chain(api_key: str, max_tokens: int) -> FallbackLLM:
    """The Gemini free models as one fallback chain. Each model gets no retry of its own:
    when it fails, the next model is faster than waiting for the same one."""
    cap = max_tokens + THINKING_ROOM_TOKENS
    clients: dict[str, LLM] = {
        s.model: ChatLLM(api_key, s.model, cap, "gemini", retries=0) for s in GEMINI_FREE_CHAIN
    }
    return FallbackLLM(GEMINI_FREE_CHAIN, clients)
