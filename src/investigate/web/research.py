"""Pieces of the research endpoint: request shape, visitor identity, the event stream, logs."""

import json
import sys
import time
import uuid
from collections.abc import Iterator
from typing import Literal

from fastapi import Request
from pydantic import BaseModel, Field, model_validator

from investigate.agent.graph import run_research
from investigate.agent.limits import Slot
from investigate.agent.llm import LLM
from investigate.agent.market_data import MarketData
from investigate.agent.prompts import QUESTIONS
from investigate.agent.state import RunBudget

# Headers a CDN in front of the host overwrites with the real client address.
_CLIENT_IP_HEADERS = ("true-client-ip", "cf-connecting-ip")


class ResearchRequest(BaseModel):
    """POST /api/research body: one stock and exactly one question (preset or own words)."""

    ticker: str = Field(max_length=40)
    question_id: Literal["risk", "valuation", "changes"] | None = None
    question_text: str | None = Field(default=None, max_length=200)

    @model_validator(mode="after")
    def _one_question(self) -> "ResearchRequest":
        if self.question_text is not None:
            self.question_text = self.question_text.strip() or None
            if self.question_text is None:
                raise ValueError("question_text is empty")
        if (self.question_id is None) == (self.question_text is None):
            raise ValueError("give exactly one of question_id or question_text")
        return self

    @property
    def question(self) -> str:
        """The question text the agent will answer."""
        return QUESTIONS[self.question_id] if self.question_id else self.question_text or ""


def visitor_id(request: Request) -> str:
    """The visitor's address: a CDN client-IP header, else the first forwarded address."""
    for header in _CLIENT_IP_HEADERS:
        value = request.headers.get(header)
        if value:
            return value.strip()
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def log(entry: dict) -> None:
    """One JSON line to standard output. Never includes prompt or reply text."""
    print(json.dumps(entry, ensure_ascii=False), file=sys.stdout, flush=True)


def _sse(item: dict) -> str:
    kind = item["type"]
    if kind == "trace":
        payload = item["event"]
    elif kind == "report":
        payload = item["report"]
    else:
        payload = {"message": item["message"], "gate_errors": item["gate_errors"]}
    return f"event: {kind}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def research_stream(
    ticker: str,
    question: str,
    llm: LLM,
    data: MarketData,
    budget: RunBudget,
    slot: Slot,
    run_id: str | None = None,
) -> Iterator[str]:
    """Server-sent events for one run. Closing it stops the run and frees the slot."""
    run_id = run_id or uuid.uuid4().hex[:12]
    started = time.monotonic()
    outcome = "stopped"
    tokens = 0
    cost = 0.0
    items = run_research(ticker, question, llm=llm, data=data, budget=budget, run_id=run_id)
    try:
        for item in items:
            if item["type"] == "trace":
                event = item["event"]
                tokens += event["tokens_in"] + event["tokens_out"]
                cost += event["cost_usd"] or 0.0
                log({"run_id": run_id, **{k: v for k, v in event.items() if k != "summary"}})
            else:
                outcome = item["type"]
            yield _sse(item)
    finally:
        items.close()
        slot.release()
        log(
            {
                "run_id": run_id,
                "ticker": ticker,
                "outcome": outcome,
                "tokens": tokens,
                "cost_usd": round(cost, 6),
                "duration_ms": int((time.monotonic() - started) * 1000),
            }
        )
