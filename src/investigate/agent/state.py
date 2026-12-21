"""Data shapes for one research run: model outputs, gate errors, trace, report, graph state."""

import operator
from dataclasses import dataclass
from datetime import date
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field

from investigate.agent.market_data import ToolName, ToolResult


class Finding(BaseModel):
    """One statement from the data, naming the tool it came from."""

    text: str
    tool: ToolName


class Draft(BaseModel):
    """The analyst's report before checks."""

    summary: str
    findings: list[Finding] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    source_refs: list[int] = Field(default_factory=list)
    out_of_scope: bool = False


class Critique(BaseModel):
    """The critic's case against the draft."""

    counterpoints: list[str] = Field(default_factory=list)


class GateError(BaseModel):
    """One reason the gate refused a report."""

    kind: Literal["number", "link", "advice", "critic", "shape"]
    detail: str


class TraceEvent(BaseModel):
    """One visible step of a run."""

    step: str
    kind: Literal["llm", "tool", "gate", "error"]
    summary: str
    duration_ms: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float | None = None
    prompt_version: str | None = None
    model: str | None = None  # which model answered an llm step


class Source(BaseModel):
    """A news item the report cites."""

    index: int
    title: str
    publisher: str
    url: str


class DataSource(BaseModel):
    """Where one tool's data came from, so the page can label each part honestly."""

    tool: ToolName
    source: Literal["live", "weekly", "saved"]
    as_of: date
    # Set when a live price was combined with per-share figures from the weekly copy.
    weekly_figures_as_of: date | None = None


class Report(BaseModel):
    """What the visitor sees after the gate passes."""

    ticker: str
    question: str
    summary: str
    findings: list[Finding]
    risks: list[str]
    counterpoints: list[str]
    sources: list[Source]
    data_as_of: date
    data_sources: list[DataSource]
    numbers_checked: int
    disclaimer: str
    out_of_scope: bool = False


@dataclass(frozen=True)
class RunBudget:
    """Per-run limits."""

    max_turns: int = 6
    llm_timeout_s: float = 30
    tool_timeout_s: float = 10
    run_timeout_s: float = 90


class RunState(TypedDict, total=False):
    """LangGraph state. Lists marked with operator.add are appended to, never replaced."""

    run_id: str
    ticker: str
    question: str
    deadline: float
    messages: Annotated[list[dict], operator.add]
    results: Annotated[list[ToolResult], operator.add]
    trace: Annotated[list[TraceEvent], operator.add]
    turns: int
    repairs: int
    draft: Draft | None
    critique: Critique | None
    gate_errors: list[GateError]
    report: Report | None
    error: str | None
