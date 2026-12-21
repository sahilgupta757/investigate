"""The research agent as an explicit LangGraph graph.

    START -> analyst <-> tools        (analyst asks for tools until it writes a draft)
             analyst -> critic -> gate -> finalize -> END
                                  gate -> repair -> critic   (once)
                                  gate -> fail -> END        (after one repair)
             analyst -> finalize      (out-of-scope question: no tools, no critic)
             any step -> fail         (model error or run deadline)

Every node is a plain function; LangGraph only wires them and merges their state updates.
"""

import json
import re
import time
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ValidationError

from investigate.agent.gate import check_report, count_checked_numbers
from investigate.agent.llm import LLM, LLMError, LLMReply, ToolCall
from investigate.agent.market_data import MarketData, ToolResult
from investigate.agent.prompts import (
    ANALYST_SYSTEM,
    CRITIC_SYSTEM,
    DISCLAIMER,
    FINAL_TURN_NOTE,
    OUT_OF_SCOPE_SUMMARY,
    PROMPT_VERSIONS,
    REPAIR_TEMPLATE,
    USER_TEMPLATE,
)
from investigate.agent.state import (
    Critique,
    DataSource,
    Draft,
    GateError,
    Report,
    RunBudget,
    RunState,
    Source,
    TraceEvent,
)
from investigate.agent.tools import TOOL_SCHEMAS, run_tool, tool_message

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)
RECURSION_LIMIT = 50


class _State(RunState, total=False):
    pending_calls: list[ToolCall]


def parse_json_reply[T: BaseModel](content: str | None, model: type[T]) -> T:
    """Parse model output as `model`, accepting a surrounding ``` fence. Raises ValueError."""
    if not content or not content.strip():
        raise ValueError("the reply was empty")
    match = _FENCE_RE.match(content)
    text = match.group(1) if match else content
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"the reply was not a JSON object ({exc.msg})") from exc
    if not isinstance(obj, dict):
        raise ValueError("the reply was JSON but not an object")
    try:
        return model.model_validate(obj)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first["loc"]) or "object"
        raise ValueError(f"field '{where}': {first['msg']}") from exc


def initial_state(
    ticker: str, question: str, budget: RunBudget, run_id: str | None = None
) -> RunState:
    """Starting state for one run."""
    return {
        "run_id": run_id or uuid.uuid4().hex[:12],
        "ticker": ticker,
        "question": question,
        "deadline": time.monotonic() + budget.run_timeout_s,
        "messages": [
            {"role": "system", "content": ANALYST_SYSTEM.format(ticker=ticker)},
            {"role": "user", "content": USER_TEMPLATE.format(ticker=ticker, question=question)},
        ],
        "results": [],
        "trace": [],
        "turns": 0,
        "repairs": 0,
        "draft": None,
        "critique": None,
        "gate_errors": [],
        "report": None,
        "error": None,
    }


def _llm_event(step: str, reply: LLMReply, started: float, summary: str, prompt: str) -> TraceEvent:
    return TraceEvent(
        step=step,
        kind="llm",
        summary=summary,
        duration_ms=int((time.monotonic() - started) * 1000),
        tokens_in=reply.tokens_in,
        tokens_out=reply.tokens_out,
        cost_usd=reply.cost_usd,
        prompt_version=PROMPT_VERSIONS[prompt],
        model=reply.model or None,
    )


def _tool_call_message(c: ToolCall) -> dict:
    arguments = c.invalid_arguments if c.invalid_arguments is not None else json.dumps(c.arguments)
    msg: dict = {
        "id": c.id,
        "type": "function",
        "function": {"name": c.name, "arguments": arguments},
    }
    if c.extra_content:
        msg["extra_content"] = c.extra_content  # e.g. Gemini 3's thought signature
    return msg


def _assistant_message(reply: LLMReply) -> dict:
    msg: dict = {"role": "assistant", "content": reply.content or ""}
    if reply.tool_calls:
        msg["tool_calls"] = [_tool_call_message(c) for c in reply.tool_calls]
    return msg


def _data_sources(results: list[ToolResult]) -> list[DataSource]:
    """One label per tool called: live, weekly copy or saved copy, and the date of each."""
    by_tool: dict[str, DataSource] = {}
    for r in results:
        weekly = r.data.get("per_share_as_of") if r.tool == "get_fundamentals" else None
        by_tool.setdefault(
            r.tool,
            DataSource(tool=r.tool, source=r.source, as_of=r.as_of, weekly_figures_as_of=weekly),
        )
    return list(by_tool.values())


def build_graph(llm: LLM, data: MarketData, budget: RunBudget):
    """Wire the nodes into a compiled LangGraph graph for one model and data source."""

    def time_left(state: RunState) -> float:
        return state["deadline"] - time.monotonic()

    def over_deadline(state: RunState) -> dict | None:
        if time_left(state) <= 0:
            return {"error": f"run exceeded {budget.run_timeout_s:g} s"}
        return None

    def llm_timeout(state: RunState) -> float:
        return max(1.0, min(budget.llm_timeout_s, time_left(state)))

    # ---- nodes ------------------------------------------------------------------

    def analyst(state: _State) -> dict:
        if late := over_deadline(state):
            return late
        last_turn = state["turns"] >= budget.max_turns - 1
        messages = state["messages"]
        if last_turn:
            messages = [*messages, {"role": "user", "content": FINAL_TURN_NOTE}]
        started = time.monotonic()
        try:
            reply = llm.chat(
                messages,
                tools=None if last_turn else TOOL_SCHEMAS,
                json_mode=last_turn,
                timeout_s=llm_timeout(state),
            )
        except LLMError as exc:
            return {"error": str(exc)}

        update: dict = {"turns": state["turns"] + 1, "messages": [_assistant_message(reply)]}
        if reply.tool_calls and not last_turn:
            names = ", ".join(c.name for c in reply.tool_calls)
            summary = f"asks for {len(reply.tool_calls)} tools: {names}"
            update |= {"pending_calls": reply.tool_calls}
        else:
            try:
                draft = parse_json_reply(reply.content, Draft)
                summary = "out of scope" if draft.out_of_scope else "draft written"
                update |= {"draft": draft, "gate_errors": []}
            except ValueError as exc:
                summary = "reply was not a valid report"
                update |= {"draft": None, "gate_errors": [GateError(kind="shape", detail=str(exc))]}
        update["trace"] = [_llm_event("analyst", reply, started, summary, "analyst")]
        return update

    def tools(state: _State) -> dict:
        if late := over_deadline(state):
            return late
        messages, results, trace = [], [], []
        for call in state.get("pending_calls", []):
            outcome = run_tool(
                call, run_ticker=state["ticker"], data=data, timeout_s=budget.tool_timeout_s
            )
            messages.append(tool_message(outcome))
            if outcome.ok and outcome.result is not None:
                results.append(outcome.result)
            summary = call.name if outcome.ok else f"{call.name} error: {outcome.error}"
            trace.append(
                TraceEvent(
                    step="tools", kind="tool", summary=summary, duration_ms=outcome.duration_ms
                )
            )
        return {"messages": messages, "results": results, "trace": trace, "pending_calls": []}

    def critic(state: RunState) -> dict:
        if late := over_deadline(state):
            return late
        evidence = {
            r.tool: {"data": r.data, "as_of": r.as_of.isoformat()} for r in state["results"]
        }
        user = json.dumps(
            {"draft": state["draft"].model_dump(), "tool_results": evidence}, ensure_ascii=False
        )
        started = time.monotonic()
        try:
            reply = llm.chat(
                [{"role": "system", "content": CRITIC_SYSTEM}, {"role": "user", "content": user}],
                tools=None,
                json_mode=True,
                timeout_s=llm_timeout(state),
            )
        except LLMError as exc:
            return {"error": str(exc)}
        try:
            critique = parse_json_reply(reply.content, Critique)
        except ValueError:
            critique = Critique(counterpoints=[])
        n = len([c for c in critique.counterpoints if c.strip()])
        event = _llm_event("critic", reply, started, f"{n} counterpoints", "critic")
        return {"critique": critique, "trace": [event]}

    def gate(state: RunState) -> dict:
        started = time.monotonic()
        errors = check_report(state["draft"], state["critique"], state["results"])
        if errors:
            kinds = ", ".join(sorted({e.kind for e in errors}))
            summary = f"{len(errors)} problems: {kinds}"
        else:
            n = count_checked_numbers(state["draft"], state["critique"])
            summary = f"{n}/{n} numbers ok"
        event = TraceEvent(
            step="gate",
            kind="gate",
            summary=summary,
            duration_ms=int((time.monotonic() - started) * 1000),
        )
        return {"gate_errors": errors, "trace": [event]}

    def repair(state: RunState) -> dict:
        if late := over_deadline(state):
            return late
        listed = "\n".join(f"- {e.kind}: {e.detail}" for e in state["gate_errors"])
        prompt = {"role": "user", "content": REPAIR_TEMPLATE.format(errors=listed)}
        started = time.monotonic()
        try:
            reply = llm.chat(
                [*state["messages"], prompt],
                tools=None,
                json_mode=True,
                timeout_s=llm_timeout(state),
            )
        except LLMError as exc:
            return {"error": str(exc), "repairs": 1}
        update: dict = {"repairs": 1, "messages": [prompt, _assistant_message(reply)]}
        try:
            update |= {"draft": parse_json_reply(reply.content, Draft), "gate_errors": []}
            summary = "draft rewritten"
        except ValueError as exc:
            update |= {
                "error": "the repaired report was not valid",
                "gate_errors": [GateError(kind="shape", detail=str(exc))],
            }
            summary = "repair reply was not a valid report"
        update["trace"] = [_llm_event("repair", reply, started, summary, "analyst")]
        return update

    def finalize(state: RunState) -> dict:
        draft = state["draft"]
        results = state["results"]
        if draft.out_of_scope:
            report = Report(
                ticker=state["ticker"],
                question=state["question"],
                summary=OUT_OF_SCOPE_SUMMARY.format(ticker=state["ticker"]),
                findings=[],
                risks=[],
                counterpoints=[],
                sources=[],
                data_as_of=datetime.now(UTC).date(),
                data_sources=[],
                numbers_checked=0,
                disclaimer=DISCLAIMER,
                out_of_scope=True,
            )
            return {"report": report}
        news = [i for r in results if r.tool == "get_recent_news" for i in r.data.get("items", [])]
        sources = [
            Source(index=i["index"], title=i["title"], publisher=i["publisher"], url=i["url"])
            for i in news
            if i["index"] in draft.source_refs
        ]
        report = Report(
            ticker=state["ticker"],
            question=state["question"],
            summary=draft.summary,
            findings=draft.findings,
            risks=draft.risks,
            counterpoints=[c for c in state["critique"].counterpoints if c.strip()],
            sources=sources,
            data_as_of=min((r.as_of for r in results), default=datetime.now(UTC).date()),
            data_sources=_data_sources(results),
            numbers_checked=count_checked_numbers(draft, state["critique"]),
            disclaimer=DISCLAIMER,
        )
        return {"report": report}

    def fail(state: RunState) -> dict:
        reason = state.get("error") or "the report failed the checks after one repair"
        return {"trace": [TraceEvent(step="fail", kind="error", summary=reason)]}

    # ---- routing ----------------------------------------------------------------

    def after_analyst(state: _State) -> str:
        if state.get("error"):
            return "fail"
        if state.get("pending_calls"):
            return "tools"
        if state.get("draft") is None:
            return "repair" if state["repairs"] == 0 else "fail"
        return "finalize" if state["draft"].out_of_scope else "critic"

    def after_tools(state: RunState) -> str:
        return "fail" if state.get("error") else "analyst"

    def after_critic(state: RunState) -> str:
        return "fail" if state.get("error") else "gate"

    def after_gate(state: RunState) -> str:
        if not state["gate_errors"]:
            return "finalize"
        return "repair" if state["repairs"] == 0 else "fail"

    def after_repair(state: RunState) -> str:
        return "fail" if state.get("error") else "critic"

    graph = StateGraph(_State)
    for name, fn in [
        ("analyst", analyst),
        ("tools", tools),
        ("critic", critic),
        ("gate", gate),
        ("repair", repair),
        ("finalize", finalize),
        ("fail", fail),
    ]:
        graph.add_node(name, fn)
    graph.add_edge(START, "analyst")
    graph.add_conditional_edges(
        "analyst", after_analyst, ["tools", "critic", "repair", "finalize", "fail"]
    )
    graph.add_conditional_edges("tools", after_tools, ["analyst", "fail"])
    graph.add_conditional_edges("critic", after_critic, ["gate", "fail"])
    graph.add_conditional_edges("gate", after_gate, ["finalize", "repair", "fail"])
    graph.add_conditional_edges("repair", after_repair, ["critic", "fail"])
    graph.add_edge("finalize", END)
    graph.add_edge("fail", END)
    return graph.compile()


def run_research(
    ticker: str,
    question: str,
    *,
    llm: LLM,
    data: MarketData,
    budget: RunBudget,
    run_id: str | None = None,
) -> Iterator[dict]:
    """Run the agent, yielding each trace event, then one final report or error item.

    Closing the iterator stops the run before its next step.
    """
    graph = build_graph(llm, data, budget)
    state = initial_state(ticker, question, budget, run_id)
    report: Report | None = None
    error: str | None = None
    gate_errors: list[GateError] = []
    stream = graph.stream(state, {"recursion_limit": RECURSION_LIMIT}, stream_mode="updates")
    try:
        for update in stream:
            for node_update in update.values():
                if not node_update:
                    continue
                for event in node_update.get("trace", []):
                    yield {"type": "trace", "event": event.model_dump(mode="json")}
                if node_update.get("report") is not None:
                    report = node_update["report"]
                if node_update.get("error"):
                    error = node_update["error"]
                if "gate_errors" in node_update:
                    gate_errors = node_update["gate_errors"]
    finally:
        stream.close()

    if report is not None:
        yield {"type": "report", "report": report.model_dump(mode="json")}
    else:
        yield {
            "type": "error",
            "message": error or "The report failed the checks after one repair.",
            "gate_errors": [e.model_dump() for e in gate_errors],
        }
