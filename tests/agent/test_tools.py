import json

import pytest

from investigate.agent.llm import ToolCall
from investigate.agent.market_data import DataUnavailable
from investigate.agent.tools import TOOL_NAMES, TOOL_SCHEMAS, run_tool, tool_message
from tests.agent.fakes import FakeData, SlowData, sample_results


def call(name="get_fundamentals", **args):
    return ToolCall(id="c1", name=name, arguments=args)


def test_schemas_cover_every_tool():
    assert [s["function"]["name"] for s in TOOL_SCHEMAS] == list(TOOL_NAMES)
    for s in TOOL_SCHEMAS:
        assert s["function"]["parameters"]["required"] == ["ticker"]


def test_runs_the_named_tool():
    out = run_tool(call(ticker="tcs"), run_ticker="TCS", data=FakeData(sample_results()))
    assert out.ok and out.result.tool == "get_fundamentals" and out.error is None
    assert out.call_id == "c1" and out.duration_ms >= 0


@pytest.mark.parametrize("name", ["get_price_history", "get_recent_news", "get_financials"])
def test_runs_other_tools(name):
    out = run_tool(
        call(name=name, ticker="TCS.NS"), run_ticker="TCS", data=FakeData(sample_results())
    )
    assert out.ok and out.result.tool == name


@pytest.mark.parametrize(
    "c,needle",
    [
        (call(ticker="INFY"), "only TCS"),
        (call(ticker="DROP TABLE"), "only TCS"),
        (call(name="place_order", ticker="TCS"), "unknown tool"),
        (call(), "ticker"),
        (call(ticker=42), "ticker"),
        (
            ToolCall(id="c1", name="get_fundamentals", arguments={}, invalid_arguments='{"tick'),
            "arguments",
        ),
    ],
)
def test_refusals(c, needle):
    data = FakeData(sample_results())
    out = run_tool(c, run_ticker="TCS", data=data)
    assert not out.ok and needle in out.error
    assert data.calls == []


def test_data_error_becomes_tool_error():
    data = FakeData({"get_fundamentals": DataUnavailable("blocked")})
    out = run_tool(call(ticker="TCS"), run_ticker="TCS", data=data)
    assert not out.ok and "blocked" in out.error


def test_unexpected_error_becomes_tool_error():
    data = FakeData({"get_fundamentals": ZeroDivisionError("boom")})
    out = run_tool(call(ticker="TCS"), run_ticker="TCS", data=data)
    assert not out.ok and "ZeroDivisionError" in out.error


def test_timeout():
    out = run_tool(call(ticker="TCS"), run_ticker="TCS", data=SlowData(sleep_s=0.5), timeout_s=0.05)
    assert not out.ok and "timed out" in out.error


def test_tool_message_shapes():
    ok = tool_message(
        run_tool(call(ticker="TCS"), run_ticker="TCS", data=FakeData(sample_results()))
    )
    assert ok["role"] == "tool" and ok["tool_call_id"] == "c1"
    body = json.loads(ok["content"])
    assert body["data"]["current_price"] == 3200.0
    assert body["source"] == "live" and body["as_of"] == "2026-12-21"

    bad = tool_message(
        run_tool(call(ticker="INFY"), run_ticker="TCS", data=FakeData(sample_results()))
    )
    assert "only TCS" in json.loads(bad["content"])["error"]
