"""Test stand-ins: scripted model replies and canned market data."""

import json
import time
from datetime import date

from investigate.agent.llm import LLMReply, ToolCall
from investigate.agent.market_data import ToolResult

AS_OF = date(2026, 12, 21)


def sample_results(ticker: str = "TCS") -> dict[str, ToolResult]:
    """Fixed tool results used across agent tests."""
    data = {
        "get_fundamentals": {
            "name": "Tata Consultancy Services",
            "current_price": 3200.0,
            "pe_ratio": 24.5,
            "market_cap_crore": 1158000.0,
            "pct_below_52w_high": 12.4,
            "weeks_in_range": 52,
        },
        "get_financials": {
            "figures": "consolidated",
            "sales_growth_3y_pct": 9.0,
            "profit_growth_3y_pct": 8.0,
            "roe_pct": 52.4,
            "debt_to_equity": 0.08,
        },
        "get_price_history": {
            "return_1m_pct": -3.2,
            "return_6m_pct": 8.1,
            "return_1y_pct": 5.0,
            "annualised_volatility_pct": 21.7,
            "period_months": [1, 6, 12],
        },
        "get_recent_news": {
            "items": [
                {
                    "index": 1,
                    "title": "TCS wins a $250 million deal",
                    "publisher": "Mint",
                    "published": "2026-12-15",
                    "url": "https://n.example/tcs1",
                }
            ]
        },
    }
    return {
        tool: ToolResult(tool=tool, ticker=ticker, data=d, as_of=AS_OF, source="live")
        for tool, d in data.items()
    }


class FakeData:
    """MarketData stand-in. Values are ToolResults or exceptions to raise."""

    def __init__(self, results: dict):
        self.results = results
        self.calls: list[str] = []

    def _get(self, tool: str) -> ToolResult:
        self.calls.append(tool)
        value = self.results[tool]
        if isinstance(value, Exception):
            raise value
        return value

    def fundamentals(self, ticker: str) -> ToolResult:
        return self._get("get_fundamentals")

    def price_history(self, ticker: str) -> ToolResult:
        return self._get("get_price_history")

    def news(self, ticker: str) -> ToolResult:
        return self._get("get_recent_news")

    def financials(self, ticker: str) -> ToolResult:
        return self._get("get_financials")


class SlowData(FakeData):
    """Sleeps before answering, to exercise tool timeouts."""

    def __init__(self, sleep_s: float):
        super().__init__(sample_results())
        self.sleep_s = sleep_s

    def fundamentals(self, ticker: str) -> ToolResult:
        time.sleep(self.sleep_s)
        return super().fundamentals(ticker)


class ScriptedLLM:
    """Returns the given replies in order and records every call."""

    def __init__(self, replies: list[LLMReply]):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def chat(self, messages, *, tools=None, json_mode=False, timeout_s=30) -> LLMReply:
        self.calls.append(
            {
                "messages": list(messages),
                "tools": tools,
                "json_mode": json_mode,
                "timeout_s": timeout_s,
            }
        )
        if not self.replies:
            raise AssertionError("ScriptedLLM ran out of replies")
        return self.replies.pop(0)


class RaisingLLM:
    """Always raises the given exception."""

    def __init__(self, exc: Exception):
        self.exc = exc
        self.calls: list[dict] = []

    def chat(self, messages, **kwargs) -> LLMReply:
        self.calls.append({"messages": list(messages), **kwargs})
        raise self.exc


_ids = iter(range(1, 1_000_000))


def tool_reply(*names: str, ticker: str = "TCS") -> LLMReply:
    """A reply asking for the named tools."""
    calls = [ToolCall(id=f"c{next(_ids)}", name=n, arguments={"ticker": ticker}) for n in names]
    return LLMReply(content=None, tool_calls=calls, tokens_in=100, tokens_out=20, model="fake")


def json_reply(obj: dict) -> LLMReply:
    """A reply whose content is the given object as JSON."""
    return LLMReply(content=json.dumps(obj), tokens_in=100, tokens_out=50, model="fake")


def text_reply(text: str) -> LLMReply:
    """A reply with plain text content."""
    return LLMReply(content=text, tokens_in=10, tokens_out=10, model="fake")
