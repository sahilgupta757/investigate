from datetime import date

import pytest
from fastapi.testclient import TestClient

from investigate.agent.market_data import (
    DataUnavailable,
    ToolResult,
    UnknownTicker,
    normalize_ticker,
)


class StubData:
    """Market data stand-in: TCS/RELIANCE resolve, NOTREAL is unknown, WIPRO is blocked."""

    def fundamentals(self, ticker: str) -> ToolResult:
        ticker = normalize_ticker(ticker)
        if ticker == "NOTREAL":
            raise UnknownTicker("No NSE or BSE stock found for NOTREAL.")
        if ticker == "WIPRO":
            raise DataUnavailable("Live data for WIPRO is unavailable right now.")
        return ToolResult(
            tool="get_fundamentals",
            ticker=ticker,
            data={"name": ticker.title(), "current_price": 100.0},
            as_of=date(2026, 12, 21),
            source="live",
        )


@pytest.fixture
def client_with_fake_data(monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "false")  # data-check is a local tool, off in the demo
    from investigate.web.app import app, get_market_data

    app.dependency_overrides[get_market_data] = lambda: StubData()
    yield TestClient(app)
    app.dependency_overrides.clear()


# ---- research endpoint fixtures ---------------------------------------------------

from investigate.agent.limits import RunLimiter  # noqa: E402
from tests.agent.fakes import (  # noqa: E402
    FakeData,
    ScriptedLLM,
    json_reply,
    sample_results,
    tool_reply,
)

GOOD = {
    "summary": "PE is 24.5.",
    "findings": [{"text": "1 month return is -3.2.", "tool": "get_price_history"}],
    "risks": [],
    "source_refs": [1],
}
CRIT = {"counterpoints": ["Volatility is 21.7."]}


def full_run():
    return [
        tool_reply("get_fundamentals", "get_price_history", "get_recent_news"),
        json_reply(GOOD),
        json_reply(CRIT),
    ]


class WebData(FakeData):
    """Sample results for any stock, except NOTREAL (unknown) and WIPRO (blocked)."""

    def fundamentals(self, ticker):
        if normalize_ticker(ticker) == "NOTREAL":
            raise UnknownTicker("No NSE or BSE stock found for NOTREAL.")
        if normalize_ticker(ticker) == "WIPRO":
            raise DataUnavailable("Live data for WIPRO is unavailable right now.")
        return super().fundamentals(ticker)


@pytest.fixture
def limiter():
    return RunLimiter(per_visitor=5, per_day=50, concurrent=1)


@pytest.fixture
def scripted_llm():
    return ScriptedLLM(full_run() * 6)


@pytest.fixture
def research_app(monkeypatch, limiter, scripted_llm):
    monkeypatch.setenv("DEMO_MODE", "true")
    from investigate.web.app import app, get_limiter, get_llm, get_market_data

    app.dependency_overrides[get_market_data] = lambda: WebData(sample_results())
    app.dependency_overrides[get_limiter] = lambda: limiter
    app.dependency_overrides[get_llm] = lambda: scripted_llm
    yield app
    app.dependency_overrides.clear()


@pytest.fixture
def research_client(research_app):
    return TestClient(research_app)


@pytest.fixture
def client_without_llm(research_app):
    from investigate.web.app import get_llm

    research_app.dependency_overrides[get_llm] = lambda: None
    return TestClient(research_app)
