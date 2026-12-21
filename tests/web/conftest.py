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
    monkeypatch.setenv("DEMO_MODE", "true")
    from investigate.web.app import app, get_market_data

    app.dependency_overrides[get_market_data] = lambda: StubData()
    yield TestClient(app)
    app.dependency_overrides.clear()
