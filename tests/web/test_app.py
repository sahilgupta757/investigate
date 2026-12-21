from datetime import UTC, datetime
from unittest.mock import patch

from fastapi.testclient import TestClient

from investigate.models.holdings import Holding, PortfolioSnapshot


def test_dashboard_renders():
    # we must import app inside or patch before import if app initializes during import.
    # To be safe, patch first.
    with patch("investigate.web.app.get_current_portfolio") as mock_get:
        dummy = PortfolioSnapshot(
            as_of=datetime.now(UTC),
            source="openalgo",
            holdings=[
                Holding(
                    ticker="RELIANCE",
                    isin="123",
                    quantity=10,
                    avg_price=2500,
                    asset_type="equity",
                )
            ],
        )
        mock_get.return_value = (dummy, False)

        from investigate.web.app import app

        client = TestClient(app)
        response = client.get("/")
        assert response.status_code == 200
        assert "RELIANCE" in response.text
        assert "Invested Value" in response.text
        assert "Chart.js" in response.text or "chart.js" in response.text


def test_dashboard_empty_state():
    with patch("investigate.web.app.get_current_portfolio") as mock_get:
        mock_get.return_value = (None, False)
        from investigate.web.app import app

        client = TestClient(app)
        response = client.get("/")
        assert response.status_code == 200
        assert "log into OpenAlgo" in response.text or "connect the broker" in response.text


def test_healthz():
    from investigate.web.app import app

    assert TestClient(app).get("/healthz").json() == {"status": "ok"}


def test_demo_mode_hides_broker_routes(monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "true")
    from investigate.web.app import app

    c = TestClient(app)
    assert c.post("/api/fast-pass").status_code == 404
    home = c.get("/")
    assert home.status_code == 200
    assert "research agent demo" in home.text
    assert "Invested Value" not in home.text
