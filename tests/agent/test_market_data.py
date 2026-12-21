import json
from datetime import date

import pytest

from investigate.agent.market_data import (
    DataUnavailable,
    InvalidTicker,
    MarketData,
    UnknownTicker,
    normalize_ticker,
)

INFO = {
    "longName": "Reliance Industries Limited",
    "sector": "Energy",
    "currentPrice": 1235.0,
    "trailingPE": 20.319185,
    "marketCap": 16712685584384,
    "fiftyTwoWeekHigh": 1611.8,
    "fiftyTwoWeekLow": 1152.2,
}


@pytest.fixture
def samples(tmp_path):
    (tmp_path / "TCS.json").write_text(
        json.dumps(
            {
                "as_of": "2026-12-20",
                "get_fundamentals": {"name": "Tata Consultancy Services", "current_price": 3200.0},
            }
        )
    )
    return tmp_path


@pytest.mark.parametrize(
    "raw,want",
    [
        ("reliance ", "RELIANCE"),
        ("RELIANCE.NS", "RELIANCE"),
        ("m&m", "M&M"),
        ("Bajaj-Auto.bo", "BAJAJ-AUTO"),
    ],
)
def test_normalize_ok(raw, want):
    assert normalize_ticker(raw) == want


@pytest.mark.parametrize("raw", ["", "   ", "A" * 40, "DROP TABLE", "RELIANCE;", "../etc"])
def test_normalize_rejects(raw):
    with pytest.raises(InvalidTicker):
        normalize_ticker(raw)


def test_fundamentals_live(mocker):
    mocker.patch("yfinance.Ticker").return_value.info = INFO
    r = MarketData().fundamentals("RELIANCE")
    assert (r.source, r.tool, r.ticker) == ("live", "get_fundamentals", "RELIANCE")
    assert r.data["market_cap_crore"] == 1671268.56
    assert r.data["pct_below_52w_high"] == 23.38
    assert r.data["weeks_in_range"] == 52
    assert r.data["name"] == "Reliance Industries Limited"


def test_falls_back_to_bse(mocker):
    t = mocker.patch("yfinance.Ticker")
    nse, bse = mocker.MagicMock(), mocker.MagicMock()
    nse.info, bse.info = {}, INFO
    t.side_effect = lambda sym: nse if sym.endswith(".NS") else bse
    assert MarketData().fundamentals("RELIANCE").data["current_price"] == 1235.0


def test_partial_data_gives_none(mocker):
    mocker.patch("yfinance.Ticker").return_value.info = {"currentPrice": 100.0}
    d = MarketData().fundamentals("ITC").data
    assert d["pe_ratio"] is None
    assert d["market_cap_crore"] is None
    assert d["pct_below_52w_high"] is None


def test_unknown_ticker(mocker):
    mocker.patch("yfinance.Ticker").return_value.info = {}
    with pytest.raises(UnknownTicker):
        MarketData().fundamentals("NOTREAL")


def test_blocked_sample_uses_saved(mocker, samples):
    mocker.patch("yfinance.Ticker", side_effect=RuntimeError("429"))
    r = MarketData(samples_dir=samples).fundamentals("TCS")
    assert r.source == "saved"
    assert r.as_of == date(2026, 12, 20)
    assert r.data["current_price"] == 3200.0


def test_sample_reported_not_found_uses_saved(mocker, samples):
    mocker.patch("yfinance.Ticker").return_value.info = {}
    assert MarketData(samples_dir=samples).fundamentals("TCS").source == "saved"


def test_blocked_non_sample_is_unavailable(mocker, samples):
    mocker.patch("yfinance.Ticker", side_effect=RuntimeError("429"))
    with pytest.raises(DataUnavailable):
        MarketData(samples_dir=samples).fundamentals("WIPRO")


def test_live_result_cached_for_the_day(mocker):
    t = mocker.patch("yfinance.Ticker")
    t.return_value.info = INFO
    md = MarketData()
    md.fundamentals("RELIANCE")
    md.fundamentals("RELIANCE")
    assert t.call_count == 1


def test_cache_expires_next_day(mocker):
    t = mocker.patch("yfinance.Ticker")
    t.return_value.info = INFO
    day = [date(2026, 12, 21)]
    md = MarketData(today=lambda: day[0])
    md.fundamentals("RELIANCE")
    day[0] = date(2026, 12, 22)
    md.fundamentals("RELIANCE")
    assert t.call_count == 2
