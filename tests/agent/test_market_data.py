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


def yahoo_knows_only(mocker, *symbols):
    """Yahoo answers with a price for the given symbols and with nothing for any other."""

    def make(symbol):
        t = mocker.Mock()
        t.info = INFO if symbol in symbols else {}
        return t

    return mocker.patch("yfinance.Ticker", side_effect=make)


def test_unknown_ticker(mocker):
    yahoo_knows_only(mocker, "RELIANCE.NS")
    with pytest.raises(UnknownTicker):
        MarketData().fundamentals("NOTREAL")


def test_silent_yahoo_is_unavailable_not_unknown(mocker, samples):
    # From some cloud servers Yahoo answers every symbol with nothing, the known ones too.
    yahoo_knows_only(mocker)
    with pytest.raises(DataUnavailable) as e:
        MarketData(samples_dir=samples).fundamentals("WIPRO")
    assert "not found" not in str(e.value)
    assert "saved stocks" in str(e.value) and "TCS" in str(e.value)


def test_blocked_message_names_saved_stocks(mocker, samples):
    mocker.patch("yfinance.Ticker", side_effect=RuntimeError("429"))
    with pytest.raises(DataUnavailable) as e:
        MarketData(samples_dir=samples).fundamentals("WIPRO")
    assert "saved stocks" in str(e.value)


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


# ---- price history -------------------------------------------------------------

import pandas as pd  # noqa: E402


def closes(n=253, last=110.0, m1=105.0, m6=88.0, first=100.0):
    s = [100.0] * n
    s[0], s[-127], s[-22], s[-1] = first, m6, m1, last
    return pd.DataFrame({"Close": s})


def test_price_history_returns(mocker):
    mocker.patch("yfinance.Ticker").return_value.history.return_value = closes()
    d = MarketData().price_history("RELIANCE").data
    assert (d["return_1m_pct"], d["return_6m_pct"], d["return_1y_pct"]) == (4.76, 25.0, 10.0)
    assert d["period_months"] == [1, 6, 12]
    assert d["trading_days"] == 253
    assert d["annualised_volatility_pct"] > 0


def test_short_history_gives_none(mocker):
    mocker.patch("yfinance.Ticker").return_value.history.return_value = pd.DataFrame(
        {"Close": [10.0, 11.0, 12.0]}
    )
    d = MarketData().price_history("ITC").data
    assert d["return_6m_pct"] is None
    assert d["return_1m_pct"] is None
    assert d["return_1y_pct"] == 20.0


def test_empty_history_for_sample_uses_saved(mocker, samples):
    (samples / "ITC.json").write_text(
        json.dumps({"as_of": "2026-12-20", "get_price_history": {"return_1y_pct": 5.0}})
    )
    mocker.patch("yfinance.Ticker").return_value.history.return_value = pd.DataFrame({"Close": []})
    r = MarketData(samples_dir=samples).price_history("ITC")
    assert r.source == "saved" and r.data["return_1y_pct"] == 5.0


def test_empty_history_for_other_stock_is_unknown(mocker, samples):
    mocker.patch("yfinance.Ticker").return_value.history.return_value = pd.DataFrame({"Close": []})
    with pytest.raises(UnknownTicker):
        MarketData(samples_dir=samples).price_history("WIPRO")


# ---- news ----------------------------------------------------------------------

FEED = "https://news.google.com/rss/search"
RSS = """<rss><channel>
<item><title>Old item - Mint</title><link>https://n.example/a</link>
<pubDate>Tue, 27 Oct 2026 07:00:00 GMT</pubDate><source url="https://m.example">Mint</source></item>
<item><title>RIL pays ₹16,371 Crore - Kotak Neo</title><link>https://n.example/b</link>
<pubDate>Fri, 11 Dec 2026 08:00:00 GMT</pubDate><source url="https://k.example">Kotak Neo</source></item>
</channel></rss>"""


def rss_items(n, title="Headline"):
    items = "".join(
        f"<item><title>{title} {i}</title><link>https://n.example/{i}</link>"
        f"<pubDate>Fri, {i + 1:02d} Dec 2026 08:00:00 GMT</pubDate><source>Pub</source></item>"
        for i in range(n)
    )
    return f"<rss><channel>{items}</channel></rss>"


def test_news_parsed_newest_first(respx_mock, mocker):
    mocker.patch("yfinance.Ticker").return_value.info = INFO
    route = respx_mock.get(url__startswith=FEED).respond(200, text=RSS)
    items = MarketData().news("RELIANCE").data["items"]
    assert [i["index"] for i in items] == [1, 2]
    assert items[0] == {
        "index": 1,
        "title": "RIL pays ₹16,371 Crore",
        "publisher": "Kotak Neo",
        "published": "2026-12-11",
        "url": "https://n.example/b",
    }
    assert route.calls[0].request.url.params["q"] == '"Reliance Industries" share'


def test_no_news_is_empty_list(respx_mock, mocker):
    mocker.patch("yfinance.Ticker").return_value.info = INFO
    respx_mock.get(url__startswith=FEED).respond(200, text="<rss><channel></channel></rss>")
    assert MarketData().news("RELIANCE").data["items"] == []


def test_news_capped_at_eight(respx_mock, mocker):
    mocker.patch("yfinance.Ticker").return_value.info = INFO
    respx_mock.get(url__startswith=FEED).respond(200, text=rss_items(12))
    items = MarketData().news("RELIANCE").data["items"]
    assert len(items) == 8
    assert items[0]["published"] == "2026-12-12"


def test_long_title_cut_to_200(respx_mock, mocker):
    mocker.patch("yfinance.Ticker").return_value.info = INFO
    respx_mock.get(url__startswith=FEED).respond(200, text=rss_items(1, title="x" * 300))
    assert len(MarketData().news("RELIANCE").data["items"][0]["title"]) == 200


def test_news_feed_down_uses_saved(respx_mock, mocker, samples):
    mocker.patch("yfinance.Ticker").return_value.info = INFO
    respx_mock.get(url__startswith=FEED).respond(503)
    with pytest.raises(DataUnavailable):
        MarketData(samples_dir=samples).news("WIPRO")
