import json
from datetime import date

import pytest

from investigate.agent.market_data import (
    FAILURE_MEMORY_S,
    HTTP_TIMEOUT_S,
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


CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/"


def chart_json(closes=None, price=12740.0, high=15000.0, low=9600.0):
    closes = closes if closes is not None else [100.0] * 252 + [110.0]
    meta = {
        "longName": "Dixon Technologies (India) Limited",
        "regularMarketPrice": price,
        "fiftyTwoWeekHigh": high,
        "fiftyTwoWeekLow": low,
    }
    return json.dumps(
        {"chart": {"result": [{"meta": meta, "indicators": {"quote": [{"close": closes}]}}]}}
    )


SCREENER_HTML = """<ul id="top-ratios">
<li class="flex"> <span class="name"> Market Cap </span>
  <span class="nowrap value"> &#x20b9; <span class="number">77,728</span> Cr. </span> </li>
<li class="flex"> <span class="name"> Current Price </span>
  <span class="nowrap value"> <span class="number">12,699</span> </span> </li>
<li class="flex"> <span class="name"> Stock P/E </span>
  <span class="nowrap value"> <span class="number">50.1</span> </span> </li>
</ul>"""


def web(mocker, pages):
    """Answer fetch_url from a {url prefix: (status, body)} map; 404 for anything else."""

    def fetch(url):
        for prefix, reply in pages.items():
            if url.startswith(prefix):
                return reply
        return 404, "not found"

    return mocker.patch("investigate.agent.market_data.fetch_url", side_effect=fetch)


@pytest.fixture(autouse=True)
def no_snapshot(mocker, tmp_path_factory):
    """Tests use no weekly snapshot unless they write one."""
    path = tmp_path_factory.mktemp("snap") / "financials.json"
    mocker.patch("investigate.agent.market_data.SNAPSHOT_PATH", path)
    return path


def write_snapshot(path, ticker="DIXON", as_of="2026-12-20", **extra):
    entry = {
        "as_of": as_of,
        "sector": "Consumer Durables",
        "eps": 254.29,
        "shares": 61010989,
        "financials": {"figures": "consolidated", "roe_pct": 25.2, "debt_to_equity": 0.21},
        **extra,
    }
    path.write_text(json.dumps({"as_of": as_of, "stocks": {ticker: entry}}))


@pytest.fixture(autouse=True)
def no_network(mocker):
    """Tests never reach the real fallback sources unless they say what those return."""
    mocker.patch(
        "investigate.agent.market_data.fetch_url",
        side_effect=ConnectionError("network disabled in tests"),
    )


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
    web(mocker, {})  # the chart answers 404 on both exchanges
    with pytest.raises(UnknownTicker):
        MarketData().fundamentals("NOTREAL")


def test_quote_blocked_falls_back_to_chart_and_screener(mocker, samples):
    # On cloud servers Yahoo's quote service answers 401 "Invalid Crumb"; the chart still works.
    mocker.patch("yfinance.Ticker").return_value.info = {}
    fetch = web(
        mocker,
        {
            CHART_URL + "DIXON.NS": (200, chart_json()),
            "https://www.screener.in/company/DIXON/consolidated/": (200, SCREENER_HTML),
        },
    )
    r = MarketData(samples_dir=samples).fundamentals("DIXON")
    assert r.source == "live"
    d = r.data
    assert d["name"] == "Dixon Technologies (India) Limited"
    assert d["current_price"] == 12740.0
    assert (d["fifty_two_week_high"], d["fifty_two_week_low"]) == (15000.0, 9600.0)
    assert d["pct_below_52w_high"] == 15.07
    assert d["pe_ratio"] == 50.1
    assert d["market_cap_crore"] == 77728.0
    assert d["market_cap"] == 777280000000.0
    assert d["sector"] == "Consumer Durables"  # industry from the NSE index list
    assert fetch.call_count == 2


def test_fallback_without_ratios_still_gives_price(mocker, samples):
    mocker.patch("yfinance.Ticker", side_effect=RuntimeError("401 Invalid Crumb"))
    web(mocker, {CHART_URL + "DIXON.NS": (200, chart_json())})
    d = MarketData(samples_dir=samples).fundamentals("DIXON").data
    assert d["current_price"] == 12740.0
    assert d["pe_ratio"] is None and d["market_cap_crore"] is None


def test_fallback_tries_bse_chart(mocker, samples):
    mocker.patch("yfinance.Ticker").return_value.info = {}
    web(mocker, {CHART_URL + "DIXON.BO": (200, chart_json(price=12700.0))})
    assert MarketData(samples_dir=samples).fundamentals("DIXON").data["current_price"] == 12700.0


def test_everything_blocked_is_unavailable_with_saved_stocks(mocker, samples):
    mocker.patch("yfinance.Ticker").return_value.info = {}
    web(mocker, {CHART_URL: (429, "Too Many Requests")})
    with pytest.raises(DataUnavailable) as e:
        MarketData(samples_dir=samples).fundamentals("WIPRO")
    msg = str(e.value)
    assert "not found" not in msg and "Unavailable)" not in msg and "Error" not in msg
    assert "saved stocks" in msg and "TCS" in msg


def test_data_failure_is_logged(mocker, samples, caplog):
    mocker.patch("yfinance.Ticker", side_effect=RuntimeError("401 Invalid Crumb"))
    with pytest.raises(DataUnavailable):
        MarketData(samples_dir=samples).fundamentals("WIPRO")
    assert "Invalid Crumb" in caplog.text and "WIPRO" in caplog.text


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
    web(mocker, {})
    with pytest.raises(UnknownTicker):
        MarketData(samples_dir=samples).price_history("WIPRO")


def test_history_falls_back_to_chart(mocker, samples):
    mocker.patch("yfinance.Ticker").return_value.history.return_value = pd.DataFrame({"Close": []})
    series = [100.0] * 253
    series[-1] = 110.0
    series[5] = None  # the chart has gaps on some days
    web(mocker, {CHART_URL + "DIXON.NS": (200, chart_json(closes=series))})
    r = MarketData(samples_dir=samples).price_history("DIXON")
    assert r.source == "live"
    assert r.data["return_1y_pct"] == 10.0 and r.data["trading_days"] == 252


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


@pytest.mark.parametrize(
    "text,want", [("77,728", 77728.0), ("50.1", 50.1), ("", None), (" ", None)]
)
def test_parse_screener_number(text, want):
    from investigate.agent.market_data import _parse_number

    assert _parse_number(text) == want


# ---- financials (Screener.in) --------------------------------------------------

SCREENER_URL = "https://www.screener.in/company/"


def ranges(title, rows):
    cells = "".join(f"<tr> <td>{k}:</td> <td>{v}</td> </tr>" for k, v in rows)
    return f'<table class="ranges-table"> <tr> <th colspan="2">{title}</th> </tr> {cells} </table>'


def financials_page(borrowings="295", dividend="0.08"):
    top = f"""<ul id="top-ratios">
<li> <span class="name"> Market Cap </span> <span class="value"> <span class="number">77,728</span> Cr. </span> </li>
<li> <span class="name"> Current Price </span> <span class="value"> <span class="number">12,740</span> </span> </li>
<li> <span class="name"> Stock P/E </span> <span class="value"> <span class="number">50.1</span> </span> </li>
<li> <span class="name"> Book Value </span> <span class="value"> <span class="number">961</span> </span> </li>
<li> <span class="name"> Dividend Yield </span> <span class="value"> <span class="number">{dividend}</span> % </span> </li>
<li> <span class="name"> ROCE </span> <span class="value"> <span class="number">29.2</span> % </span> </li>
<li> <span class="name"> ROE </span> <span class="value"> <span class="number">25.2</span> % </span> </li>
</ul>"""
    growth = (
        ranges(
            "Compounded Sales Growth",
            [("10 Years", "43%"), ("5 Years", "50%"), ("3 Years", "59%"), ("TTM", "21%")],
        )
        + ranges(
            "Compounded Profit Growth",
            [("10 Years", "39%"), ("5 Years", "43%"), ("3 Years", "52%"), ("TTM", "-4%")],
        )
        + ranges(
            "Return on Equity",
            [("10 Years", "24%"), ("5 Years", "23%"), ("3 Years", "26%"), ("Last Year", "31%")],
        )
    )
    sheet = f"""<section id="balance-sheet"> <table class="data-table"> <thead> <tr> <th class="text"></th>
<th>Mar 2024</th> <th>Mar 2025</th> <th>Sep 2025</th> </tr> </thead> <tbody>
<tr> <td class="text"> Equity Capital </td> <td>12</td> <td>12</td> <td>12</td> </tr>
<tr> <td class="text"> Reserves </td> <td>2,600</td> <td>3,200</td> <td>3,920</td> </tr>
<tr> <td class="text"> <button onclick="x"> Borrowings&nbsp;<span>+</span> </button> </td> <td>200</td> <td>250</td> <td>{borrowings}</td> </tr>
</tbody> </table> </section>"""
    return top + growth + sheet


def test_financials_from_screener(mocker, samples):
    web(mocker, {SCREENER_URL + "DIXON/consolidated/": (200, financials_page())})
    r = MarketData(samples_dir=samples).financials("DIXON")
    assert r.tool == "get_financials" and r.source == "live"
    d = r.data
    assert d["figures"] == "consolidated"
    assert (d["sales_growth_3y_pct"], d["sales_growth_5y_pct"], d["sales_growth_ttm_pct"]) == (
        59.0,
        50.0,
        21.0,
    )
    assert (d["profit_growth_3y_pct"], d["profit_growth_5y_pct"], d["profit_growth_ttm_pct"]) == (
        52.0,
        43.0,
        -4.0,
    )
    assert (d["roe_pct"], d["roe_3y_avg_pct"], d["roce_pct"]) == (25.2, 26.0, 29.2)
    assert d["book_value"] == 961.0 and d["price_to_book"] == 13.26
    assert d["dividend_yield_pct"] == 0.08
    assert d["borrowings_crore"] == 295.0 and d["net_worth_crore"] == 3932.0
    assert d["debt_to_equity"] == 0.08
    assert d["balance_sheet_as_of"] == "Sep 2025"


def test_financials_standalone_when_no_consolidated(mocker, samples):
    web(
        mocker,
        {
            SCREENER_URL + "DIXON/consolidated/": (404, "not found"),  # checked first
            SCREENER_URL + "DIXON/": (200, financials_page()),
        },
    )
    assert MarketData(samples_dir=samples).financials("DIXON").data["figures"] == "standalone"


def test_financials_missing_parts_are_none(mocker, samples):
    web(mocker, {SCREENER_URL + "DIXON/consolidated/": (200, "<html>no tables</html>")})
    d = MarketData(samples_dir=samples).financials("DIXON").data
    assert d["roe_pct"] is None and d["debt_to_equity"] is None and d["sales_growth_3y_pct"] is None


def test_financials_debt_free(mocker, samples):
    web(mocker, {SCREENER_URL + "DIXON/consolidated/": (200, financials_page(borrowings="0"))})
    assert MarketData(samples_dir=samples).financials("DIXON").data["debt_to_equity"] == 0.0


def test_financials_unknown_stock(mocker, samples):
    web(mocker, {})
    with pytest.raises(UnknownTicker):
        MarketData(samples_dir=samples).financials("NOTREAL")


def test_financials_blocked_uses_saved_for_sample(mocker, samples):
    (samples / "TCS.json").write_text(
        json.dumps({"as_of": "2026-12-20", "get_financials": {"roe_pct": 52.4}})
    )
    web(mocker, {SCREENER_URL: (403, "blocked")})
    r = MarketData(samples_dir=samples).financials("TCS")
    assert r.source == "saved" and r.data["roe_pct"] == 52.4


# ---- weekly financials snapshot -------------------------------------------------


def test_fundamentals_fallback_uses_snapshot_per_share(mocker, samples, no_snapshot):
    write_snapshot(no_snapshot)
    mocker.patch("yfinance.Ticker").return_value.info = {}
    fetch = web(mocker, {CHART_URL + "DIXON.NS": (200, chart_json(price=12740.0))})
    d = MarketData(samples_dir=samples, today=lambda: date(2026, 12, 21)).fundamentals("DIXON").data
    assert d["pe_ratio"] == 50.1  # live price / weekly EPS, computed in Python
    assert d["market_cap_crore"] == 77728.0  # 12740 x 61010989 / 1e7, rounded
    assert d["market_cap"] == 12740.0 * 61010989
    assert d["sector"] == "Consumer Durables"
    assert d["per_share_as_of"] == "2026-12-20"
    assert fetch.call_count == 1  # chart only: no Screener request


def test_financials_from_fresh_snapshot(mocker, samples, no_snapshot):
    write_snapshot(no_snapshot)
    fetch = web(mocker, {})
    r = MarketData(samples_dir=samples, today=lambda: date(2026, 12, 23)).financials("DIXON")
    assert r.source == "weekly" and r.as_of == date(2026, 12, 20)
    assert r.data["roe_pct"] == 25.2
    assert fetch.call_count == 0


def test_stale_snapshot_tries_live_first(mocker, samples, no_snapshot):
    write_snapshot(no_snapshot, as_of="2026-11-01")
    web(mocker, {SCREENER_URL + "DIXON/consolidated/": (200, financials_page())})
    r = MarketData(samples_dir=samples, today=lambda: date(2026, 12, 21)).financials("DIXON")
    assert r.source == "live" and r.data["sales_growth_3y_pct"] == 59.0


def test_stale_snapshot_is_last_resort(mocker, samples, no_snapshot):
    write_snapshot(no_snapshot, as_of="2026-11-01")
    web(mocker, {SCREENER_URL: (429, "Too Many Requests")})
    r = MarketData(samples_dir=samples, today=lambda: date(2026, 12, 21)).financials("DIXON")
    assert r.source == "weekly" and r.as_of == date(2026, 11, 1)


def test_financials_name_their_periods(mocker, samples):
    # "3-year growth" must be checkable: the gate reads values, never field names.
    web(mocker, {SCREENER_URL + "DIXON/consolidated/": (200, financials_page())})
    d = MarketData(samples_dir=samples).financials("DIXON").data
    assert d["growth_periods_years"] == [3, 5] and d["ttm_months"] == 12


def test_failed_source_is_not_asked_again_for_a_while(mocker, samples):
    t = mocker.patch("yfinance.Ticker", side_effect=RuntimeError("timed out"))
    clock = [1000.0]
    md = MarketData(samples_dir=samples, now=lambda: clock[0])
    assert md.fundamentals("TCS").source == "saved"
    calls = t.call_count
    assert md.fundamentals("TCS").source == "saved"
    with pytest.raises(DataUnavailable):
        md.fundamentals("WIPRO")
    wipro_calls = t.call_count
    with pytest.raises(DataUnavailable):
        md.fundamentals("WIPRO")
    assert t.call_count == wipro_calls  # neither stock went back to the dead source
    assert wipro_calls > calls
    clock[0] += FAILURE_MEMORY_S + 1
    md.fundamentals("TCS")
    assert t.call_count > wipro_calls


def test_a_hanging_source_gives_up_well_inside_the_tool_timeout():
    from investigate.config import Settings

    # a tool may try two addresses (NSE, then BSE) before it falls back to a saved copy
    assert 2 * HTTP_TIMEOUT_S < Settings().tool_timeout_s
