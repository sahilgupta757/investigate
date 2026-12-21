"""Read-only market data for one NSE/BSE stock, with a day cache and saved-sample fallback.

Every derived value (crore conversion, distance from the 52-week high) is computed here in
Python so the model never does arithmetic.
"""

import html
import json
import logging
import math
import re
import threading
import time
from collections.abc import Callable
from datetime import UTC, date, datetime
from email.utils import parsedate_to_datetime
from functools import cache
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

import httpx
import yfinance as yf
from curl_cffi import requests as browser_requests
from defusedxml import ElementTree
from pydantic import BaseModel

from investigate.agent.snapshot import (
    SNAPSHOT_FRESH_DAYS,
    SNAPSHOT_PATH,
    FinancialsSnapshot,
    load_universe,
)

SAMPLES_DIR = Path(__file__).parent / "samples"
SAMPLE_TICKERS: tuple[str, ...] = ("RELIANCE", "TCS", "HDFCBANK", "INFY", "ITC")

ToolName = Literal["get_fundamentals", "get_price_history", "get_recent_news", "get_financials"]

_TICKER_RE = re.compile(r"^[A-Z0-9&-]{1,15}$")
_SUFFIX_RE = re.compile(r"\.(NS|BO)$")

_COMPANY_SUFFIX_RE = re.compile(r"\s+(Limited|Ltd\.?)$", re.IGNORECASE)
NEWS_FEED_URL = "https://news.google.com/rss/search"
MAX_NEWS_ITEMS = 8
MAX_TITLE_CHARS = 200
# Short enough that two tries (NSE, then BSE) end inside the 10 s tool timeout, so a hanging
# source still falls back to the saved copy instead of the tool being abandoned.
HTTP_TIMEOUT_S = 4
# A source that just failed for a stock is not asked again for this long.
FAILURE_MEMORY_S = 300
# Yahoo's quote service needs a session cookie ("crumb") that it refuses to cloud servers.
# Its chart service needs none, and Screener.in has P/E and market cap. Both are fallbacks.
CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range=1y&interval=1d"
SCREENER_URLS = (
    "https://www.screener.in/company/{ticker}/consolidated/",
    "https://www.screener.in/company/{ticker}/",
)
CRORE = 1e7

log = logging.getLogger(__name__)
TRADING_DAYS_PER_YEAR = 252
_ROWS_1M, _ROWS_6M = 21, 126


class InvalidTicker(ValueError):
    """The input is not a well-formed NSE/BSE symbol."""


class UnknownTicker(LookupError):
    """Yahoo answered, but neither exchange knows the symbol."""


class DataUnavailable(RuntimeError):
    """Live data could not be fetched and no saved copy exists."""


class ToolResult(BaseModel):
    """What a tool returns: the data plus where and when it came from."""

    tool: ToolName
    ticker: str
    data: dict
    as_of: date
    # live: fetched now. weekly: the weekly financials copy. saved: a fixed copy of a sample stock.
    source: Literal["live", "weekly", "saved"]


def utc_today() -> date:
    """Today's date in UTC."""
    return datetime.now(UTC).date()


def normalize_ticker(raw: str) -> str:
    """Upper-case, trim and drop a .NS/.BO suffix; raise InvalidTicker if malformed."""
    symbol = _SUFFIX_RE.sub("", (raw or "").strip().upper())
    if not _TICKER_RE.fullmatch(symbol):
        raise InvalidTicker(f"'{raw.strip()[:20]}' is not a valid NSE/BSE symbol.")
    return symbol


def _round(value: float | None, places: int = 2) -> float | None:
    return None if value is None else round(value, places)


def _num(value: Any) -> float | None:
    """Yahoo sometimes returns strings or 'Infinity'; keep only real numbers."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    value = float(value)
    return value if value == value and abs(value) != float("inf") else None


class MarketData:
    """Live Yahoo data with an in-memory day cache and saved copies for the sample stocks."""

    def __init__(
        self,
        samples_dir: Path = SAMPLES_DIR,
        today: Callable[[], date] = utc_today,
        now: Callable[[], float] = time.monotonic,
    ) -> None:
        self._samples_dir = samples_dir
        self._today = today
        self._now = now
        self._failed_at: dict[tuple[str, str], float] = {}
        self._cache: dict[tuple[str, str, date], ToolResult] = {}
        self._lock = threading.Lock()
        self._snapshot: FinancialsSnapshot | None = None

    # ---- public tools -------------------------------------------------------------

    def fundamentals(self, ticker: str) -> ToolResult:
        """Sector, price, P/E, market cap and 52-week range, plus values derived from them."""
        return self._get("get_fundamentals", ticker, self._live_fundamentals)

    def price_history(self, ticker: str) -> ToolResult:
        """1-month, 6-month and 1-year returns and annualised volatility, computed in Python."""
        return self._get("get_price_history", ticker, self._live_price_history)

    def news(self, ticker: str) -> ToolResult:
        """Up to 8 recent headlines about the company, newest first. Third-party text."""
        return self._get("get_recent_news", ticker, self._live_news)

    def financials(self, ticker: str) -> ToolResult:
        """Growth, returns on capital, book value, dividend yield and debt, from Screener.in.

        A weekly copy less than SNAPSHOT_FRESH_DAYS old is used as is; otherwise Screener is
        read live, and an older weekly copy is the last resort.
        """
        ticker = normalize_ticker(ticker)
        weekly = self._weekly(ticker)
        weekly_result = None
        if weekly is not None:
            weekly_result = ToolResult(
                tool="get_financials",
                ticker=ticker,
                data=weekly["financials"],
                as_of=date.fromisoformat(weekly["as_of"]),
                source="weekly",
            )
            if self._is_fresh(weekly):
                return weekly_result
        try:
            return self._get("get_financials", ticker, _live_financials)
        except DataUnavailable:
            if weekly_result is None:
                raise
            return weekly_result

    # ---- plumbing -----------------------------------------------------------------

    def _get(self, tool: ToolName, ticker: str, fetch: Callable[[str], dict]) -> ToolResult:
        ticker = normalize_ticker(ticker)
        key = (tool, ticker, self._today())
        with self._lock:
            if key in self._cache:
                return self._cache[key]
            failed_at = self._failed_at.get((tool, ticker))
        recently_failed = failed_at is not None and self._now() - failed_at < FAILURE_MEMORY_S
        try:
            if recently_failed:
                raise DataUnavailable("this source failed a few minutes ago")
            data = fetch(ticker)
        except UnknownTicker:
            saved = self._saved(tool, ticker)
            if saved is None:
                raise
            return saved
        except Exception as exc:  # Yahoo/network failures of any kind, DataUnavailable included
            if not recently_failed:
                log.warning("%s for %s failed: %s: %s", tool, ticker, type(exc).__name__, exc)
                with self._lock:
                    self._failed_at[(tool, ticker)] = self._now()
            saved = self._saved(tool, ticker)
            if saved is None:
                raise DataUnavailable(_unavailable_message(ticker)) from exc
            return saved
        result = ToolResult(tool=tool, ticker=ticker, data=data, as_of=key[2], source="live")
        with self._lock:
            self._cache[key] = result
        return result

    def _saved(self, tool: ToolName, ticker: str) -> ToolResult | None:
        path = self._samples_dir / f"{ticker}.json"
        if not path.is_file():
            return None
        payload = json.loads(path.read_text())
        if tool not in payload:
            return None
        return ToolResult(
            tool=tool,
            ticker=ticker,
            data=payload[tool],
            as_of=date.fromisoformat(payload["as_of"]),
            source="saved",
        )

    def _weekly(self, ticker: str) -> dict | None:
        """This stock's entry in the weekly financials snapshot, if any."""
        if self._snapshot is None:
            self._snapshot = FinancialsSnapshot(SNAPSHOT_PATH)
        return self._snapshot.entry(ticker)

    def _is_fresh(self, weekly: dict) -> bool:
        age = (self._today() - date.fromisoformat(weekly["as_of"])).days
        return age <= SNAPSHOT_FRESH_DAYS

    def _info(self, ticker: str) -> dict | None:
        """Yahoo quote info, NSE first then BSE; None when Yahoo gives no price (or refuses)."""
        try:
            for suffix in (".NS", ".BO"):
                info = yf.Ticker(f"{ticker}{suffix}").info or {}
                if _num(info.get("currentPrice")) is not None:
                    return info
        except Exception as exc:
            log.warning("yahoo quote for %s failed: %s: %s", ticker, type(exc).__name__, exc)
        return None

    def _live_fundamentals(self, ticker: str) -> dict:
        info = self._info(ticker)
        if info is None:
            weekly = self._weekly(ticker)
            return _fundamentals_from_chart(
                ticker, weekly, weekly is not None and self._is_fresh(weekly)
            )
        price = _num(info.get("currentPrice"))
        market_cap = _num(info.get("marketCap"))
        high = _num(info.get("fiftyTwoWeekHigh"))
        low = _num(info.get("fiftyTwoWeekLow"))
        below_high = (high - price) / high * 100 if high and price is not None else None
        return {
            "name": info.get("longName") or info.get("shortName"),
            "sector": info.get("sector"),
            "current_price": price,
            "pe_ratio": _round(_num(info.get("trailingPE"))),
            "market_cap": market_cap,
            "market_cap_crore": _round(market_cap / 1e7) if market_cap is not None else None,
            "fifty_two_week_high": high,
            "fifty_two_week_low": low,
            "pct_below_52w_high": _round(below_high),
            "weeks_in_range": 52,
        }

    def _live_price_history(self, ticker: str) -> dict:
        closes: list[float] = []
        for suffix in (".NS", ".BO"):
            frame = yf.Ticker(f"{ticker}{suffix}").history(period="1y")
            if frame is not None and len(frame) > 0:
                closes = [float(c) for c in frame["Close"].dropna()]
                break
        if not closes:
            # Empty for both exchanges: unknown stock, or Yahoo is refusing this server.
            closes = _chart(ticker)["closes"]
        return price_stats(closes)

    def _live_news(self, ticker: str) -> dict:
        name = self.fundamentals(ticker).data.get("name") or ticker
        name = _COMPANY_SUFFIX_RE.sub("", name).strip()
        params = {"q": f'"{name}" share', "hl": "en-IN", "gl": "IN", "ceid": "IN:en"}
        response = httpx.get(NEWS_FEED_URL, params=params, timeout=HTTP_TIMEOUT_S)
        response.raise_for_status()
        return {"items": parse_news_feed(response.text)}


def _unavailable_message(ticker: str) -> str:
    saved = ", ".join(SAMPLE_TICKERS)
    return (
        f"Live data for {ticker} is unavailable from the server right now. "
        f"Try one of the saved stocks: {saved}."
    )


def fetch_url(url: str) -> tuple[int, str]:
    """GET a page the way a browser would (some sources refuse plain HTTP clients)."""
    response = browser_requests.get(url, impersonate="chrome", timeout=HTTP_TIMEOUT_S)
    return response.status_code, response.text


def _chart(ticker: str) -> dict:
    """Name, price, 52-week range and daily closes from Yahoo's chart service, NSE then BSE.

    Raises UnknownTicker when both exchanges answer 404, DataUnavailable on any other refusal.
    """
    statuses = []
    for suffix in (".NS", ".BO"):
        status, body = fetch_url(CHART_URL.format(symbol=f"{ticker}{suffix}"))
        statuses.append(status)
        if status != 200:
            continue
        result = json.loads(body)["chart"]["result"][0]
        meta = result["meta"]
        raw = result["indicators"]["quote"][0].get("close") or []
        return {
            "name": meta.get("longName") or meta.get("shortName"),
            "price": _num(meta.get("regularMarketPrice")),
            "high": _num(meta.get("fiftyTwoWeekHigh")),
            "low": _num(meta.get("fiftyTwoWeekLow")),
            "closes": [float(c) for c in raw if _num(c) is not None],
        }
    if all(status == 404 for status in statuses):
        raise UnknownTicker(f"No NSE or BSE stock found for {ticker}.")
    raise DataUnavailable(f"chart service answered {statuses}")


_RATIO_RE = re.compile(
    r'<span class="name">\s*([^<]+?)\s*</span>.*?<span class="number">([^<]*)</span>', re.S
)


def _parse_number(text: str) -> float | None:
    """'77,728' -> 77728.0; blank or non-numeric -> None."""
    try:
        return _num(float(html.unescape(text).replace(",", "").replace("%", "").strip()))
    except ValueError:
        return None


def screener_page(ticker: str) -> tuple[str, str]:
    """Screener.in company page as (figures, html): consolidated if it exists, else standalone.

    Raises UnknownTicker when both pages are 404, DataUnavailable on any other refusal.
    """
    statuses = []
    for figures, url in zip(("consolidated", "standalone"), SCREENER_URLS, strict=True):
        status, body = fetch_url(url.format(ticker=quote(ticker, safe="")))
        statuses.append(status)
        if status == 200:
            return figures, body
        if status != 404:
            break
    if statuses == [404, 404]:
        raise UnknownTicker(f"No company page found for {ticker}.")
    raise DataUnavailable(f"screener answered {statuses}")


def top_ratios(page: str) -> dict[str, float | None]:
    """The headline numbers at the top of a Screener page, keyed by their label."""
    block = re.search(r'<ul id="top-ratios">(.*?)</ul>', page, re.S)
    found = _RATIO_RE.findall(block.group(1)) if block else []
    return {name: _parse_number(text) for name, text in found}


def _screener_ratios(ticker: str) -> dict[str, float | None]:
    """P/E and market cap (crore) from Screener.in; empty values if it cannot be read."""
    try:
        ratios = top_ratios(screener_page(ticker)[1])
    except Exception as exc:
        log.warning("screener for %s failed: %s: %s", ticker, type(exc).__name__, exc)
        ratios = {}
    return {"pe_ratio": ratios.get("Stock P/E"), "market_cap_crore": ratios.get("Market Cap")}


def _text(fragment: str) -> str:
    """Visible text of an HTML fragment, whitespace collapsed."""
    plain = html.unescape(re.sub(r"<[^>]+>", " ", fragment)).replace("\xa0", " ")
    return re.sub(r"\s+", " ", plain).strip()


def _ranges_tables(page: str) -> dict[str, dict[str, float | None]]:
    """Screener's small growth tables: {"Compounded Sales Growth": {"3 Years": 59.0, ...}}."""
    tables = {}
    for body in re.findall(r'<table class="ranges-table">(.*?)</table>', page, re.S):
        title = re.search(r"<th[^>]*>(.*?)</th>", body, re.S)
        rows = re.findall(r"<td>(.*?):</td>\s*<td>(.*?)</td>", body, re.S)
        if title:
            tables[_text(title.group(1))] = {_text(k): _parse_number(_text(v)) for k, v in rows}
    return tables


def _balance_sheet(page: str) -> tuple[str | None, dict[str, float | None]]:
    """Latest balance-sheet column: (its date label, {row label: value in crore})."""
    section = re.search(r'id="balance-sheet".*?</table>', page, re.S)
    if not section:
        return None, {}
    headers = [_text(h) for h in re.findall(r"<th[^>]*>(.*?)</th>", section.group(0), re.S)]
    latest: dict[str, float | None] = {}
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", section.group(0), re.S):
        cells = [_text(c) for c in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]
        if len(cells) >= 2:
            latest[cells[0].rstrip("+ ").strip()] = _parse_number(cells[-1])
    return (headers[-1] if headers else None), latest


def _live_financials(ticker: str) -> dict:
    return financials_from_page(*screener_page(ticker))


def financials_from_page(figures: str, page: str) -> dict:
    """The financials tool's data from one Screener company page; missing parts are None."""
    ratios = top_ratios(page)
    growth = _ranges_tables(page)
    sales = growth.get("Compounded Sales Growth", {})
    profit = growth.get("Compounded Profit Growth", {})
    roe_history = growth.get("Return on Equity", {})
    as_of, sheet = _balance_sheet(page)

    price, book = ratios.get("Current Price"), ratios.get("Book Value")
    equity, reserves = sheet.get("Equity Capital"), sheet.get("Reserves")
    net_worth = equity + reserves if equity is not None and reserves is not None else None
    borrowings = sheet.get("Borrowings")
    debt_to_equity = borrowings / net_worth if borrowings is not None and net_worth else None
    return {
        "figures": figures,
        "sales_growth_3y_pct": sales.get("3 Years"),
        "sales_growth_5y_pct": sales.get("5 Years"),
        "sales_growth_ttm_pct": sales.get("TTM"),
        "profit_growth_3y_pct": profit.get("3 Years"),
        "profit_growth_5y_pct": profit.get("5 Years"),
        "profit_growth_ttm_pct": profit.get("TTM"),
        "roe_pct": ratios.get("ROE"),
        "roe_3y_avg_pct": roe_history.get("3 Years"),
        "roce_pct": ratios.get("ROCE"),
        "book_value": book,
        "price_to_book": _round(price / book) if price is not None and book else None,
        "dividend_yield_pct": ratios.get("Dividend Yield"),
        "borrowings_crore": borrowings,
        "net_worth_crore": net_worth,
        "debt_to_equity": _round(debt_to_equity),
        "balance_sheet_as_of": as_of,
        # The periods behind the field names, as values, so "3-year growth" can be checked.
        "growth_periods_years": [3, 5],
        "ttm_months": 12,
    }


@cache
def _industries() -> dict[str, str]:
    return load_universe()


def _valuation(
    ticker: str, price: float | None, weekly: dict | None, fresh: bool
) -> tuple[float | None, float | None, str | None]:
    """(P/E, market cap in rupees, date of the per-share figures used, if from the snapshot).

    A fresh weekly copy is used without asking Screener; otherwise Screener is read live,
    and an older weekly copy is the last resort.
    """
    if not fresh:
        live = _screener_ratios(ticker)
        crore = live["market_cap_crore"]
        if live["pe_ratio"] is not None or crore is not None or weekly is None:
            return live["pe_ratio"], crore * CRORE if crore is not None else None, None
    eps, shares = weekly.get("eps"), weekly.get("shares")
    pe_ratio = price / eps if price is not None and eps else None
    market_cap = price * shares if price is not None and shares else None
    return pe_ratio, market_cap, weekly["as_of"]


def _fundamentals_from_chart(ticker: str, weekly: dict | None, fresh: bool) -> dict:
    """The fundamentals tool's shape, from the chart service plus per-share figures."""
    chart = _chart(ticker)
    price, high = chart["price"], chart["high"]
    below_high = (high - price) / high * 100 if high and price is not None else None
    pe_ratio, market_cap, per_share_as_of = _valuation(ticker, price, weekly, fresh)
    return {
        "name": chart["name"],
        "sector": (weekly or {}).get("sector") or _industries().get(ticker),
        "current_price": price,
        "pe_ratio": _round(pe_ratio),
        "market_cap": market_cap,
        "market_cap_crore": _round(market_cap / CRORE) if market_cap is not None else None,
        "fifty_two_week_high": high,
        "fifty_two_week_low": chart["low"],
        "pct_below_52w_high": _round(below_high),
        "weeks_in_range": 52,
        "per_share_as_of": per_share_as_of,
    }


def _pct_change(new: float, old: float) -> float | None:
    return round((new / old - 1) * 100, 2) if old else None


def price_stats(closes: list[float]) -> dict:
    """Returns over 1, 6 and 12 months and annualised volatility from daily closes."""
    n = len(closes)
    last = closes[-1] if n else None
    daily = [b / a - 1 for a, b in zip(closes, closes[1:], strict=False) if a]
    vol = None
    if len(daily) >= 2:
        mean = sum(daily) / len(daily)
        var = sum((d - mean) ** 2 for d in daily) / (len(daily) - 1)
        vol = round(math.sqrt(var) * math.sqrt(TRADING_DAYS_PER_YEAR) * 100, 2)
    return {
        "return_1m_pct": _pct_change(last, closes[-1 - _ROWS_1M]) if n > _ROWS_1M else None,
        "return_6m_pct": _pct_change(last, closes[-1 - _ROWS_6M]) if n > _ROWS_6M else None,
        "return_1y_pct": _pct_change(last, closes[0]) if n >= 2 else None,
        "annualised_volatility_pct": vol,
        "period_months": [1, 6, 12],
        "trading_days": n,
    }


def parse_news_feed(xml_text: str) -> list[dict]:
    """Parse a Google News RSS feed into at most 8 items, newest first, indexed from 1."""
    root = ElementTree.fromstring(xml_text)
    items = []
    for item in root.iter("item"):
        publisher = (item.findtext("source") or "").strip()
        title = (item.findtext("title") or "").strip()
        if publisher and title.endswith(f" - {publisher}"):
            title = title[: -len(f" - {publisher}")]
        try:
            published = parsedate_to_datetime(item.findtext("pubDate") or "").date()
        except (TypeError, ValueError):
            continue
        url = (item.findtext("link") or "").strip()
        if not title or not url.startswith("https://"):
            continue
        items.append(
            {
                "title": title[:MAX_TITLE_CHARS],
                "publisher": publisher[:80],
                "published": published,
                "url": url,
            }
        )
    items.sort(key=lambda i: i["published"], reverse=True)
    return [
        {"index": n, **{**i, "published": i["published"].isoformat()}}
        for n, i in enumerate(items[:MAX_NEWS_ITEMS], start=1)
    ]
