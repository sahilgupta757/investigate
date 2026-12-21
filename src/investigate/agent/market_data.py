"""Read-only market data for one NSE/BSE stock, with a day cache and saved-sample fallback.

Every derived value (crore conversion, distance from the 52-week high) is computed here in
Python so the model never does arithmetic.
"""

import json
import math
import re
import threading
from collections.abc import Callable
from datetime import UTC, date, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Literal

import httpx
import yfinance as yf
from defusedxml import ElementTree
from pydantic import BaseModel

SAMPLES_DIR = Path(__file__).parent / "samples"
SAMPLE_TICKERS: tuple[str, ...] = ("RELIANCE", "TCS", "HDFCBANK", "INFY", "ITC")

ToolName = Literal["get_fundamentals", "get_price_history", "get_recent_news"]

_TICKER_RE = re.compile(r"^[A-Z0-9&-]{1,15}$")
_SUFFIX_RE = re.compile(r"\.(NS|BO)$")

_COMPANY_SUFFIX_RE = re.compile(r"\s+(Limited|Ltd\.?)$", re.IGNORECASE)
NEWS_FEED_URL = "https://news.google.com/rss/search"
MAX_NEWS_ITEMS = 8
MAX_TITLE_CHARS = 200
HTTP_TIMEOUT_S = 10
CANARY_SYMBOL = "RELIANCE.NS"  # a stock Yahoo always prices, to tell "unknown" from "silent"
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
    source: Literal["live", "saved"]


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
        self, samples_dir: Path = SAMPLES_DIR, today: Callable[[], date] = utc_today
    ) -> None:
        self._samples_dir = samples_dir
        self._today = today
        self._cache: dict[tuple[str, str, date], ToolResult] = {}
        self._lock = threading.Lock()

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

    # ---- plumbing -----------------------------------------------------------------

    def _get(self, tool: ToolName, ticker: str, fetch: Callable[[str], dict]) -> ToolResult:
        ticker = normalize_ticker(ticker)
        key = (tool, ticker, self._today())
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        try:
            data = fetch(ticker)
        except UnknownTicker:
            saved = self._saved(tool, ticker)
            if saved is None:
                raise
            return saved
        except Exception as exc:  # Yahoo/network failures of any kind, DataUnavailable included
            saved = self._saved(tool, ticker)
            if saved is None:
                raise DataUnavailable(_unavailable_message(ticker, exc)) from exc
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

    def _info(self, ticker: str) -> dict:
        """Yahoo quote info, NSE first then BSE. Raises UnknownTicker if neither has a price."""
        for suffix in (".NS", ".BO"):
            info = yf.Ticker(f"{ticker}{suffix}").info or {}
            if _num(info.get("currentPrice")) is not None:
                return info
        # Yahoo answers some cloud servers with nothing at all. Only call a stock unknown
        # when Yahoo still prices a stock we know exists.
        canary = yf.Ticker(CANARY_SYMBOL).info or {}
        if _num(canary.get("currentPrice")) is None:
            raise DataUnavailable("the live data source returned nothing for any stock")
        raise UnknownTicker(f"No NSE or BSE stock found for {ticker}.")

    def _live_fundamentals(self, ticker: str) -> dict:
        info = self._info(ticker)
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
            # Empty for both exchanges: unknown stock, or Yahoo is not answering this server.
            raise UnknownTicker(f"No price history found for {ticker}.")
        return price_stats(closes)

    def _live_news(self, ticker: str) -> dict:
        name = self.fundamentals(ticker).data.get("name") or ticker
        name = _COMPANY_SUFFIX_RE.sub("", name).strip()
        params = {"q": f'"{name}" share', "hl": "en-IN", "gl": "IN", "ceid": "IN:en"}
        response = httpx.get(NEWS_FEED_URL, params=params, timeout=HTTP_TIMEOUT_S)
        response.raise_for_status()
        return {"items": parse_news_feed(response.text)}


def _unavailable_message(ticker: str, exc: Exception) -> str:
    saved = ", ".join(SAMPLE_TICKERS)
    return (
        f"Live data for {ticker} is unavailable from the server right now "
        f"({type(exc).__name__}). Try one of the saved stocks: {saved}."
    )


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
