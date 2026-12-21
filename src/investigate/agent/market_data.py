"""Read-only market data for one NSE/BSE stock, with a day cache and saved-sample fallback.

Every derived value (crore conversion, distance from the 52-week high) is computed here in
Python so the model never does arithmetic.
"""

import json
import re
import threading
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

import yfinance as yf
from pydantic import BaseModel

SAMPLES_DIR = Path(__file__).parent / "samples"
SAMPLE_TICKERS: tuple[str, ...] = ("RELIANCE", "TCS", "HDFCBANK", "INFY", "ITC")

ToolName = Literal["get_fundamentals", "get_price_history", "get_recent_news"]

_TICKER_RE = re.compile(r"^[A-Z0-9&-]{1,15}$")
_SUFFIX_RE = re.compile(r"\.(NS|BO)$")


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
        except Exception as exc:  # Yahoo/network failures of any kind
            saved = self._saved(tool, ticker)
            if saved is None:
                raise DataUnavailable(
                    f"Live data for {ticker} is unavailable right now ({type(exc).__name__})."
                ) from exc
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
