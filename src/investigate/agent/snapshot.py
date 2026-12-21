"""Weekly copy of company financials for the Nifty 200, used when Screener refuses a server.

Financials change only when a company reports (about once a quarter), so a copy a few days
old loses nothing. Prices are never stored here: P/E and market cap are worked out from the
live price and the stored earnings per share and share count, in Python.
"""

import csv
import json
from datetime import date
from pathlib import Path

SNAPSHOT_DIR = Path(__file__).parent / "snapshots"
SNAPSHOT_PATH = SNAPSHOT_DIR / "financials.json"
UNIVERSE_PATH = SNAPSHOT_DIR / "nifty200.csv"
SNAPSHOT_FRESH_DAYS = 10  # refreshed weekly; a few days of slack for a failed run
CRORE = 1e7


def per_share(
    price: float | None, pe_ratio: float | None, market_cap_crore: float | None
) -> tuple[float | None, int | None]:
    """Earnings per share and share count implied by a price, its P/E and the market cap."""
    if not price:
        return None, None
    eps = round(price / pe_ratio, 2) if pe_ratio else None
    shares = round(market_cap_crore * CRORE / price) if market_cap_crore else None
    return eps, shares


def load_universe(path: Path = UNIVERSE_PATH) -> dict[str, str]:
    """The stocks the weekly copy covers: {NSE symbol: industry}, from NSE's index list."""
    with path.open(newline="") as f:
        return {row["Symbol"].strip(): row["Industry"].strip() for row in csv.DictReader(f)}


def merge(old: dict, fresh: dict[str, dict], today: date) -> dict:
    """New snapshot: this run's entries dated today, plus older entries this run could not read."""
    stocks = dict(old.get("stocks", {}))
    for ticker, entry in fresh.items():
        stocks[ticker] = {**entry, "as_of": today.isoformat()}
    return {"as_of": today.isoformat(), "stocks": dict(sorted(stocks.items()))}


class FinancialsSnapshot:
    """Read access to the weekly snapshot file; a missing file is an empty snapshot."""

    def __init__(self, path: Path = SNAPSHOT_PATH) -> None:
        self._stocks: dict[str, dict] = {}
        if path.is_file():
            self._stocks = json.loads(path.read_text()).get("stocks", {})

    def entry(self, ticker: str) -> dict | None:
        """The stored entry for one stock, or None."""
        return self._stocks.get(ticker)

    def age_days(self, ticker: str, today: date) -> int | None:
        """Days since this stock's entry was read, or None if there is no entry."""
        entry = self.entry(ticker)
        return None if entry is None else (today - date.fromisoformat(entry["as_of"])).days
