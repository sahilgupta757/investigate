"""Refresh the weekly financials snapshot for the Nifty 200 from Screener.in's public pages.

Run from the repo root (a GitHub Action runs it every week):

python scripts/refresh_financials.py            # all stocks, 3 seconds apart
python scripts/refresh_financials.py DIXON TCS  # just these

Stores per-share figures (earnings per share, share count) and the financials tool's data,
never prices. Stocks that fail this time keep their previous entry.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from investigate.agent.market_data import (  # noqa: E402
    DataUnavailable,
    UnknownTicker,
    financials_from_page,
    screener_page,
    top_ratios,
    utc_today,
)
from investigate.agent.snapshot import SNAPSHOT_PATH, load_universe, merge, per_share  # noqa: E402

RATE_LIMIT_PAUSE_S = 60


def read_one(ticker: str, sector: str) -> dict:
    """One stock's snapshot entry, waiting once and retrying if Screener says to slow down."""
    try:
        figures, page = screener_page(ticker)
    except DataUnavailable:
        time.sleep(RATE_LIMIT_PAUSE_S)
        figures, page = screener_page(ticker)
    ratios = top_ratios(page)
    eps, shares = per_share(
        ratios.get("Current Price"), ratios.get("Stock P/E"), ratios.get("Market Cap")
    )
    return {
        "sector": sector,
        "eps": eps,
        "shares": shares,
        "financials": financials_from_page(figures, page),
    }


def main() -> int:
    """Read every stock, merge with the previous snapshot and write it. Exit 1 if most failed."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tickers", nargs="*", help="only these symbols (default: Nifty 200)")
    parser.add_argument("--delay", type=float, default=3.0, help="seconds between stocks")
    args = parser.parse_args()

    universe = load_universe()
    tickers = args.tickers or list(universe)
    fresh: dict[str, dict] = {}
    failed: list[str] = []
    for n, ticker in enumerate(tickers, start=1):
        try:
            fresh[ticker] = read_one(ticker, universe.get(ticker, ""))
        except (DataUnavailable, UnknownTicker, OSError) as exc:
            failed.append(ticker)
            print(f"{n}/{len(tickers)} {ticker} failed: {type(exc).__name__}: {exc}", flush=True)
        if n < len(tickers):
            time.sleep(args.delay)

    print(f"read {len(fresh)} of {len(tickers)}; failed: {' '.join(failed) or 'none'}")
    if len(fresh) < len(tickers) / 2:
        print("most stocks failed; snapshot left unchanged")
        return 1
    old = json.loads(SNAPSHOT_PATH.read_text()) if SNAPSHOT_PATH.is_file() else {}
    snapshot = merge(old, fresh, utc_today())
    SNAPSHOT_PATH.write_text(json.dumps(snapshot, indent=1) + "\n")
    print(f"wrote {SNAPSHOT_PATH} with {len(snapshot['stocks'])} stocks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
