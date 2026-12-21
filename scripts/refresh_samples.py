"""Regenerate the saved sample data from live sources. Run from the repo root:

python scripts/refresh_samples.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from investigate.agent.market_data import SAMPLE_TICKERS, SAMPLES_DIR, MarketData  # noqa: E402

TOOLS = {
    "get_fundamentals": "fundamentals",
    "get_price_history": "price_history",
    "get_recent_news": "news",
    "get_financials": "financials",
}


def main() -> None:
    """Fetch every tool for every sample stock and write samples/<TICKER>.json."""
    md = MarketData(samples_dir=Path("/nonexistent"))  # never fall back to old samples
    SAMPLES_DIR.mkdir(exist_ok=True)
    for ticker in SAMPLE_TICKERS:
        payload: dict = {}
        for tool, method in TOOLS.items():
            if not hasattr(md, method):
                continue
            result = getattr(md, method)(ticker)
            payload["as_of"] = result.as_of.isoformat()
            payload[tool] = result.data
        (SAMPLES_DIR / f"{ticker}.json").write_text(json.dumps(payload, indent=2) + "\n")
        print(ticker, "ok", sorted(k for k in payload if k != "as_of"))


if __name__ == "__main__":
    main()
