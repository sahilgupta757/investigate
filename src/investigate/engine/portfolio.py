import httpx

from investigate.connectors.openalgo import fetch_holdings
from investigate.models.holdings import PortfolioSnapshot
from investigate.storage.cache import load_snapshot, save_snapshot

# Failures that mean "broker data unavailable right now". pydantic's
# ValidationError and json.JSONDecodeError are both ValueError subclasses.
# Anything else is a bug and must propagate rather than hide behind stale cache.
_FETCH_ERRORS = (httpx.HTTPError, ValueError)
_CACHE_ERRORS = (OSError, ValueError)


def get_current_portfolio(
    openalgo_url: str, api_key: str, cache_path: str
) -> tuple[PortfolioSnapshot | None, bool]:
    """Fetch live holdings, falling back to the cached snapshot.

    Returns (snapshot, is_stale). (None, False) means no data at all.
    """
    try:
        snapshot = fetch_holdings(openalgo_url, api_key)
    except _FETCH_ERRORS:
        try:
            cached = load_snapshot(cache_path)
            return cached, cached is not None
        except _CACHE_ERRORS:
            return None, False

    try:
        save_snapshot(snapshot, cache_path)
    except OSError:
        pass  # Fresh data is still valid; only the fallback copy is missing.
    return snapshot, False
