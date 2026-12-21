import json
from datetime import date

from investigate.agent.snapshot import (
    SNAPSHOT_PATH,
    FinancialsSnapshot,
    load_universe,
    merge,
    per_share,
)


def test_per_share_from_price_pe_and_market_cap():
    eps, shares = per_share(price=12740.0, pe_ratio=50.1, market_cap_crore=77728.0)
    assert eps == 254.29
    assert shares == 61010989


def test_per_share_without_pe_or_cap():
    assert per_share(price=100.0, pe_ratio=None, market_cap_crore=None) == (None, None)
    assert per_share(price=None, pe_ratio=20.0, market_cap_crore=5.0) == (None, None)


def test_universe_has_symbol_and_industry():
    universe = load_universe()
    assert len(universe) == 200
    assert universe["DIXON"] == "Consumer Durables"


def test_merge_keeps_entries_that_failed_this_time():
    old = {"as_of": "2026-12-14", "stocks": {"TCS": {"as_of": "2026-12-14", "eps": 1.0}}}
    fresh = {"DIXON": {"eps": 2.0}}
    out = merge(old, fresh, date(2026, 12, 21))
    assert out["as_of"] == "2026-12-21"
    assert out["stocks"]["TCS"] == {"as_of": "2026-12-14", "eps": 1.0}
    assert out["stocks"]["DIXON"] == {"eps": 2.0, "as_of": "2026-12-21"}


def test_snapshot_lookup(tmp_path):
    path = tmp_path / "financials.json"
    entry = {"as_of": "2026-12-20", "sector": "Consumer Durables", "eps": 254.29}
    path.write_text(json.dumps({"as_of": "2026-12-20", "stocks": {"DIXON": entry}}))
    snap = FinancialsSnapshot(path)
    assert snap.entry("DIXON")["eps"] == 254.29
    assert snap.entry("TCS") is None
    assert snap.age_days("DIXON", date(2026, 12, 23)) == 3


def test_missing_snapshot_file_is_empty(tmp_path):
    assert FinancialsSnapshot(tmp_path / "nope.json").entry("DIXON") is None


def test_shipped_snapshot_names_its_periods():
    stocks = json.loads(SNAPSHOT_PATH.read_text())["stocks"]
    assert len(stocks) == 200
    for entry in stocks.values():
        assert entry["financials"]["growth_periods_years"] == [3, 5]
        assert entry["financials"]["ttm_months"] == 12
