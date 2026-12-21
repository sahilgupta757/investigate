"""FastAPI wrapper: the public research demo and the local portfolio dashboard."""

import os
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from investigate.agent.market_data import (
    SAMPLE_TICKERS,
    DataUnavailable,
    InvalidTicker,
    MarketData,
    UnknownTicker,
)
from investigate.config import get_settings
from investigate.engine.enrichment import build_facts_payload
from investigate.engine.portfolio import get_current_portfolio
from investigate.engine.prompts import generate_fast_pass
from investigate.engine.validator import HallucinationError

app = FastAPI(title="InvestiGate")
templates = Jinja2Templates(directory=os.path.join(os.path.dirname(__file__), "templates"))


@lru_cache(maxsize=1)
def get_market_data() -> MarketData:
    """One shared market-data instance, so its day cache is shared across requests."""
    return MarketData()


@app.get("/healthz")
def healthz() -> dict[str, str]:
    """Liveness check for the hosting platform."""
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    """Research page in demo mode; the portfolio dashboard otherwise."""
    settings = get_settings()
    if settings.demo_mode:
        return templates.TemplateResponse(
            request=request, name="research.html", context={"samples": SAMPLE_TICKERS}
        )

    snapshot, is_stale = get_current_portfolio(
        settings.openalgo_url, settings.openalgo_api_key, settings.cache_path
    )
    if snapshot is None:
        return templates.TemplateResponse(
            request=request, name="dashboard.html", context={"empty_state": True}
        )
    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "empty_state": False,
            "snapshot": snapshot,
            "is_stale": is_stale,
            "invested_value": snapshot.invested_value,
            "allocations": snapshot.allocations,
        },
    )


@app.get("/research", response_class=HTMLResponse)
def research_page(request: Request):
    """The research demo page (also reachable from the local dashboard)."""
    return templates.TemplateResponse(
        request=request, name="research.html", context={"samples": SAMPLE_TICKERS}
    )


@app.post("/api/fast-pass")
def fast_pass():
    """Portfolio fast pass from the local dashboard. Not available in demo mode."""
    settings = get_settings()
    if settings.demo_mode:
        raise HTTPException(status_code=404, detail="Not Found")
    if not settings.openrouter_api_key:
        raise HTTPException(status_code=500, detail="OPENROUTER_API_KEY is missing")

    snapshot, _ = get_current_portfolio(
        settings.openalgo_url, settings.openalgo_api_key, settings.cache_path
    )
    if snapshot is None:
        raise HTTPException(status_code=400, detail="No portfolio data available")

    facts = build_facts_payload(snapshot)
    try:
        review = generate_fast_pass(facts, settings.openrouter_api_key)
        return review.model_dump()
    except HallucinationError as e:
        raise HTTPException(status_code=500, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM Error: {e}") from e


@app.get("/api/data-check/{ticker}")
def data_check(ticker: str, data: Annotated[MarketData, Depends(get_market_data)]) -> dict:
    """Fundamentals for one stock, without any model call. Shows whether live data works."""
    try:
        return data.fundamentals(ticker).model_dump(mode="json")
    except InvalidTicker as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except UnknownTicker as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except DataUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
