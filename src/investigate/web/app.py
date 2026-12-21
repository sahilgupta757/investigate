"""FastAPI wrapper: the public research demo and the local portfolio dashboard."""

import os
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from starlette.background import BackgroundTask

from investigate.agent.fallback import FallbackLLM, gemini_free_chain
from investigate.agent.limits import LimitExceeded, RunLimiter
from investigate.agent.llm import LLM, ChatLLM
from investigate.agent.market_data import (
    SAMPLE_TICKERS,
    DataUnavailable,
    InvalidTicker,
    MarketData,
    UnknownTicker,
    normalize_ticker,
)
from investigate.agent.prompts import QUESTIONS
from investigate.agent.state import RunBudget
from investigate.config import get_settings
from investigate.engine.enrichment import build_facts_payload
from investigate.engine.portfolio import get_current_portfolio
from investigate.engine.prompts import generate_fast_pass
from investigate.engine.validator import HallucinationError
from investigate.web.research import ResearchRequest, research_stream, visitor_id

__all__ = ["app", "research_stream", "visitor_id"]

app = FastAPI(title="InvestiGate")
templates = Jinja2Templates(directory=os.path.join(os.path.dirname(__file__), "templates"))


@lru_cache(maxsize=1)
def get_market_data() -> MarketData:
    """One shared market-data instance, so its day cache is shared across requests."""
    return MarketData()


@lru_cache(maxsize=4)
def _llm_for(provider: str, api_key: str, model: str, max_tokens: int) -> ChatLLM:
    return ChatLLM(api_key, model, max_tokens, provider)


@lru_cache(maxsize=2)
def _gemini_chain(api_key: str, max_tokens: int) -> FallbackLLM:
    return gemini_free_chain(api_key, max_tokens)


def get_llm() -> LLM | None:
    """The configured model client, or None when the provider's API key is not set.

    Gemini gets the free-model fallback chain (LLM_MODEL is not used); OpenRouter gets the
    single model LLM_MODEL names.
    """
    s = get_settings()
    key = s.llm_api_key()
    if not key:
        return None
    if s.llm_provider == "gemini":
        return _gemini_chain(key, s.max_tokens_per_call)
    return _llm_for(s.llm_provider, key, s.llm_model, s.max_tokens_per_call)


@lru_cache(maxsize=1)
def get_limiter() -> RunLimiter:
    """One shared limiter for this process, sized from settings at first use."""
    s = get_settings()
    return RunLimiter(s.runs_per_visitor_per_day, s.runs_per_day, s.max_concurrent_runs)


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
            request=request,
            name="research.html",
            context={"samples": SAMPLE_TICKERS, "questions": QUESTIONS},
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
        request=request,
        name="research.html",
        context={"samples": SAMPLE_TICKERS, "questions": QUESTIONS},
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
    """Fundamentals for one stock, without any model call. Shows whether live data works.

    Local only: in the public demo it would let anyone make the server fetch any symbol.
    """
    if get_settings().demo_mode:
        raise HTTPException(status_code=404)
    try:
        return data.fundamentals(ticker).model_dump(mode="json")
    except InvalidTicker as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except UnknownTicker as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except DataUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e)) from e


@app.post("/api/research")
async def research(
    body: ResearchRequest,
    request: Request,
    data: Annotated[MarketData, Depends(get_market_data)],
    limiter: Annotated[RunLimiter, Depends(get_limiter)],
    llm: Annotated[LLM | None, Depends(get_llm)],
) -> StreamingResponse:
    """Run the research agent for one stock and stream its trace, then the report."""
    try:
        ticker = normalize_ticker(body.ticker)
    except InvalidTicker as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    if llm is None:
        raise HTTPException(status_code=503, detail="The demo is not configured with a model key.")
    try:
        slot = limiter.try_start(visitor_id(request))
    except LimitExceeded as e:
        raise HTTPException(
            status_code=429,
            detail={"reason": e.reason, "retry_after_s": e.retry_after_s},
            headers={"Retry-After": str(e.retry_after_s)},
        ) from e
    try:
        # Resolve the stock before any model call, so a bad ticker costs nothing.
        await run_in_threadpool(data.fundamentals, ticker)
    except UnknownTicker as e:
        slot.refund()
        raise HTTPException(status_code=404, detail=str(e)) from e
    except DataUnavailable as e:
        slot.refund()
        raise HTTPException(status_code=503, detail=str(e)) from e
    except Exception:
        slot.refund()
        raise

    s = get_settings()
    budget = RunBudget(s.max_turns, s.llm_timeout_s, s.tool_timeout_s, s.run_timeout_s)
    events = research_stream(ticker, body.question, llm, data, budget, slot)

    async def stream():
        try:
            while True:
                chunk = await run_in_threadpool(next, events, None)
                if chunk is None:
                    break
                yield chunk
        finally:
            # On disconnect the in-flight step finishes in its thread; no further step starts.
            try:
                events.close()
            except ValueError:  # still running in a worker thread; it is closed when freed
                pass

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        # Also frees the slot if the client vanished before the stream started.
        background=BackgroundTask(slot.release),
    )
