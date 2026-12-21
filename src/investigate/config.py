"""Runtime settings, read from environment variables on every call."""

import os
from typing import Literal

from pydantic import BaseModel

_TRUE = {"1", "true", "yes"}


class Settings(BaseModel):
    """Every tunable value. Environment variable names are the field names upper-cased."""

    demo_mode: bool = False
    # Free OpenRouter router for local testing (tool calls 3/3 in a smoke test, 21 Dec 2026).
    # The deployed service sets LLM_MODEL to a paid model.
    llm_model: str = "openrouter/free"
    llm_provider: Literal["openrouter", "gemini"] = "openrouter"
    openrouter_api_key: str | None = None
    gemini_api_key: str | None = None
    max_turns: int = 6
    max_tokens_per_call: int = 1500
    llm_timeout_s: float = 30
    tool_timeout_s: float = 10
    run_timeout_s: float = 90
    runs_per_visitor_per_day: int = 5
    runs_per_day: int = 50
    max_concurrent_runs: int = 2
    openalgo_url: str = "http://openalgo:5000"
    openalgo_api_key: str = "dummy"
    cache_path: str = "/app/data/cache.json"

    def llm_api_key(self) -> str | None:
        """The API key for the chosen model provider."""
        return self.gemini_api_key if self.llm_provider == "gemini" else self.openrouter_api_key


def get_settings() -> Settings:
    """Build Settings from the current environment (read fresh on each call)."""
    values: dict[str, object] = {}
    for name in Settings.model_fields:
        raw = os.environ.get(name.upper())
        if raw is None or raw == "":
            continue
        values[name] = raw.strip().lower() in _TRUE if name == "demo_mode" else raw
    return Settings(**values)
