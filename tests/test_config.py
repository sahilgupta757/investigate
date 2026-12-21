import pytest
from pydantic import ValidationError

from investigate.config import get_settings


def test_defaults(monkeypatch):
    for k in ("DEMO_MODE", "LLM_MODEL", "RUNS_PER_DAY"):
        monkeypatch.delenv(k, raising=False)
    s = get_settings()
    assert (s.demo_mode, s.max_turns, s.runs_per_visitor_per_day, s.runs_per_day) == (
        False,
        6,
        5,
        50,
    )
    assert (s.max_concurrent_runs, s.run_timeout_s, s.max_tokens_per_call) == (2, 90, 1500)


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "True")
    monkeypatch.setenv("RUNS_PER_DAY", "7")
    monkeypatch.setenv("LLM_MODEL", "google/gemini-2.5-flash")
    s = get_settings()
    assert (s.demo_mode, s.runs_per_day, s.llm_model) == (True, 7, "google/gemini-2.5-flash")


def test_demo_mode_false_values(monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "0")
    assert get_settings().demo_mode is False


def test_provider_picks_its_own_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert get_settings().llm_api_key() == "or-key"
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    assert get_settings().llm_api_key() == "g-key"


def test_unknown_provider_is_refused(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "other")
    with pytest.raises(ValidationError):
        get_settings()
