from investigate.agent.fallback import FallbackLLM
from investigate.agent.llm import ChatLLM
from investigate.web.app import get_llm


def test_gemini_provider_gives_one_shared_fallback_chain(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    first = get_llm()
    assert isinstance(first, FallbackLLM)
    assert get_llm() is first  # one instance, so its per-model counts cover every request


def test_openrouter_provider_gives_a_single_model(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.setenv("LLM_MODEL", "google/gemini-3.1-flash-lite")
    llm = get_llm()
    assert isinstance(llm, ChatLLM) and llm.model == "google/gemini-3.1-flash-lite"


def test_no_key_no_model(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert get_llm() is None
