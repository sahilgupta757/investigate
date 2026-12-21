"""A thin chat client for OpenAI-compatible providers (OpenRouter, Google Gemini) with a
timeout, one retry and usage.

The agent depends only on the `LLM` protocol, so tests drive it with a scripted stand-in.
"""

import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import openai

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# Every provider here speaks the OpenAI chat format; only the address differs.
PROVIDER_URLS = {
    "openrouter": OPENROUTER_BASE_URL,
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
}
RETRY_WAIT_S = 1.0


@dataclass
class ToolCall:
    """One tool call requested by the model."""

    id: str
    name: str
    arguments: dict
    invalid_arguments: str | None = None  # raw text when the arguments were not a JSON object
    # Provider data to send back unchanged with this call, e.g. Gemini 3's thought signature.
    extra_content: dict | None = None


@dataclass
class LLMReply:
    """The parts of a chat completion the agent uses."""

    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float | None = None
    model: str = ""


class LLMError(Exception):
    """The model call failed after the allowed retry, or failed in a way not worth retrying."""

    def __init__(
        self, message: str, *, try_another_model: bool = False, status: int | None = None
    ) -> None:
        super().__init__(message)
        self.status = status  # the HTTP status the provider answered with, if any
        # True when the model was busy, over a limit, timed out or is gone, so a different
        # model may well answer. False for errors in our own request, which no model can fix.
        self.try_another_model = try_another_model


class LLM(Protocol):
    """Anything that can answer a chat request."""

    def chat(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        json_mode: bool = False,
        timeout_s: float = 30,
    ) -> LLMReply:
        """Send messages and return the model's reply."""
        ...


def _retryable(exc: Exception) -> bool:
    if isinstance(exc, openai.RateLimitError | openai.APITimeoutError | openai.APIConnectionError):
        return True
    return isinstance(exc, openai.APIStatusError) and exc.status_code >= 500


def _extra_content(raw: Any) -> dict | None:
    extra = getattr(raw, "model_extra", None)
    content = extra.get("extra_content") if isinstance(extra, dict) else None
    return content if isinstance(content, dict) else None


def _parse_tool_call(raw: Any) -> ToolCall:
    text = raw.function.arguments or ""
    extra = _extra_content(raw)
    try:
        args = json.loads(text) if text.strip() else {}
    except json.JSONDecodeError:
        args = None
    if not isinstance(args, dict):
        return ToolCall(
            id=raw.id,
            name=raw.function.name,
            arguments={},
            invalid_arguments=text,
            extra_content=extra,
        )
    return ToolCall(id=raw.id, name=raw.function.name, arguments=args, extra_content=extra)


class ChatLLM:
    """Chat client for one provider. One retry (after 1 s) on 429, 5xx, timeouts and connection
    errors."""

    def __init__(
        self,
        api_key: str,
        model: str,
        max_tokens: int = 1500,
        provider: str = "openrouter",
        *,
        retries: int = 1,
    ) -> None:
        if provider not in PROVIDER_URLS:
            raise ValueError(f"Unknown model provider: {provider}")
        self._client = openai.OpenAI(
            api_key=api_key, base_url=PROVIDER_URLS[provider], max_retries=0
        )
        self.provider = provider
        self.model = model
        self._max_tokens = max_tokens
        self._retries = retries

    def chat(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        json_mode: bool = False,
        timeout_s: float = 30,
    ) -> LLMReply:
        """Send one chat request; return the reply or raise LLMError."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self._max_tokens,
            "timeout": timeout_s,
        }
        if self.provider == "openrouter":
            kwargs["extra_body"] = {"usage": {"include": True}}  # asks OpenRouter for the cost
        if tools:
            kwargs["tools"] = tools
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        for attempt in range(self._retries + 1):
            try:
                response = self._client.chat.completions.create(**kwargs)
                break
            except openai.OpenAIError as exc:
                if attempt < self._retries and _retryable(exc):
                    time.sleep(RETRY_WAIT_S)
                    continue
                status = getattr(exc, "status_code", None)
                code = f" {status}" if status else ""
                raise LLMError(
                    f"Model call failed: {type(exc).__name__}{code}",
                    try_another_model=_retryable(exc) or status == 404,
                    status=status,
                ) from exc

        if not getattr(response, "choices", None):
            raise LLMError("Model returned no choices.", try_another_model=True)
        message = response.choices[0].message
        usage = response.usage
        extra = (getattr(usage, "model_extra", None) or {}) if usage else {}
        cost = extra.get("cost")
        return LLMReply(
            content=message.content,
            tool_calls=[_parse_tool_call(tc) for tc in (message.tool_calls or [])],
            tokens_in=int(getattr(usage, "prompt_tokens", 0) or 0),
            tokens_out=int(getattr(usage, "completion_tokens", 0) or 0),
            cost_usd=float(cost) if isinstance(cost, int | float) else None,
            model=str(getattr(response, "model", self.model)),
        )
