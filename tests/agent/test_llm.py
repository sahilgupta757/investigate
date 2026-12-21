import httpx2
import openai
import pytest

from investigate.agent.llm import ChatLLM, LLMError


def _resp(mocker, content="hi", tool_calls=None, usage=(120, 30), cost=0.0004):
    r = mocker.MagicMock()
    msg = r.choices[0].message
    msg.content = content
    msg.tool_calls = tool_calls or []
    r.usage.prompt_tokens, r.usage.completion_tokens = usage
    r.usage.model_extra = {"cost": cost}
    r.model = "test/model"
    return r


def _tool_call(mocker, name, arguments, id_="call_1"):
    tc = mocker.MagicMock()
    tc.id = id_
    tc.function.name = name
    tc.function.arguments = arguments
    return tc


def _err(status):
    resp = httpx2.Response(status, request=httpx2.Request("POST", "https://openrouter.ai"))
    cls = openai.RateLimitError if status == 429 else openai.APIStatusError
    return cls("err", response=resp, body=None)


@pytest.fixture
def create(mocker):
    mocker.patch("time.sleep")
    return mocker.patch("openai.OpenAI").return_value.chat.completions.create


def llm():
    return ChatLLM(api_key="k", model="test/model")


def test_maps_reply(create, mocker):
    create.return_value = _resp(
        mocker,
        content=None,
        tool_calls=[_tool_call(mocker, "get_fundamentals", '{"ticker": "TCS"}')],
    )
    reply = llm().chat([{"role": "user", "content": "x"}])
    assert reply.tool_calls[0].name == "get_fundamentals"
    assert reply.tool_calls[0].arguments == {"ticker": "TCS"}
    assert reply.tool_calls[0].id == "call_1"
    assert (reply.tokens_in, reply.tokens_out, reply.cost_usd) == (120, 30, 0.0004)
    assert reply.content is None


def test_bad_tool_arguments_kept_as_text(create, mocker):
    create.return_value = _resp(
        mocker, tool_calls=[_tool_call(mocker, "get_fundamentals", '{"ticker": ')]
    )
    call = llm().chat([]).tool_calls[0]
    assert call.arguments == {}
    assert call.invalid_arguments == '{"ticker": '


def test_non_object_arguments_are_invalid(create, mocker):
    create.return_value = _resp(
        mocker, tool_calls=[_tool_call(mocker, "get_fundamentals", '"TCS"')]
    )
    assert llm().chat([]).tool_calls[0].invalid_arguments == '"TCS"'


def test_retries_once_on_rate_limit(create, mocker):
    create.side_effect = [_err(429), _resp(mocker)]
    assert llm().chat([]).content == "hi"
    assert create.call_count == 2


def test_retries_once_on_server_error(create, mocker):
    create.side_effect = [_err(502), _resp(mocker)]
    assert llm().chat([]).content == "hi"


def test_gives_up_after_second_failure(create):
    create.side_effect = [_err(429), _err(429)]
    with pytest.raises(LLMError):
        llm().chat([])
    assert create.call_count == 2


def test_client_error_not_retried(create):
    create.side_effect = [_err(400)]
    with pytest.raises(LLMError):
        llm().chat([])
    assert create.call_count == 1


def test_passes_limits(create, mocker):
    create.return_value = _resp(mocker)
    llm().chat([], timeout_s=12)
    kwargs = create.call_args.kwargs
    assert kwargs["max_tokens"] == 1500
    assert kwargs["timeout"] == 12
    assert kwargs["model"] == "test/model"
    assert "response_format" not in kwargs and "tools" not in kwargs

    llm().chat([], tools=[{"type": "function"}], json_mode=True)
    kwargs = create.call_args.kwargs
    assert kwargs["response_format"] == {"type": "json_object"}
    assert kwargs["tools"] == [{"type": "function"}]


def test_missing_cost_is_none(create, mocker):
    r = _resp(mocker)
    r.usage.model_extra = {}
    create.return_value = r
    assert llm().chat([]).cost_usd is None


def test_error_message_names_the_status_code(create):
    create.side_effect = [_err(403)]
    with pytest.raises(LLMError, match="APIStatusError 403"):
        llm().chat([])


def test_openrouter_is_the_default_provider(mocker):
    client = mocker.patch("openai.OpenAI")
    ChatLLM(api_key="k", model="m")
    assert client.call_args.kwargs["base_url"] == "https://openrouter.ai/api/v1"


def test_gemini_provider_uses_googles_endpoint_without_openrouter_extras(mocker):
    client = mocker.patch("openai.OpenAI")
    client.return_value.chat.completions.create.return_value = _resp(mocker)
    ChatLLM(api_key="k", model="gemini-3.5-flash-lite", provider="gemini").chat([])
    assert client.call_args.kwargs["base_url"] == (
        "https://generativelanguage.googleapis.com/v1beta/openai/"
    )
    assert "extra_body" not in client.return_value.chat.completions.create.call_args.kwargs


def test_unknown_provider_is_refused():
    with pytest.raises(ValueError, match="Unknown model provider"):
        ChatLLM(api_key="k", model="m", provider="other")


def test_keeps_the_providers_extra_content_on_a_tool_call(create, mocker):
    tc = _tool_call(mocker, "get_fundamentals", '{"ticker": "TCS"}')
    tc.model_extra = {"extra_content": {"google": {"thought_signature": "sig"}}}
    create.return_value = _resp(mocker, tool_calls=[tc])
    call = llm().chat([]).tool_calls[0]
    assert call.extra_content == {"google": {"thought_signature": "sig"}}


def test_busy_and_limit_errors_say_another_model_may_work(create):
    create.side_effect = [_err(503), _err(503)]
    with pytest.raises(LLMError) as busy:
        llm().chat([])
    assert busy.value.try_another_model is True
    assert busy.value.status == 503

    create.side_effect = [_err(400)]
    with pytest.raises(LLMError) as bad_request:
        llm().chat([])
    assert bad_request.value.try_another_model is False


def test_no_retry_when_retries_is_zero(create):
    create.side_effect = [_err(429)]
    with pytest.raises(LLMError):
        ChatLLM(api_key="k", model="m", retries=0).chat([])
    assert create.call_count == 1
