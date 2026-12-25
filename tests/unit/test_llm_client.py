"""Unit tests for llm_client's usage/cost tracking and backend selection.
`litellm` itself is faked out via sys.modules, and the Claude Code CLI
backend (`claude_cli_client.complete_via_claude_cli` — see
test_claude_cli_client.py for its own tests) is monkeypatched at the
dispatch boundary, so these run with no network access, no real API key,
and no `claude` binary required.
"""

from __future__ import annotations

import sys
import types

import pytest

from ye_olde.common import llm_client


class _FakeUsage:
    def __init__(self, prompt_tokens: int, completion_tokens: int):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens


class _FakeResponse:
    def __init__(self, content: str, prompt_tokens: int, completion_tokens: int, finish_reason: str | None = "stop"):
        self.usage = _FakeUsage(prompt_tokens, completion_tokens)
        self.choices = [{"message": {"content": content}, "finish_reason": finish_reason}]

    def __getitem__(self, key):
        return getattr(self, key)


@pytest.fixture(autouse=True)
def _reset_usage():
    llm_client.reset_usage()
    yield
    llm_client.reset_usage()


def test_call_llm_json_tracks_usage_and_cost(monkeypatch):
    response = _FakeResponse('["a", "b"]', prompt_tokens=100, completion_tokens=20)
    fake_litellm = types.SimpleNamespace(
        completion=lambda **kwargs: response,
        completion_cost=lambda completion_response: 0.0042,
    )
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    result = llm_client.call_llm_json("prompt", model="test-model")
    assert result == ["a", "b"]

    usage = llm_client.get_usage_summary()
    assert usage == {"calls": 1, "prompt_tokens": 100, "completion_tokens": 20, "cost_usd": pytest.approx(0.0042)}


def test_usage_accumulates_across_calls(monkeypatch):
    fake_litellm = types.SimpleNamespace(
        completion=lambda **kwargs: _FakeResponse("[]", prompt_tokens=10, completion_tokens=1),
        completion_cost=lambda completion_response: 0.001,
    )
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    llm_client.call_llm_json("p1", model="test-model")
    llm_client.call_llm_json("p2", model="test-model")

    usage = llm_client.get_usage_summary()
    assert usage["calls"] == 2
    assert usage["prompt_tokens"] == 20
    assert usage["cost_usd"] == pytest.approx(0.002)


def test_unpriced_model_still_tracks_tokens_with_zero_cost(monkeypatch):
    def raise_unknown_pricing(completion_response):
        raise Exception("unknown model pricing")

    fake_litellm = types.SimpleNamespace(
        completion=lambda **kwargs: _FakeResponse("[]", prompt_tokens=5, completion_tokens=2),
        completion_cost=raise_unknown_pricing,
    )
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    llm_client.call_llm_json("p", model="test-model")

    usage = llm_client.get_usage_summary()
    assert usage["prompt_tokens"] == 5
    assert usage["cost_usd"] == 0.0


def test_call_llm_json_tolerates_literal_control_characters_without_a_repair_call(monkeypatch):
    """Regression test: a real local-model (Qwen3.5) run embedded a literal
    newline inside a JSON string (source verse text reproduced verbatim
    instead of escaped as \\n) — a genuine JSON-spec violation that
    Python's strict json.loads rejects, but the data itself is fully
    recoverable, so this must resolve in the *same* call rather than
    wasting a slow/billable repair round-trip on content that wasn't
    actually a formatting mistake needing the model's help.
    """
    calls = []
    raw_with_literal_newline = '["line one\nstill same unit", "second unit"]'

    def fake_completion(**kwargs):
        calls.append(1)
        return _FakeResponse(raw_with_literal_newline, prompt_tokens=5, completion_tokens=5)

    fake_litellm = types.SimpleNamespace(completion=fake_completion, completion_cost=lambda **k: 0.0)
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    result = llm_client.call_llm_json("p", model="test-model")
    assert result == ["line one\nstill same unit", "second unit"]
    assert len(calls) == 1  # no repair call needed


def test_call_llm_json_tolerates_trailing_extra_data_without_a_repair_call(monkeypatch):
    """Regression test: a real local-model (Qwen3.5) run produced a
    complete, valid JSON array, then kept going and appended trailing
    content anyway (observed: on a second line) despite being told to
    reply with only JSON. Python's json.loads demands the *whole* string
    be one value and rejects this as "Extra data" — but the first value is
    still perfectly good, so this resolves in the same call rather than
    spending a repair round-trip re-asking for what was already there.
    """
    calls = []

    def fake_completion(**kwargs):
        calls.append(1)
        return _FakeResponse('["a", "b"]\nHope that helps!', prompt_tokens=5, completion_tokens=5)

    fake_litellm = types.SimpleNamespace(completion=fake_completion, completion_cost=lambda **k: 0.0)
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    result = llm_client.call_llm_json("p", model="test-model")
    assert result == ["a", "b"]
    assert len(calls) == 1  # no repair call needed


def test_call_llm_json_rescues_truncation_even_when_finish_reason_says_stop(monkeypatch):
    """Regression test: a real local-model (Qwen3.5) run returned content
    that was clearly cut off mid-array (a JSON parse failure right at the
    end of the string) while the API still reported finish_reason="stop",
    not "length" — so the finish_reason check alone missed it, and the
    content went to the generic "fix your JSON" repair prompt instead of
    the no-thinking truncation rescue, which is what a genuinely cut-off
    answer actually needs (asking the same model to "fix" content that
    isn't there yet doesn't help). The position-based check must catch
    this even though finish_reason didn't flag it.
    """
    from ye_olde.config import Settings

    monkeypatch.setattr(
        llm_client,
        "get_settings",
        lambda: Settings(litellm_no_thinking_extra_body='{"chat_template_kwargs": {"enable_thinking": false}}'),
    )
    calls = []

    def fake_completion(extra_body, **kwargs):
        calls.append(extra_body)
        if len(calls) == 1:
            # cut off mid-array, but finish_reason under-reports it
            return _FakeResponse('["one", "two much longer unit here", "thr', prompt_tokens=5, completion_tokens=200)
        return _FakeResponse('["complete", "array"]', prompt_tokens=5, completion_tokens=3, finish_reason="stop")

    fake_litellm = types.SimpleNamespace(completion=fake_completion, completion_cost=lambda **k: 0.0)
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    result = llm_client.call_llm_json("p", model="test-model")
    assert result == ["complete", "array"]
    assert len(calls) == 2  # rescued directly; the generic repair prompt was never sent
    assert calls[1] == {"chat_template_kwargs": {"enable_thinking": False}}


def test_bad_json_triggers_exactly_one_repair_call(monkeypatch):
    calls = []

    def fake_completion(**kwargs):
        calls.append(kwargs["messages"])
        return _FakeResponse("not json", prompt_tokens=7, completion_tokens=3)

    fake_litellm = types.SimpleNamespace(completion=fake_completion, completion_cost=lambda **k: 0.0001)
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    with pytest.raises(ValueError):
        llm_client.call_llm_json("p", model="test-model")

    # exactly 2 calls total: the original + one repair attempt, not recursive
    assert len(calls) == 2
    usage = llm_client.get_usage_summary()
    assert usage["calls"] == 2
    assert usage["cost_usd"] == pytest.approx(0.0002)


def test_repair_call_recovers_from_bad_first_reply(monkeypatch):
    responses = iter(["not json at all", '["fixed", "output"]'])

    fake_litellm = types.SimpleNamespace(
        completion=lambda **kwargs: _FakeResponse(next(responses), prompt_tokens=1, completion_tokens=1),
        completion_cost=lambda **k: 0.0,
    )
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    result = llm_client.call_llm_json("p", model="test-model")
    assert result == ["fixed", "output"]
    assert llm_client.get_usage_summary()["calls"] == 2


def test_repair_call_itself_empty_gets_no_thinking_rescue_not_a_confusing_parse_error(monkeypatch):
    """Regression test: a real local-model run hit this exactly. The
    initial call returned genuinely malformed (non-empty, non-truncated)
    JSON, triggering the repair path — but the repair call itself came
    back completely empty (its conversation is longer than the original:
    original prompt + bad output + fix-it instruction, so it's at least as
    likely to hit the same token-budget wall). Before the fix, this
    surfaced as a bare, confusing JSONDecodeError instead of using the
    no-thinking rescue that exists for exactly this condition.
    """
    from ye_olde.config import Settings

    monkeypatch.setattr(
        llm_client,
        "get_settings",
        lambda: Settings(litellm_no_thinking_extra_body='{"chat_template_kwargs": {"enable_thinking": false}}'),
    )
    responses = iter(
        [
            _FakeResponse("not json at all", prompt_tokens=1, completion_tokens=1, finish_reason="stop"),
            _FakeResponse("", prompt_tokens=1, completion_tokens=0, finish_reason="stop"),  # repair call: empty
            _FakeResponse('["rescued"]', prompt_tokens=1, completion_tokens=2, finish_reason="stop"),
        ]
    )

    fake_litellm = types.SimpleNamespace(
        completion=lambda **kwargs: next(responses),
        completion_cost=lambda **k: 0.0,
    )
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    result = llm_client.call_llm_json("p", model="test-model")
    assert result == ["rescued"]
    assert llm_client.get_usage_summary()["calls"] == 3


def test_empty_content_retries_with_no_thinking_fallback(monkeypatch):
    from ye_olde.config import Settings

    monkeypatch.setattr(
        llm_client,
        "get_settings",
        lambda: Settings(litellm_no_thinking_extra_body='{"chat_template_kwargs": {"enable_thinking": false}}'),
    )
    bodies_seen = []

    def fake_completion(extra_body, **kwargs):
        bodies_seen.append(extra_body)
        if len(bodies_seen) == 1:
            return _FakeResponse("", prompt_tokens=5, completion_tokens=0, finish_reason="stop")
        return _FakeResponse('["ok"]', prompt_tokens=5, completion_tokens=2, finish_reason="stop")

    fake_litellm = types.SimpleNamespace(completion=fake_completion, completion_cost=lambda **k: 0.0)
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    result = llm_client.call_llm_json("p", model="test-model")
    assert result == ["ok"]
    assert len(bodies_seen) == 2
    assert bodies_seen[1] == {"chat_template_kwargs": {"enable_thinking": False}}


def test_empty_content_raises_when_no_fallback_configured(monkeypatch):
    from ye_olde.common.errors import LLMEmptyResponseError
    from ye_olde.config import Settings

    monkeypatch.setattr(llm_client, "get_settings", lambda: Settings())
    fake_litellm = types.SimpleNamespace(
        completion=lambda **k: _FakeResponse("", prompt_tokens=5, completion_tokens=0, finish_reason="stop"),
        completion_cost=lambda **k: 0.0,
    )
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    with pytest.raises(LLMEmptyResponseError):
        llm_client.call_llm_json("p", model="test-model")


def test_truncated_content_retries_with_no_thinking_fallback(monkeypatch):
    """A non-empty but finish_reason='length' response (a reasoning trace
    that ran the context out before finishing, not just before starting)
    must trigger the same no-thinking rescue as a fully empty response —
    confirmed against a real local model run where re-asking without this
    fallback just truncated again in a different place.
    """
    from ye_olde.config import Settings

    monkeypatch.setattr(
        llm_client,
        "get_settings",
        lambda: Settings(litellm_no_thinking_extra_body='{"chat_template_kwargs": {"enable_thinking": false}}'),
    )
    calls = []

    def fake_completion(extra_body, **kwargs):
        calls.append(extra_body)
        if len(calls) == 1:
            return _FakeResponse('["truncated', prompt_tokens=5, completion_tokens=100, finish_reason="length")
        return _FakeResponse('["complete"]', prompt_tokens=5, completion_tokens=3, finish_reason="stop")

    fake_litellm = types.SimpleNamespace(completion=fake_completion, completion_cost=lambda **k: 0.0)
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    result = llm_client.call_llm_json("p", model="test-model")
    assert result == ["complete"]
    assert len(calls) == 2  # the repair-JSON path was never reached; truncation is caught first


def test_truncated_content_raises_when_fallback_also_truncated(monkeypatch):
    from ye_olde.common.errors import LLMEmptyResponseError
    from ye_olde.config import Settings

    monkeypatch.setattr(
        llm_client,
        "get_settings",
        lambda: Settings(litellm_no_thinking_extra_body='{"chat_template_kwargs": {"enable_thinking": false}}'),
    )
    fake_litellm = types.SimpleNamespace(
        completion=lambda **k: _FakeResponse(
            '["still truncated', prompt_tokens=5, completion_tokens=100, finish_reason="length"
        ),
        completion_cost=lambda **k: 0.0,
    )
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    with pytest.raises(LLMEmptyResponseError):
        llm_client.call_llm_json("p", model="test-model")


def test_truncated_content_raises_when_no_fallback_configured(monkeypatch):
    from ye_olde.common.errors import LLMEmptyResponseError
    from ye_olde.config import Settings

    monkeypatch.setattr(llm_client, "get_settings", lambda: Settings())
    fake_litellm = types.SimpleNamespace(
        completion=lambda **k: _FakeResponse(
            '["truncated', prompt_tokens=5, completion_tokens=100, finish_reason="length"
        ),
        completion_cost=lambda **k: 0.0,
    )
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    with pytest.raises(LLMEmptyResponseError):
        llm_client.call_llm_json("p", model="test-model")


def test_is_local_model_true_for_known_local_providers(monkeypatch):
    from ye_olde.common import llm_client as lc
    from ye_olde.config import Settings

    monkeypatch.setattr(lc, "get_settings", lambda: Settings())
    for model in ["ollama/llama3", "ollama_chat/llama3", "vllm/mistral", "lm_studio/model", "llamafile/model"]:
        assert lc.is_local_model(model) is True, model


def test_is_local_model_false_for_hosted_api(monkeypatch):
    from ye_olde.common import llm_client as lc
    from ye_olde.config import Settings

    monkeypatch.setattr(lc, "get_settings", lambda: Settings(litellm_model="anthropic/claude-sonnet-5"))
    assert lc.is_local_model() is False
    assert lc.is_local_model("openai/gpt-4") is False


def test_is_local_model_false_for_hosted_api_behind_a_custom_base_url(monkeypatch):
    """A custom LITELLM_API_BASE doesn't by itself mean local — e.g. a
    corporate proxy or gateway in front of a paid hosted API.
    """
    from ye_olde.common import llm_client as lc
    from ye_olde.config import Settings

    monkeypatch.setattr(
        lc,
        "get_settings",
        lambda: Settings(litellm_model="anthropic/claude-sonnet-5", litellm_api_base="https://proxy.example.com"),
    )
    assert lc.is_local_model() is False


def test_is_local_model_false_for_unresolvable_model(monkeypatch):
    from ye_olde.common import llm_client as lc
    from ye_olde.config import Settings

    monkeypatch.setattr(lc, "get_settings", lambda: Settings(litellm_model=""))
    assert lc.is_local_model() is False


def test_is_local_model_true_for_llama_cpp_openai_compatible_setup(monkeypatch):
    """llama-server (README's documented local setup) is OpenAI-compatible,
    so its recommended LITELLM_MODEL=openai/<any-name> resolves to provider
    "openai" — indistinguishable from the real hosted API by provider name
    alone. The loopback api_base is what makes this correctly local.
    """
    from ye_olde.common import llm_client as lc
    from ye_olde.config import Settings

    monkeypatch.setattr(
        lc,
        "get_settings",
        lambda: Settings(litellm_model="openai/local-qwen", litellm_api_base="http://localhost:8080/v1"),
    )
    assert lc.is_local_model() is True


def test_is_local_model_true_for_loopback_ip_and_private_network_base_url(monkeypatch):
    from ye_olde.common import llm_client as lc
    from ye_olde.config import Settings

    monkeypatch.setattr(
        lc,
        "get_settings",
        lambda: Settings(litellm_model="openai/x", litellm_api_base="http://127.0.0.1:8080/v1"),
    )
    assert lc.is_local_model() is True

    monkeypatch.setattr(
        lc,
        "get_settings",
        lambda: Settings(litellm_model="openai/x", litellm_api_base="http://192.168.1.50:8080/v1"),
    )
    assert lc.is_local_model() is True


def test_resolve_api_key_uses_litellm_api_key_when_bedrock_token_unset():
    from ye_olde.common import llm_client as lc
    from ye_olde.config import Settings

    settings = Settings(
        litellm_model="bedrock_mantle/openai.gpt-6-sol", litellm_api_key="claude-key", aws_bearer_token_bedrock=""
    )
    assert lc._resolve_api_key("bedrock_mantle/openai.gpt-6-sol", settings) == "claude-key"


def test_resolve_api_key_uses_bedrock_token_for_bedrock_mantle_provider():
    from ye_olde.common import llm_client as lc
    from ye_olde.config import Settings

    settings = Settings(
        litellm_model="bedrock_mantle/openai.gpt-6-sol",
        litellm_api_key="claude-key",
        aws_bearer_token_bedrock="bedrock-token",
    )
    assert lc._resolve_api_key("bedrock_mantle/openai.gpt-6-sol", settings) == "bedrock-token"


def test_resolve_api_key_uses_litellm_api_key_for_non_bedrock_provider():
    from ye_olde.common import llm_client as lc
    from ye_olde.config import Settings

    settings = Settings(
        litellm_model="anthropic/claude-sonnet-5",
        litellm_api_key="claude-key",
        aws_bearer_token_bedrock="bedrock-token",
    )
    assert lc._resolve_api_key("anthropic/claude-sonnet-5", settings) == "claude-key"


def test_resolve_api_key_falls_back_to_litellm_api_key_for_unresolvable_model():
    from ye_olde.common import llm_client as lc
    from ye_olde.config import Settings

    settings = Settings(litellm_api_key="claude-key", aws_bearer_token_bedrock="bedrock-token")
    assert lc._resolve_api_key("", settings) == "claude-key"


def test_resolve_api_key_uses_litellm_api_key_when_gemini_key_unset():
    from ye_olde.common import llm_client as lc
    from ye_olde.config import Settings

    settings = Settings(litellm_model="gemini/gemini-3.8-flash", litellm_api_key="claude-key", gemini_api_key="")
    assert lc._resolve_api_key("gemini/gemini-3.8-flash", settings) == "claude-key"


def test_resolve_api_key_uses_gemini_key_for_gemini_provider():
    from ye_olde.common import llm_client as lc
    from ye_olde.config import Settings

    settings = Settings(
        litellm_model="gemini/gemini-3.8-flash", litellm_api_key="claude-key", gemini_api_key="gemini-key"
    )
    assert lc._resolve_api_key("gemini/gemini-3.8-flash", settings) == "gemini-key"


def test_resolve_api_key_uses_litellm_api_key_for_non_gemini_provider_when_gemini_key_set():
    from ye_olde.common import llm_client as lc
    from ye_olde.config import Settings

    settings = Settings(
        litellm_model="anthropic/claude-sonnet-5", litellm_api_key="claude-key", gemini_api_key="gemini-key"
    )
    assert lc._resolve_api_key("anthropic/claude-sonnet-5", settings) == "claude-key"


def test_resolve_api_key_keeps_bedrock_and_gemini_credentials_independent():
    from ye_olde.common import llm_client as lc
    from ye_olde.config import Settings

    settings = Settings(
        litellm_api_key="claude-key",
        aws_bearer_token_bedrock="bedrock-token",
        gemini_api_key="gemini-key",
    )
    assert lc._resolve_api_key("bedrock_mantle/openai.gpt-6-sol", settings) == "bedrock-token"
    assert lc._resolve_api_key("gemini/gemini-3.8-flash", settings) == "gemini-key"
    assert lc._resolve_api_key("anthropic/claude-sonnet-5", settings) == "claude-key"


# --- Claude Code CLI backend (`LITELLM_MODEL=claude_code_cli/<alias>`) ---


def test_is_claude_cli_model_true_only_for_the_prefix():
    assert llm_client._is_claude_cli_model("claude_code_cli/sonnet") is True
    assert llm_client._is_claude_cli_model("claude_code_cli/") is True
    assert llm_client._is_claude_cli_model("anthropic/claude-sonnet-5") is False
    assert llm_client._is_claude_cli_model("") is False


def test_render_cli_messages_single_user_message_has_no_system():
    system_text, prompt_text = llm_client._render_cli_messages([{"role": "user", "content": "clean this"}])
    assert system_text is None
    assert prompt_text == "clean this"


def test_render_cli_messages_splits_leading_system_message():
    system_text, prompt_text = llm_client._render_cli_messages(
        [{"role": "system", "content": "you are a cleaner"}, {"role": "user", "content": "clean this"}]
    )
    assert system_text == "you are a cleaner"
    assert prompt_text == "clean this"


def test_render_cli_messages_flattens_repair_turns_into_one_prompt():
    # Shape call_llm_json's repair path builds: system, user, assistant (bad
    # reply), user (fix-it request) -- claude -p is stateless per call, so
    # everything after the system message collapses into one prompt string.
    system_text, prompt_text = llm_client._render_cli_messages(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "original prompt"},
            {"role": "assistant", "content": "not json"},
            {"role": "user", "content": "that was not valid JSON, fix it"},
        ]
    )
    assert system_text == "sys"
    assert "original prompt" in prompt_text
    assert "Your previous reply:\nnot json" in prompt_text
    assert "that was not valid JSON, fix it" in prompt_text


def test_call_llm_json_dispatches_to_claude_cli_client_and_tracks_its_usage(monkeypatch):
    """`_complete` routes a `claude_code_cli/...` model to
    `claude_cli_client.complete_via_claude_cli` (tested on its own in
    test_claude_cli_client.py) rather than litellm — this only checks the
    dispatch: the right arguments reach it, and its `ClaudeCliCompletion`
    result feeds the same `_usage` accumulator the litellm path uses.
    """
    from ye_olde.common.claude_cli_client import ClaudeCliCompletion
    from ye_olde.config import Settings

    captured = {}

    def fake_complete(prompt, *, system=None, model="sonnet", effort=None, timeout=6000.0):
        captured.update(prompt=prompt, system=system, model=model, effort=effort)
        return ClaudeCliCompletion(
            content='["a", "b"]', finish_reason=None, prompt_tokens=112, completion_tokens=8, cost_usd=0.05
        )

    monkeypatch.setattr(llm_client, "complete_via_claude_cli", fake_complete)
    monkeypatch.setattr(llm_client, "get_settings", lambda: Settings(claude_cli_effort="medium"))

    result = llm_client.call_llm_json("clean this", system="you are a cleaner", model="claude_code_cli/sonnet")

    assert result == ["a", "b"]
    assert captured == {"prompt": "clean this", "system": "you are a cleaner", "model": "sonnet", "effort": "medium"}
    usage = llm_client.get_usage_summary()
    assert usage == {"calls": 1, "prompt_tokens": 112, "completion_tokens": 8, "cost_usd": pytest.approx(0.05)}


def test_call_llm_json_cli_backend_propagates_errors(monkeypatch):
    def fake_complete(prompt, **kwargs):
        raise llm_client.LLMEmptyResponseError("claude -p exited 1: boom")

    monkeypatch.setattr(llm_client, "complete_via_claude_cli", fake_complete)

    with pytest.raises(llm_client.LLMEmptyResponseError, match="boom"):
        llm_client.call_llm_json("p", model="claude_code_cli/sonnet")
