"""Unit tests for the standalone Claude Code CLI backend. `subprocess.run`
is monkeypatched so these run with no `claude` binary required and no real
subscription/API call.
"""

from __future__ import annotations

import json
import types

import pytest

from ye_olde.common import claude_cli_client
from ye_olde.common.claude_cli_client import ClaudeCliCompletion, complete_via_claude_cli


def _fake_result(stdout: str, returncode: int = 0, stderr: str = ""):
    return types.SimpleNamespace(stdout=stdout, stderr=stderr, returncode=returncode)


def test_complete_via_claude_cli_parses_result_and_usage(monkeypatch):
    payload = {
        "is_error": False,
        "result": '["a", "b"]',
        "stop_reason": "end_turn",
        "total_cost_usd": 0.05,
        "usage": {
            "input_tokens": 2,
            "cache_read_input_tokens": 100,
            "cache_creation_input_tokens": 10,
            "output_tokens": 8,
        },
    }
    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return _fake_result(json.dumps(payload))

    monkeypatch.setattr(claude_cli_client.subprocess, "run", fake_run)

    result = complete_via_claude_cli("clean this", system="you are a cleaner", model="sonnet")

    assert result == ClaudeCliCompletion(
        content='["a", "b"]', finish_reason=None, prompt_tokens=112, completion_tokens=8, cost_usd=0.05
    )
    cmd = captured["cmd"]
    assert cmd[:2] == ["claude", "-p"]
    # the prompt is piped via stdin (input=), never put on the command line --
    # see complete_via_claude_cli's docstring for the ARG_MAX failure this avoids.
    assert "clean this" not in cmd
    assert captured["kwargs"]["input"] == "clean this"
    assert "--append-system-prompt" in cmd
    assert cmd[cmd.index("--append-system-prompt") + 1] == "you are a cleaner"
    assert "--restricted" in cmd
    assert cmd[cmd.index("--model") + 1] == "sonnet"


def test_complete_via_claude_cli_passes_effort_flag_when_given(monkeypatch):
    calls = {}

    def fake_run(cmd, **kwargs):
        calls["cmd"] = cmd
        return _fake_result(json.dumps({"is_error": False, "result": "ok", "usage": {}}))

    monkeypatch.setattr(claude_cli_client.subprocess, "run", fake_run)

    complete_via_claude_cli("p", model="sonnet", effort="medium")
    cmd = calls["cmd"]
    assert "--effort" in cmd
    assert cmd[cmd.index("--effort") + 1] == "medium"


def test_complete_via_claude_cli_omits_effort_flag_when_not_given(monkeypatch):
    calls = {}

    def fake_run(cmd, **kwargs):
        calls["cmd"] = cmd
        return _fake_result(json.dumps({"is_error": False, "result": "ok", "usage": {}}))

    monkeypatch.setattr(claude_cli_client.subprocess, "run", fake_run)

    complete_via_claude_cli("p", model="sonnet")
    assert "--effort" not in calls["cmd"]


def test_complete_via_claude_cli_omits_append_system_prompt_when_no_system(monkeypatch):
    calls = {}

    def fake_run(cmd, **kwargs):
        calls["cmd"] = cmd
        return _fake_result(json.dumps({"is_error": False, "result": "ok", "usage": {}}))

    monkeypatch.setattr(claude_cli_client.subprocess, "run", fake_run)

    complete_via_claude_cli("p", model="sonnet")
    assert "--append-system-prompt" not in calls["cmd"]


def test_complete_via_claude_cli_reports_max_tokens_stop_as_length_finish_reason(monkeypatch):
    payload = {"is_error": False, "result": "cut off", "stop_reason": "max_tokens", "usage": {}}
    monkeypatch.setattr(claude_cli_client.subprocess, "run", lambda cmd, **kwargs: _fake_result(json.dumps(payload)))

    result = complete_via_claude_cli("p", model="sonnet")
    assert result.finish_reason == "length"


def test_complete_via_claude_cli_raises_on_error_payload(monkeypatch):
    payload = {"is_error": True, "result": "permission denied", "subtype": "error"}
    monkeypatch.setattr(claude_cli_client.subprocess, "run", lambda cmd, **kwargs: _fake_result(json.dumps(payload)))

    with pytest.raises(claude_cli_client.LLMEmptyResponseError):
        complete_via_claude_cli("p", model="sonnet")


def test_complete_via_claude_cli_retries_nonzero_exit_with_valid_json_and_no_message(monkeypatch):
    # Observed live: exit code 1, but a fully-formed JSON payload on
    # stdout -- stop_reason "stop_sequence", every usage counter 0,
    # duration_api_ms 0 (never reached the model), no result/subtype text
    # at all. The original check only inspected stdout-as-JSON when
    # returncode == 0, so this fell through to the stderr branch, found
    # stdout non-empty, and raised instead of retrying.
    sleeps = []
    monkeypatch.setattr(claude_cli_client.time, "sleep", lambda s: sleeps.append(s))
    null_payload = {
        "duration_api_ms": 0,
        "stop_reason": "stop_sequence",
        "total_cost_usd": 0,
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }
    attempts = [
        _fake_result(json.dumps(null_payload), returncode=1),
        _fake_result(json.dumps({"is_error": False, "result": "ok", "usage": {}})),
    ]
    monkeypatch.setattr(claude_cli_client.subprocess, "run", lambda cmd, **kwargs: attempts.pop(0))

    result = complete_via_claude_cli("p", model="sonnet")

    assert result.content == "ok"
    assert len(sleeps) == 1


def test_complete_via_claude_cli_retries_nonzero_exit_with_marker_in_json_result(monkeypatch):
    sleeps = []
    monkeypatch.setattr(claude_cli_client.time, "sleep", lambda s: sleeps.append(s))
    attempts = [
        _fake_result(json.dumps({"is_error": False, "result": "credit balance too low"}), returncode=1),
        _fake_result(json.dumps({"is_error": False, "result": "ok", "usage": {}})),
    ]
    monkeypatch.setattr(claude_cli_client.subprocess, "run", lambda cmd, **kwargs: attempts.pop(0))

    result = complete_via_claude_cli("p", model="sonnet")

    assert result.content == "ok"
    assert len(sleeps) == 1


def test_complete_via_claude_cli_raises_on_nonzero_exit_with_real_json_message_not_retried(monkeypatch):
    sleeps = []
    monkeypatch.setattr(claude_cli_client.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(
        claude_cli_client.subprocess,
        "run",
        lambda cmd, **kwargs: _fake_result(
            json.dumps({"is_error": False, "result": "permission denied"}), returncode=1
        ),
    )

    with pytest.raises(claude_cli_client.LLMEmptyResponseError, match="permission denied"):
        complete_via_claude_cli("p", model="sonnet")
    assert sleeps == []


def test_complete_via_claude_cli_raises_on_nonzero_exit(monkeypatch):
    monkeypatch.setattr(
        claude_cli_client.subprocess, "run", lambda cmd, **kwargs: _fake_result("", returncode=1, stderr="boom")
    )

    with pytest.raises(claude_cli_client.LLMEmptyResponseError, match="boom"):
        complete_via_claude_cli("p", model="sonnet")


def test_complete_via_claude_cli_raises_on_non_json_stdout(monkeypatch):
    monkeypatch.setattr(claude_cli_client.subprocess, "run", lambda cmd, **kwargs: _fake_result("not json"))

    with pytest.raises(claude_cli_client.LLMEmptyResponseError):
        complete_via_claude_cli("p", model="sonnet")


def test_complete_via_claude_cli_raises_not_configured_if_claude_binary_missing(monkeypatch):
    def fake_run(cmd, **kwargs):
        raise FileNotFoundError("no such file")

    monkeypatch.setattr(claude_cli_client.subprocess, "run", fake_run)

    with pytest.raises(claude_cli_client.LLMNotConfiguredError):
        complete_via_claude_cli("p", model="sonnet")


def test_complete_via_claude_cli_raises_on_timeout(monkeypatch):
    import subprocess

    def fake_run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout"))

    monkeypatch.setattr(claude_cli_client.subprocess, "run", fake_run)

    with pytest.raises(claude_cli_client.LLMEmptyResponseError):
        complete_via_claude_cli("p", model="sonnet", timeout=1.0)


# --- Usage-limit/overload retry (never raised, slept and retried forever) ---


@pytest.mark.parametrize(
    "message",
    [
        "Claude AI usage limit reached|1696161600",
        "You've hit your session limit · resets 10:20pm (America/Toronto)",
        "Error: credit balance too low",
        "429 rate limited, please retry later",
        "Overloaded (529): the API is temporarily overloaded",
        "upstream connect error ... 529",
    ],
)
def test_is_usage_limit_message_matches_known_markers(message):
    assert claude_cli_client._is_usage_limit_message(message) is True


@pytest.mark.parametrize("message", ["permission denied", "boom", "401 Invalid API key", "Please run /login"])
def test_is_usage_limit_message_rejects_unrelated_or_auth_errors(message):
    assert claude_cli_client._is_usage_limit_message(message) is False


def test_complete_via_claude_cli_retries_nonzero_exit_usage_limit_then_succeeds(monkeypatch):
    sleeps = []
    monkeypatch.setattr(claude_cli_client.time, "sleep", lambda s: sleeps.append(s))

    attempts = [
        _fake_result("", returncode=1, stderr="Claude AI usage limit reached|1696161600"),
        _fake_result(json.dumps({"is_error": False, "result": "ok", "usage": {}})),
    ]
    monkeypatch.setattr(claude_cli_client.subprocess, "run", lambda cmd, **kwargs: attempts.pop(0))

    result = complete_via_claude_cli("p", model="sonnet", usage_limit_retry_seconds=3600.0)

    assert result.content == "ok"
    assert sleeps == [3600.0]


def test_complete_via_claude_cli_retries_silent_nonzero_exit_then_succeeds(monkeypatch):
    # No recognizable marker on either stream -- observed live after a real
    # usage-limit cutoff killed the process before it could print its own
    # error. Must be retried the same as a recognized message, not raised.
    sleeps = []
    monkeypatch.setattr(claude_cli_client.time, "sleep", lambda s: sleeps.append(s))

    attempts = [
        _fake_result("", returncode=1, stderr=""),
        _fake_result(json.dumps({"is_error": False, "result": "ok", "usage": {}})),
    ]
    monkeypatch.setattr(claude_cli_client.subprocess, "run", lambda cmd, **kwargs: attempts.pop(0))

    result = complete_via_claude_cli("p", model="sonnet")

    assert result.content == "ok"
    assert len(sleeps) == 1


def test_complete_via_claude_cli_raises_on_nonzero_exit_with_real_stderr_not_retried(monkeypatch):
    sleeps = []
    monkeypatch.setattr(claude_cli_client.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(
        claude_cli_client.subprocess, "run", lambda cmd, **kwargs: _fake_result("", returncode=1, stderr="boom")
    )

    with pytest.raises(claude_cli_client.LLMEmptyResponseError, match="boom"):
        complete_via_claude_cli("p", model="sonnet")
    assert sleeps == []


def test_complete_via_claude_cli_retries_is_error_usage_limit_then_succeeds(monkeypatch):
    sleeps = []
    monkeypatch.setattr(claude_cli_client.time, "sleep", lambda s: sleeps.append(s))

    attempts = [
        _fake_result(json.dumps({"is_error": True, "result": "credit balance too low"})),
        _fake_result(json.dumps({"is_error": False, "result": "ok", "usage": {}})),
    ]
    monkeypatch.setattr(claude_cli_client.subprocess, "run", lambda cmd, **kwargs: attempts.pop(0))

    result = complete_via_claude_cli("p", model="sonnet")

    assert result.content == "ok"
    assert len(sleeps) == 1


def test_complete_via_claude_cli_keeps_retrying_across_multiple_usage_limit_hits(monkeypatch):
    sleeps = []
    monkeypatch.setattr(claude_cli_client.time, "sleep", lambda s: sleeps.append(s))

    attempts = [
        _fake_result("", returncode=1, stderr="usage limit reached"),
        _fake_result("", returncode=1, stderr="usage limit reached"),
        _fake_result("", returncode=1, stderr="529 overloaded"),
        _fake_result(json.dumps({"is_error": False, "result": "ok", "usage": {}})),
    ]
    monkeypatch.setattr(claude_cli_client.subprocess, "run", lambda cmd, **kwargs: attempts.pop(0))

    result = complete_via_claude_cli("p", model="sonnet")

    assert result.content == "ok"
    assert len(sleeps) == 3
