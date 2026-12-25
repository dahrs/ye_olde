"""A third way to call an LLM, alongside `llm_client.py`'s hosted-API and
local-inference-server paths (both served through `litellm.completion`):
this module shells out to the real `claude` CLI in `-p`/print (non-
interactive) mode instead. Standalone and independently importable —
`llm_client.call_llm_json` uses it (see that module's `_complete` dispatch)
but nothing here depends on litellm, on `ye_olde.config.Settings`, or on
`llm_client.py`'s internals; any script can call `complete_via_claude_cli`
directly.

**What this is for**: reusing a Claude Pro/Max subscription (`claude
login`'s OAuth session) as a batch LLM backend, instead of a separate
pay-per-token `ANTHROPIC_API_KEY`.

**Decisions and caveats, made explicit rather than left implicit:**
  - **Shares your interactive usage, on purpose.** `claude -p` with no
    `ANTHROPIC_API_KEY` set authenticates via the same OAuth session as
    interactive Claude Code, drawing from the same session/weekly quota —
    a large ingestion run competes with your own coding sessions for it.
    Chosen anyway (a project decision, not a default to reconsider here):
    treat this backend as an option for a contributor's own small/dev-scale
    runs, not the production ingestion path (that stays on the hosted-API
    backend in `llm_client.py`).
  - **Prompt caching works across separate processes for free — no session
    needs to stay open.** Anthropic's prompt cache is keyed by matching
    content prefix within a TTL window, server-side — not by OS process or
    CLI session identity. Confirmed empirically: two cold, unrelated
    `claude -p` invocations already showed a `cache_read_input_tokens` hit
    on Claude Code's own built-in system prompt. `complete_via_claude_cli`
    passes `system` via `--append-system-prompt` verbatim, so a caller that
    keeps its own system text byte-identical across calls gets that same
    caching for free. Every invocation stays a fresh, stateless process (no
    `--continue`/`--resume`) deliberately — resuming a session would resend
    and grow the actual conversation each call, the token-count increase
    this design avoids.
  - **`--restricted` and a neutral `cwd`, not `--bare`.** `--bare` would
    disable CLAUDE.md/settings auto-discovery cleanly, but it also forces
    API-key-only auth (explicitly disables OAuth/keychain reads) — exactly
    the auth path this module exists to avoid. Instead: `--restricted` (no
    Bash/code-exec/WebFetch tools, ignores project/user/local settings
    files) plus running from a neutral temp directory (so whatever repo the
    caller lives in doesn't have its own CLAUDE.md auto-discovered and
    bleed into the prompt) and `--disable-slash-commands` (no skill
    auto-triggering). This narrows the gap to a plain API call but doesn't
    close it entirely — hooks and hosted MCP config still aren't suppressed
    the way `--bare` would, so a call through this backend is not
    behaviorally identical to the same prompt sent via `litellm.completion`.
  - **Not a substitute for the Claude Agent SDK, and not upgraded to it.**
    The `claude-agent-sdk` Python package is a different tool for a
    different purpose here — Anthropic's own docs state it requires
    `ANTHROPIC_API_KEY` auth, not a local OAuth/subscription session — so
    it doesn't achieve what this module exists for. Shelling out to the
    real `claude` CLI is the only path that reuses subscription auth, not
    a stopgap chosen over a nicer SDK.
  - **A subscription session's quota/overload failures are retried
    forever, not raised.** Drawing on `claude login`'s session (above)
    means a long batch run can hit the same 5-hour/weekly usage window an
    interactive session would, or a transient `529`-style overload — both
    expected, recoverable-by-waiting conditions for *this* backend
    specifically (never for the hosted-API backend, which has no such
    window). `complete_via_claude_cli` recognizes these by matching the
    same substrings Claude Code's own `--fallback-model` failure detection
    does (`claude --help`'s "overloaded" bullet) minus the auth-specific
    ones (`"401"`, `"Invalid API key"`, `"Please run /login"` — a bad key
    or logged-out session is a configuration bug to fix, not something
    waiting resolves): `"usage limit reached"`, `"credit balance too
    low"`, `"rate limited"`, `"overloaded"`, `"529"`. A nonzero exit with
    *nothing* on either stdout or stderr is treated the same way (observed
    live: 671 consecutive silent failures partway through a real batch
    run, clearing on their own within hours) -- every other failure this
    backend has ever produced prints something identifiable somewhere, so
    a totally silent cutoff is this condition wearing a different
    costume, not a new kind of well-formed-but-empty error. On a match,
    this sleeps `usage_limit_retry_seconds` (default 1 hour) and retries
    the exact same call, indefinitely, logging each wait so a long-running
    batch script doesn't look hung. Any other failure (a real
    misconfiguration, a malformed reply, `claude` missing from PATH)
    raises immediately as before — this is a narrow, documented fallback
    for one specific condition, not a blanket "ignore errors and keep
    going."
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from typing import Any

from pydantic import BaseModel

from .errors import LLMEmptyResponseError, LLMNotConfiguredError
from .logging import get_logger

_log = get_logger(__name__)

_DEFAULT_TIMEOUT_SECONDS = 6000.0

# 1 hour -- long enough that a 5-hour session-usage window or a transient
# overload has a real chance of having cleared by the next attempt, short
# enough that a batch run checks back a handful of times within that window
# rather than missing it by sleeping past it. See module docstring.
_USAGE_LIMIT_RETRY_SECONDS = 3600.0

# Substrings that mean "this call failed because of quota/overload, not a
# real bug" -- see module docstring for where this list comes from and why
# the auth-specific markers from the same source are deliberately excluded.
# "session limit" is a second, separate wording from the same underlying
# condition: "usage limit reached" is the Anthropic API's own billing-error
# text (from claude --help's --fallback-model list); "You've hit your
# session limit · resets 10:20pm (America/Toronto)" is Claude Code's
# own CLI-level message for the 5-hour window, observed live -- missing it
# is exactly why a real session-limit hit went unretried and raised.
_USAGE_LIMIT_MARKERS = (
    "usage limit reached",
    "session limit",
    "credit balance too low",
    "rate limited",
    "overloaded",
    "529",
)


def _is_usage_limit_message(message: str) -> bool:
    lowered = message.lower()
    return any(marker in lowered for marker in _USAGE_LIMIT_MARKERS)


class ClaudeCliCompletion(BaseModel):
    """`complete_via_claude_cli`'s return value — a public function's return
    value, so this is a `BaseModel` rather than a bare tuple/dict per
    CLAUDE.md's Pydantic guidance.
    """

    content: str
    finish_reason: str | None
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float


def complete_via_claude_cli(
    prompt: str,
    *,
    system: str | None = None,
    model: str = "claude-sonnet-5",
    effort: str | None = None,
    timeout: float = _DEFAULT_TIMEOUT_SECONDS,
    usage_limit_retry_seconds: float = _USAGE_LIMIT_RETRY_SECONDS,
) -> ClaudeCliCompletion:
    """Runs `claude -p --output-format json` and returns the parsed result,
    retrying forever (sleeping `usage_limit_retry_seconds` between
    attempts) if the failure looks like a usage-limit/credit/overload
    condition rather than a real error — see module docstring.
    `model` is passed straight to `claude -p --model`, so any alias/full
    model name the CLI itself accepts works (`"sonnet"`, `"opus"`, a full
    model ID, ...). `effort` (one of `claude -p --help`'s `--effort`
    levels: `low`, `medium`, `high`, `xhigh`, `max`) is passed straight to
    `claude -p --effort` when given, left to the CLI's own default
    otherwise.

    Raises `LLMNotConfiguredError` if the `claude` binary isn't on PATH,
    `LLMEmptyResponseError` for anything else that went wrong and isn't a
    usage-limit condition (nonzero exit, a timeout, non-JSON stdout, or
    `is_error: true` in the parsed reply) — the same exception types
    `llm_client.py`'s litellm-backed path raises for equivalent failures,
    so callers of either backend can catch one pair of types.

    `prompt` is piped via stdin, never passed as a `claude -p <prompt>`
    command-line argument -- argv (and the environment alongside it)
    shares a single kernel-enforced size limit (`ARG_MAX`, 2MB on this
    machine), and a long source-text chunk genuinely needs more room than
    that: observed live during a real batch run, `OSError: [Errno 7]
    Argument list too long`, deterministically on every call from the
    point a large-enough prompt first appeared onward -- not a one-off,
    since nothing about argv/env shrinks back down afterward either.
    Piping sidesteps the limit entirely regardless of prompt size. `claude
    -p` with no positional prompt argument reads it from stdin (confirmed
    directly: `echo "..." | claude -p` answers normally) -- this is a
    real, documented input mode, not a workaround relying on undocumented
    behavior.
    """
    cmd = ["claude", "-p", "--output-format", "json", "--model", model]
    cmd += ["--restricted", "--disable-slash-commands"]
    if system:
        cmd += ["--append-system-prompt", system]
    if effort:
        cmd += ["--effort", effort]

    while True:
        try:
            proc = subprocess.run(
                cmd,
                input=prompt,
                capture_output=True,
                text=True,
                timeout=timeout,
                # A neutral cwd -- not the caller's own repo -- so CLAUDE.md/
                # skill auto-discovery has nothing project-specific to pick up
                # and bleed into the prompt (see module docstring).
                cwd=tempfile.gettempdir(),
            )
        except FileNotFoundError as exc:
            raise LLMNotConfiguredError("the `claude` binary isn't on PATH") from exc
        except subprocess.TimeoutExpired as exc:
            raise LLMEmptyResponseError(f"claude -p did not finish within {timeout}s") from exc

        stdout = (proc.stdout or "").strip()
        stderr = (proc.stderr or "").strip()
        payload: dict[str, Any] | None = None
        parse_exc: json.JSONDecodeError | None = None
        if stdout:
            try:
                payload = json.loads(stdout)
            except json.JSONDecodeError as exc:
                parse_exc = exc

        if payload is None:
            if proc.returncode != 0:
                if _is_usage_limit_message(stderr) or (not stderr and not stdout):
                    # A nonzero exit with *nothing* parseable on either
                    # stream is treated the same as a recognized
                    # usage-limit message, not raised outright: observed
                    # live during a real batch run (671 consecutive silent
                    # failures after 11 real calls over ~2 hours, clearing
                    # on its own within hours) with no diagnostic text
                    # anywhere to match against. Every other failure this
                    # backend has ever produced -- a bad model name, a
                    # missing binary, a real misconfiguration -- has always
                    # printed *something* to one of the streams; a totally
                    # silent cutoff is exactly what a session/usage limit
                    # enforced below the CLI's own error reporting (killed
                    # before it could print its own message) would look
                    # like, not a sign of a well-formed error being
                    # correctly empty.
                    _wait_out_usage_limit(stderr or "(no output on either stream)", usage_limit_retry_seconds)
                    continue
                raise LLMEmptyResponseError(
                    f"claude -p exited {proc.returncode}: {stderr[:500]} | stdout: {stdout[:500]}"
                )
            raise LLMEmptyResponseError(
                f"claude -p produced non-JSON --output-format=json output: {parse_exc}"
            ) from parse_exc

        if payload.get("is_error") or proc.returncode != 0:
            # A nonzero exit can carry a fully-formed, validly-parsed JSON
            # payload too, not just empty/garbage output -- observed live:
            # `stop_reason: "stop_sequence"`, every usage counter 0,
            # `duration_api_ms: 0` (the call never actually reached the
            # model), exit code 1, with no `result`/`subtype` text at all.
            # The original version of this check only ran when
            # `returncode == 0`, so this exact payload shape fell through
            # to the stderr-based branch above, found stdout non-empty, and
            # raised instead of retrying -- the gap this now closes. An
            # empty message here gets the same "retry rather than raise"
            # treatment as a recognized usage-limit string, for the same
            # reason as the no-output case above.
            message = str(payload.get("result") or payload.get("subtype") or "")
            if _is_usage_limit_message(message) or not message:
                _wait_out_usage_limit(
                    message or f"(structured reply carried no error message, exit code {proc.returncode})",
                    usage_limit_retry_seconds,
                )
                continue
            raise LLMEmptyResponseError(f"claude -p reported an error: {message}")

        return _to_completion(payload)


def _wait_out_usage_limit(message: str, retry_seconds: float) -> None:
    """Logged (file) and printed (stderr, visible in a redirected batch
    run's own log) before every sleep -- a multi-hour silent pause with no
    trace anywhere is indistinguishable from a hang. Not an error being
    swallowed: this is the documented, expected fallback for exactly one
    condition (see module docstring), always visible, never silent.
    """
    _log.info("claude -p hit a usage limit/overload, waiting %.0fs before retrying: %s", retry_seconds, message[:300])
    print(
        f"[claude-cli] usage limit/overload hit, waiting {retry_seconds / 3600:.2f}h before retrying: {message[:300]}",
        file=sys.stderr,
        flush=True,
    )
    time.sleep(retry_seconds)


def _to_completion(payload: dict[str, Any]) -> ClaudeCliCompletion:
    """`prompt_tokens` sums all three input-side counters `claude -p`
    reports (raw, cache-read, cache-creation) — most of a well-cached run's
    input tokens are the heavily-discounted cache-read kind, and
    undercounting by reporting only the uncached remainder would make this
    figure misleading rather than merely approximate.
    """
    usage = payload.get("usage") or {}
    prompt_tokens = (
        int(usage.get("input_tokens") or 0)
        + int(usage.get("cache_read_input_tokens") or 0)
        + int(usage.get("cache_creation_input_tokens") or 0)
    )
    finish_reason = "length" if payload.get("stop_reason") == "max_tokens" else None
    return ClaudeCliCompletion(
        content=str(payload.get("result") or ""),
        finish_reason=finish_reason,
        prompt_tokens=prompt_tokens,
        completion_tokens=int(usage.get("output_tokens") or 0),
        cost_usd=float(payload.get("total_cost_usd") or 0.0),
    )
