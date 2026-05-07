"""Evaluation pipeline orchestration. Per [[RFC-0002]], [[ADR-0009]]."""

from __future__ import annotations

import asyncio
import json
import re
import sys
import threading
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Per [[ADR-0009]]: import shared log context (ContextVar + helper).
from sass_bench.log_ctx import item_log_prefix as _item_log_prefix, log as _log

from sass_bench.backends.base import Backend, CallResult
from sass_bench.backends.openai import OpenAIBackend
from sass_bench.backends.openai_responses import OpenAIResponsesBackend
from sass_bench.backends.agent_sdk import AgentSDKBackend
from sass_bench.backends.openai_codex import OpenAICodexBackend
from sass_bench.config import Config, load_config

# Lazy import for optional Anthropic backend per [[ADR-0005]]
AnthropicBackend: type | None = None
try:
    from sass_bench.backends.anthropic import AnthropicBackend  # type: ignore[assignment]
except ImportError:
    pass
from sass_bench.parse import parse_response
from sass_bench.prompt import (
    build_user_message,
    load_system_prompt,
    load_tool_system_prompt,
    strip_ground_truth,
)
from sass_bench.db import (
    insert_errors,
    insert_item,
    insert_messages,
    insert_run,
    open_db,
    update_run_summary,
)
from sass_bench.score import compute_item_score, score_checkpoints, score_outputs
from sass_bench.cheat_audit import audit_transcript, format_diagnostic, is_agentic
from sass_bench.tools import dispatch_tool_call, get_tools_for_condition


_BACKEND_REGISTRY: dict[str, type] = {
    "openai": OpenAIBackend,
    "openai-responses": OpenAIResponsesBackend,
    "agent-sdk": AgentSDKBackend,
    "openai-codex": OpenAICodexBackend,
}
if AnthropicBackend is not None:
    _BACKEND_REGISTRY["anthropic"] = AnthropicBackend

# Per [[RFC-0002:C-CALL]]: bounded retry for rate limit and transient server
# errors. Kept small because (a) the OpenAI SDK is configured with
# max_retries=0 so this layer is the only retry, and (b) on a deterministic
# failure (timeout, content filter) extra retries multiply wasted wall time
# without recovering — the failed item is preserved for `--retry` next pass.
_MAX_RETRIES = 3
_RETRY_BASE_DELAY = 2.0
_RETRY_MAX_DELAY = 60.0


def _exc_summary(e: Exception) -> str:
    """Compact exception descriptor for retry-decision log lines.

    Format: ``ClassName[/status=NNN]: <message-truncated>``. Includes module
    only for non-built-in exceptions so the log line stays readable.
    """
    cls = type(e).__name__
    mod = type(e).__module__
    qual = cls if mod in ("builtins", "__main__") else f"{mod.split('.')[0]}.{cls}"
    status = getattr(e, "status_code", None)
    parts = [qual]
    if status is not None:
        parts.append(f"status={status}")
    msg = str(e)
    if len(msg) > 240:
        msg = msg[:240] + "…"
    return f"{'/'.join(parts)}: {msg}"
_TIMEOUT_SECONDS = 300


def _create_backend(config: Config) -> Backend:
    """Create the appropriate backend from config."""
    backend_cls = _BACKEND_REGISTRY.get(config.model.backend)
    if backend_cls is None:
        available = ", ".join(sorted(_BACKEND_REGISTRY))
        print(
            f"error: unknown backend '{config.model.backend}'. Available: {available}",
            file=sys.stderr,
        )
        sys.exit(1)

    if config.model.backend == "agent-sdk":
        return AgentSDKBackend(
            model=config.model.name,
            params=config.model.params,
        )

    api_key = config.resolve_api_key()

    if config.model.backend == "openai":
        return OpenAIBackend(
            base_url=config.model.base_url,
            api_key=api_key,
            model=config.model.name,
            params=config.model.params,
            context_window=config.model.context_window,
        )

    if config.model.backend == "openai-responses":
        return OpenAIResponsesBackend(
            base_url=config.model.base_url,
            api_key=api_key,
            model=config.model.name,
            params=config.model.params,
            context_window=config.model.context_window,
        )

    if config.model.backend == "openai-codex":
        return OpenAICodexBackend(
            base_url=config.model.base_url or None,
            api_key=api_key,
            model=config.model.name,
            params=config.model.params,
        )

    if config.model.backend == "anthropic":
        if AnthropicBackend is None:
            print(
                "error: 'anthropic' package not installed. Install with: pip install anthropic",
                file=sys.stderr,
            )
            sys.exit(1)
        return AnthropicBackend(
            base_url=config.model.base_url,
            api_key=api_key,
            model=config.model.name,
            params=config.model.params,
            context_window=config.model.context_window,
        )

    raise RuntimeError(f"Backend '{config.model.backend}' not implemented")


def _is_retryable(e: Exception) -> bool:
    """Check if an exception is retryable.

    Default is to retry. Only 4xx client errors (except 429) and content
    length-limit errors are not retried, since those won't succeed on retry.
    """
    # Per [[ADR-0012]]: context-exhaustion is a client-side classification and
    # cannot be recovered by retrying the same conversation.
    from sass_bench.backends.budget import ContextExhaustedError
    if isinstance(e, ContextExhaustedError):
        return False
    # Transport-layer read timeouts on reasoning models: same prompt + same
    # model + same reasoning effort will deterministically re-time-out, so
    # retrying just multiplies wasted wall time.
    import openai as _openai
    if isinstance(e, _openai.APITimeoutError):
        return False
    status = getattr(e, "status_code", None)
    if status is not None and 400 <= status < 500 and status != 429:
        return False
    # 504 Gateway Timeout from upstream proxies (e.g., NIM) means the proxy
    # gave up waiting for the model. For reasoning-heavy prompts that
    # deterministically trigger it, retrying just burns the same wall time
    # again. Keep 502/503 as retryable since they tend to be transient.
    if status == 504:
        return False
    # Length-limit / content-truncation errors are non-retryable:
    # retrying the same prompt with the same model will always fail.
    msg = str(e).lower()
    if "length limit" in msg or "content length" in msg or "max_tokens" in msg:
        return False
    return True


def _is_rate_limit(e: Exception) -> bool:
    """Check if an exception is an HTTP 429 rate limit error. Per [[ADR-0009]]."""
    status = getattr(e, "status_code", None)
    return status == 429


def _get_retry_after(e: Exception) -> float | None:
    """Extract retry-after header value from a rate limit exception, if available."""
    response = getattr(e, "response", None)
    if response is not None:
        headers = getattr(response, "headers", {})
        retry_after = headers.get("retry-after") or headers.get("Retry-After")
        if retry_after is not None:
            try:
                return float(retry_after)
            except (ValueError, TypeError):
                pass
    return None


def _call_with_retry(
    backend: Backend,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> tuple[CallResult | None, str | None]:
    """Call the backend with exponential backoff retry per [[RFC-0002:C-CALL]].

    Returns (result, error_type). error_type is None on success,
    'server_error' when retries exhausted, 'client_error' for non-retryable 4xx.
    """
    for attempt in range(_MAX_RETRIES + 1):
        try:
            return backend.call(messages, tools=tools), None
        except Exception as e:
            if not _is_retryable(e):
                _log(f"  client error (non-retryable): {_exc_summary(e)}")
                return None, "client_error"
            if attempt < _MAX_RETRIES:
                delay = min(_RETRY_BASE_DELAY * (2**attempt), _RETRY_MAX_DELAY)
                _log(f"  retryable error, retrying in {delay:.0f}s (attempt {attempt + 1}/{_MAX_RETRIES}): {_exc_summary(e)}")
                time.sleep(delay)
                continue
            _log(f"  retries exhausted: {_exc_summary(e)}")
            return None, "server_error"
    return None, "server_error"


# ---------------------------------------------------------------------------
# Async call variants for parallel worker pool per [[ADR-0009]]
# ---------------------------------------------------------------------------


class _AdaptiveSemaphore:
    """Semaphore with adaptive count reduction on rate limits. Per [[ADR-0009]]."""

    def __init__(self, initial: int) -> None:
        self._max = initial
        self._current_limit = initial
        self._semaphore = asyncio.Semaphore(initial)
        self._lock = asyncio.Lock()

    @property
    def current_limit(self) -> int:
        return self._current_limit

    async def acquire(self) -> None:
        await self._semaphore.acquire()

    def release(self) -> None:
        self._semaphore.release()

    async def reduce(self) -> int:
        """Reduce effective worker count by 1 (floor=1). Returns new limit.

        Per [[ADR-0009]]: on HTTP 429, reduce active semaphore count permanently
        for the remainder of the run.
        """
        async with self._lock:
            if self._current_limit > 1:
                self._current_limit -= 1
                # Consume one permit permanently by acquiring without releasing
                try:
                    self._semaphore.acquire_nowait()
                except Exception:
                    # Already fully acquired — limit is effectively reduced
                    pass
                _log(
                    f"  warning: rate limit hit, reducing workers to {self._current_limit}",
                )
            return self._current_limit


async def _call_with_retry_async(
    backend: Backend,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    semaphore: _AdaptiveSemaphore | None = None,
) -> tuple[CallResult | None, str | None]:
    """Async call with retry. Uses asyncio.to_thread for sync backends.

    Per [[ADR-0009]]: on 429, reduces semaphore and uses retry-after header.
    """
    for attempt in range(_MAX_RETRIES + 1):
        try:
            result = await asyncio.to_thread(backend.call, messages, tools)
            return result, None
        except Exception as e:
            if not _is_retryable(e):
                _log(f"  client error (non-retryable): {_exc_summary(e)}")
                return None, "client_error"

            # Per [[ADR-0009]]: adaptive backoff on 429
            if _is_rate_limit(e) and semaphore is not None:
                await semaphore.reduce()
                retry_after = _get_retry_after(e)
                if retry_after is not None:
                    delay = retry_after
                else:
                    delay = min(_RETRY_BASE_DELAY * (2 ** attempt), _RETRY_MAX_DELAY)
            else:
                delay = min(_RETRY_BASE_DELAY * (2 ** attempt), _RETRY_MAX_DELAY)

            if attempt < _MAX_RETRIES:
                _log(
                    f"  retryable error, retrying in {delay:.0f}s "
                    f"(attempt {attempt + 1}/{_MAX_RETRIES}): {_exc_summary(e)}",
                )
                await asyncio.sleep(delay)
                continue
            _log(f"  retries exhausted: {_exc_summary(e)}")
            return None, "server_error"
    return None, "server_error"


def _run_item_single_call(
    backend: Backend,
    system_prompt: str,
    user_message: str,
) -> tuple[CallResult | None, list[dict[str, Any]] | None, str | None]:
    """Run a single-call evaluation (raw-llm). Returns (result, None, error_type)."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]
    result, error_type = _call_with_retry(backend, messages)
    return result, None, error_type


def _run_item_with_tools(
    backend: Backend,
    system_prompt: str,
    user_message: str,
    tools: list[dict[str, Any]],
    max_turns: int,
    tool_timeout: int,
) -> tuple[CallResult | None, list[dict[str, Any]], str | None]:
    """Run a multi-turn evaluation with tool use per [[RFC-0002:C-TOOL-LOOP]].

    Returns (final_result, conversation_log, error_type).
    """
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]

    conversation_log: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": system_prompt,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
        {
            "role": "user",
            "content": user_message,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    ]

    # Aggregate metrics per [[RFC-0002:C-TOOL-LOG]]
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tool_time = 0.0
    num_tool_calls = 0
    actual_turns = 0
    last_result: CallResult | None = None

    for turn in range(1, max_turns + 1):
        actual_turns = turn
        result, error_type = _call_with_retry(backend, messages, tools=tools)
        if result is None:
            # API failure — return what we have
            return None, conversation_log, error_type

        last_result = result
        total_prompt_tokens += result.prompt_tokens
        total_completion_tokens += result.completion_tokens

        # Build the assistant message for the log
        log_entry: dict[str, Any] = {
            "role": "assistant",
            "content": result.content,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "usage": {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.total_tokens,
            },
        }
        if result.thinking_blocks:
            log_entry["thinking_blocks"] = result.thinking_blocks

        # Per [[RFC-0002:C-TOOL-LOOP]] item 5a: no tool_calls → final response
        if not result.tool_calls:
            conversation_log.append(log_entry)
            # Attach aggregate metrics to the final result
            last_result = CallResult(
                content=result.content,
                tool_calls=None,
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                total_tokens=total_prompt_tokens + total_completion_tokens,
                latency_seconds=result.latency_seconds,
            )
            break

        # Tool calls present — process them per [[RFC-0002:C-TOOL-LOOP]] item 2
        tool_calls_data = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function_name, "arguments": tc.arguments},
            }
            for tc in result.tool_calls
        ]
        log_entry["tool_calls"] = tool_calls_data
        conversation_log.append(log_entry)

        # Append assistant message to conversation
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": result.content}
        assistant_msg["tool_calls"] = tool_calls_data
        # Preserve provider-native thinking blocks so subsequent turns can echo
        # them back (required by Kimi K2.6 when thinking is enabled). Per [[ADR-0005]].
        if result.thinking_blocks:
            assistant_msg["thinking_blocks"] = result.thinking_blocks
        messages.append(assistant_msg)

        # Execute each tool call per [[RFC-0002:C-TOOL-LOOP]] item 2
        for tc in result.tool_calls:
            num_tool_calls += 1
            _log(f"    tool[{turn}]: {tc.function_name}")

            tool_start = time.monotonic()
            tool_result = dispatch_tool_call(tc.function_name, tc.arguments, timeout=tool_timeout)
            tool_duration = time.monotonic() - tool_start
            total_tool_time += tool_duration

            # Append tool result to conversation. Per [[RFC-0002:C-TOOL-LOG]]
            # tool entries MUST include tool_name in the stored log.
            tool_msg = {
                "role": "tool",
                "tool_call_id": tc.id,
                "content": tool_result,
            }
            messages.append(tool_msg)
            conversation_log.append({
                **tool_msg,
                "tool_name": tc.function_name,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
    else:
        # Per [[RFC-0002:C-TOOL-LOOP]] item 6: turn limit reached
        _log(f"    warning: turn limit ({max_turns}) reached")

        # Search backward for extractable JSON per [[RFC-0002:C-TOOL-LOOP]] item 6b
        if last_result is not None:
            last_result = CallResult(
                content=_find_last_text_content(conversation_log),
                tool_calls=None,
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                total_tokens=total_prompt_tokens + total_completion_tokens,
                latency_seconds=last_result.latency_seconds,
            )

    # Attach backend-specific instrumentation to the conversation log per
    # [[RFC-0002:C-TOOL-LOG]] section 2. Aggregate counters live at the
    # raw-record top-level (see _process_item), NOT in _metadata.
    if conversation_log:
        conversation_log.append({
            "role": "_metadata",
            "tool_time_seconds": round(total_tool_time, 3),
        })

    # Stash aggregate counters on the CallResult so _process_item can write
    # them at top-level of the raw record. CallResult.prompt_tokens already
    # carries total_prompt_tokens (set above when the loop terminates), so
    # we only need to add num_turns / num_tool_calls.
    if last_result is not None:
        last_result = CallResult(
            content=last_result.content,
            tool_calls=last_result.tool_calls,
            prompt_tokens=last_result.prompt_tokens,
            completion_tokens=last_result.completion_tokens,
            total_tokens=last_result.total_tokens,
            latency_seconds=last_result.latency_seconds,
            thinking_blocks=last_result.thinking_blocks,
            stop_reason=last_result.stop_reason,
            num_turns=actual_turns,
            num_tool_calls=num_tool_calls,
        )

    return last_result, conversation_log, None


def _find_last_text_content(conversation_log: list[dict[str, Any]]) -> str | None:
    """Search backward through conversation for the last assistant text content.

    Per [[RFC-0002:C-TOOL-LOOP]] item 6b.
    """
    for entry in reversed(conversation_log):
        if entry.get("role") == "assistant" and entry.get("content"):
            return entry["content"]
    return None


# ---------------------------------------------------------------------------
# Async item runners for parallel execution per [[ADR-0009]]
# ---------------------------------------------------------------------------


async def _run_item_single_call_async(
    backend: Backend,
    system_prompt: str,
    user_message: str,
    semaphore: _AdaptiveSemaphore | None = None,
) -> tuple[CallResult | None, list[dict[str, Any]] | None, str | None]:
    """Async single-call evaluation (raw-llm)."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]
    result, error_type = await _call_with_retry_async(backend, messages, semaphore=semaphore)
    return result, None, error_type


async def _run_item_with_tools_async(
    backend: Backend,
    system_prompt: str,
    user_message: str,
    tools: list[dict[str, Any]],
    max_turns: int,
    tool_timeout: int,
    semaphore: _AdaptiveSemaphore | None = None,
) -> tuple[CallResult | None, list[dict[str, Any]], str | None]:
    """Async multi-turn evaluation with tool use. Per [[ADR-0009]]."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]

    conversation_log: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": system_prompt,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
        {
            "role": "user",
            "content": user_message,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    ]

    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tool_time = 0.0
    num_tool_calls = 0
    actual_turns = 0
    last_result: CallResult | None = None

    for turn in range(1, max_turns + 1):
        actual_turns = turn
        result, error_type = await _call_with_retry_async(
            backend, messages, tools=tools, semaphore=semaphore,
        )
        if result is None:
            return None, conversation_log, error_type

        last_result = result
        total_prompt_tokens += result.prompt_tokens
        total_completion_tokens += result.completion_tokens

        log_entry: dict[str, Any] = {
            "role": "assistant",
            "content": result.content,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "usage": {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.total_tokens,
            },
        }
        if result.thinking_blocks:
            log_entry["thinking_blocks"] = result.thinking_blocks

        if not result.tool_calls:
            conversation_log.append(log_entry)
            last_result = CallResult(
                content=result.content,
                tool_calls=None,
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                total_tokens=total_prompt_tokens + total_completion_tokens,
                latency_seconds=result.latency_seconds,
            )
            break

        tool_calls_data = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function_name, "arguments": tc.arguments},
            }
            for tc in result.tool_calls
        ]
        log_entry["tool_calls"] = tool_calls_data
        conversation_log.append(log_entry)

        assistant_msg: dict[str, Any] = {"role": "assistant", "content": result.content}
        assistant_msg["tool_calls"] = tool_calls_data
        # Preserve provider-native thinking blocks so subsequent turns can echo
        # them back (required by Kimi K2.6 when thinking is enabled). Per [[ADR-0005]].
        if result.thinking_blocks:
            assistant_msg["thinking_blocks"] = result.thinking_blocks
        messages.append(assistant_msg)

        for tc in result.tool_calls:
            num_tool_calls += 1
            _log(f"    tool[{turn}]: {tc.function_name}")
            tool_start = time.monotonic()
            tool_result = await asyncio.to_thread(
                dispatch_tool_call, tc.function_name, tc.arguments, tool_timeout,
            )
            tool_duration = time.monotonic() - tool_start
            total_tool_time += tool_duration

            # Per [[RFC-0002:C-TOOL-LOG]] tool entries MUST include tool_name.
            tool_msg = {
                "role": "tool",
                "tool_call_id": tc.id,
                "content": tool_result,
            }
            messages.append(tool_msg)
            conversation_log.append({
                **tool_msg,
                "tool_name": tc.function_name,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
    else:
        if last_result is not None:
            last_result = CallResult(
                content=_find_last_text_content(conversation_log),
                tool_calls=None,
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                total_tokens=total_prompt_tokens + total_completion_tokens,
                latency_seconds=last_result.latency_seconds,
            )

    # Per [[RFC-0002:C-TOOL-LOG]] section 2: aggregate counters live at the
    # raw-record top-level, not in _metadata. _metadata carries only
    # backend-specific instrumentation.
    if conversation_log:
        conversation_log.append({
            "role": "_metadata",
            "tool_time_seconds": round(total_tool_time, 3),
        })

    if last_result is not None:
        last_result = CallResult(
            content=last_result.content,
            tool_calls=last_result.tool_calls,
            prompt_tokens=last_result.prompt_tokens,
            completion_tokens=last_result.completion_tokens,
            total_tokens=last_result.total_tokens,
            latency_seconds=last_result.latency_seconds,
            thinking_blocks=last_result.thinking_blocks,
            stop_reason=last_result.stop_reason,
            num_turns=actual_turns,
            num_tool_calls=num_tool_calls,
        )

    return last_result, conversation_log, None


def _derive_problem_variant(
    fpath: Path,
    item_id: str,
    corpus_dir: Path,
    problem_ids: list[str],
) -> tuple[str, str]:
    """Extract (problem, variant) from canonical id, with path fallback."""
    for pid in problem_ids:
        if item_id == pid:
            return pid, "default"
        prefix = f"{pid}-"
        if item_id.startswith(prefix):
            variant_name = item_id[len(prefix):] or "default"
            return pid, variant_name

    # variant layout: problems/PROBLEM/VARIANT/agent.json
    if fpath.name == "agent.json" and fpath.parent.parent.name != corpus_dir.name:
        return fpath.parent.parent.name, fpath.parent.name
    # legacy layout: problems/PROBLEM/agent.json
    if fpath.name == "agent.json":
        return fpath.parent.name, "default"
    # flat layout
    return fpath.stem, "default"


def run_evaluation(
    config_path: str,
    dry_run: bool = False,
    problem: str | None = None,
    variant: str | None = None,
    retry: bool = False,
    workers_override: int | None = None,
) -> None:
    """Execute a full evaluation run per [[RFC-0002:C-CLI]], [[ADR-0009]]."""
    config = load_config(config_path)

    # Per [[ADR-0009]]: CLI --workers overrides config run.workers
    if workers_override is not None:
        config.run.workers = workers_override

    # Determine tools for this condition per [[RFC-0002:C-TOOL-PYTHON]]
    tools = get_tools_for_condition(config.run.condition, timeout=config.run.tool_timeout_seconds)
    use_tools = len(tools) > 0

    # Load appropriate system prompt per [[RFC-0002:C-PROMPT]], [[RFC-0002:C-TOOL-PYTHON]]
    if use_tools:
        system_prompt = load_tool_system_prompt()
    else:
        system_prompt = load_system_prompt()

    # Knowledge-injection ablation: append a primer to the system prompt when
    # configured. Path is relative to the project root (same as corpus_dir).
    # Identical primer is sent for every item in the run, so the only thing that
    # varies between baseline and injection conditions is the primer content.
    if config.run.knowledge_primer is not None:
        primer_path = config.run.knowledge_primer
        if not primer_path.exists():
            print(f"error: knowledge_primer file not found: {primer_path}", file=sys.stderr)
            sys.exit(1)
        primer_text = primer_path.read_text().strip()
        if primer_text:
            system_prompt = (
                system_prompt
                + "\n\n---\n\n"
                + "## Reference: SASS hardware semantics primer\n\n"
                + "The following reference is provided to help you simulate SASS execution. "
                + "Use it whenever the kernel exercises behaviors documented here.\n\n"
                + primer_text
            )
            _log(f"  knowledge primer injected from {primer_path} ({len(primer_text)} chars)")

    # Load benchmark items — scan for agent.json in problem subdirs, or *.json in flat dir
    corpus_dir = config.run.corpus_dir
    if not corpus_dir.exists():
        print(f"error: corpus directory not found: {corpus_dir}", file=sys.stderr)
        sys.exit(1)

    # Per [[ADR-0002]], [[ADR-0003]]: look for agent.json in variant subdirs and problem dirs
    item_files = sorted(corpus_dir.glob("*/*/agent.json"))  # problems/X/variant/agent.json
    item_files += sorted(corpus_dir.glob("*/agent.json"))    # problems/X/agent.json (legacy)
    if not item_files:
        item_files = sorted(corpus_dir.glob("*.json"))       # flat fallback

    # Load canonical problem IDs from problem.toml for robust (problem, variant) derivation.
    problem_ids: list[str] = []
    for pdir in sorted(corpus_dir.iterdir()):
        if not pdir.is_dir():
            continue
        toml_path = pdir / "problem.toml"
        if not toml_path.exists():
            continue
        try:
            with toml_path.open("rb") as f:
                conf = tomllib.load(f)
            pid = conf.get("problem", {}).get("id")
            if isinstance(pid, str):
                problem_ids.append(pid)
        except Exception:
            # Keep evaluation resilient; fall back to path-based derivation for malformed dirs.
            continue
    # Prefer longer IDs first to avoid accidental prefix matches.
    problem_ids.sort(key=len, reverse=True)

    # Per [[RFC-0002:C-CLI]]: --problem and --variant are regex filters (re.search).
    # Plain strings work as substring matches; patterns like "0[1-5]" or "pos|signed" select
    # multiple problems or variants without needing multiple invocations.
    if problem:
        try:
            problem_re = re.compile(problem)
        except re.error as e:
            print(f"error: invalid --problem regex '{problem}': {e}", file=sys.stderr)
            sys.exit(1)
        item_files = [
            f for f in item_files
            if problem_re.search(f.parent.parent.name)  # variant layout
            or problem_re.search(f.parent.name)          # legacy layout
        ]
    if variant:
        try:
            variant_re = re.compile(variant)
        except re.error as e:
            print(f"error: invalid --variant regex '{variant}': {e}", file=sys.stderr)
            sys.exit(1)
        item_files = [
            f for f in item_files
            if variant_re.search(f.parent.name)
        ]

    if not item_files:
        print("error: no benchmark items found", file=sys.stderr)
        sys.exit(1)

    # --retry: filter to items with no valid score in DB
    if retry:
        from sass_bench.db import get_valid_item_ids, open_db as _open_db
        _db = _open_db(config.run.output_dir.parent)
        valid_ids = get_valid_item_ids(
            _db, config_name=Path(config_path).stem,
        )
        _db.close()
        before = len(item_files)

        def _item_id_from_file(f: Path) -> str:
            """Derive item_id from agent.json, matching main eval loop logic."""
            with open(f) as fh:
                item = json.load(fh)
            return item.get("id", f.stem)

        item_files = [
            f for f in item_files
            if _item_id_from_file(f) not in valid_ids
        ]
        print(
            f"Retry mode: {before - len(item_files)} already scored, "
            f"{len(item_files)} to retry",
            file=sys.stderr,
        )
        if not item_files:
            print("Nothing to retry — all items have valid scores.", file=sys.stderr)
            return

    # Dry run: validate config and print first prompt
    if dry_run:
        with open(item_files[0]) as f:
            first_item = json.load(f)
        agent_item = strip_ground_truth(first_item) if "expected" in json.dumps(first_item) else first_item
        print("=== SYSTEM PROMPT ===", file=sys.stderr)
        print(system_prompt, file=sys.stderr)
        if use_tools:
            print("\n=== TOOLS ===", file=sys.stderr)
            print(json.dumps(tools, indent=2), file=sys.stderr)
        print("\n=== USER MESSAGE (first item) ===", file=sys.stderr)
        print(build_user_message(agent_item)[:2000], file=sys.stderr)
        print("\n... (truncated)", file=sys.stderr)
        return

    # Create backend and time-ascending unique run ID for isolation
    backend = _create_backend(config)
    from uuid_extensions import uuid7str
    run_id = uuid7str()
    run_dir = config.run.output_dir / run_id
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Open SQLite database per [[RFC-0002:C-DB]], [[ADR-0006]]
    # DB is shared across all runs — use the parent of output_dir (e.g., results/)
    import atexit
    db = open_db(config.run.output_dir.parent)
    atexit.register(db.close)
    # config_name = TOML filename without extension (e.g., "opus46-agent-sdk-high")
    _config_name = Path(config_path).stem
    insert_run(
        db,
        run_id=run_id,
        model=config.model.name,
        backend=config.model.backend,
        condition=config.run.condition,
        config_name=_config_name,
        timestamp=datetime.now(timezone.utc).isoformat(),
        config_json=json.dumps({
            "model": {"name": config.model.name, "backend": config.model.backend},
            "run": {"condition": config.run.condition},
        }),
    )

    # Load ground truth
    gt_dir = config.run.ground_truth_dir

    # Pre-build ground truth index (thread-safe: read-only after construction)
    from sass_bench.score import _build_ground_truth_index
    gt_index: dict[str, Path] = _build_ground_truth_index(gt_dir)

    workers = config.run.workers
    if workers > 1:
        print(f"Running with {workers} workers per [[ADR-0009]]", file=sys.stderr)

    # Per [[ADR-0009]]: DB write lock serializes all post-completion writes
    db_lock = threading.Lock()

    # Shared mutable state protected by db_lock
    results: list[dict[str, Any]] = []
    total_tokens = 0
    has_failure = False
    completed_count = 0
    total_count = len(item_files)
    wall_clock_start = time.monotonic()

    def _process_item(
        item_file: Path,
        item: dict[str, Any],
        item_id: str,
        item_problem: str,
        item_variant: str,
        call_result: CallResult | None,
        conversation_log: list[dict[str, Any]] | None,
        api_error_type: str | None,
    ) -> tuple[dict[str, Any], int, bool]:
        """Process an item's API result: save raw, parse, score, write DB.

        Returns (item_result, tokens_used, is_failure).
        Per [[ADR-0009]]: serializes DB writes; can be called from any thread.
        """
        timestamp = datetime.now(timezone.utc).isoformat()

        raw_record: dict[str, Any] = {
            "item_id": item_id,
            "timestamp": timestamp,
            "model": config.model.name,
            "backend": config.model.backend,
            "base_url": config.model.base_url,
        }

        if call_result is None:
            raw_record["error"] = f"API call failed ({api_error_type})"
            raw_record["response"] = {}
            if conversation_log:
                raw_record["conversation"] = conversation_log
            with open(raw_dir / f"{item_id}.json", "w") as f:
                json.dump(raw_record, f, indent=2)
            item_result: dict[str, Any] = {
                "item_id": item_id,
                "error_type": api_error_type,
                "checkpoint_score": 0.0,
                "output_score": 0.0,
                "item_score": 0.0,
                "errors": [{"error": f"API call failed ({api_error_type})"}],
            }
            if use_tools:
                item_result.update({"num_turns": 0, "num_tool_calls": 0, "tool_time_seconds": 0.0})
            with db_lock:
                _db_write_item(db, run_id, item_id, item_problem, item_variant,
                               item_result, conversation_log)
            return item_result, 0, True

        # Per [[RFC-0002:C-TOOL-LOG]] section 3: top-level aggregate counters.
        # For multi-turn paths the call_result already aggregates across
        # turns; for single-call paths they degenerate to the per-call values
        # with num_turns=1 and num_tool_calls=0.
        agg_num_turns = call_result.num_turns if call_result.num_turns is not None else 1
        agg_num_tool_calls = call_result.num_tool_calls if call_result.num_tool_calls is not None else 0
        raw_record.update({
            "prompt_tokens": call_result.prompt_tokens,
            "completion_tokens": call_result.completion_tokens,
            "total_tokens": call_result.total_tokens,
            "total_prompt_tokens": call_result.prompt_tokens,
            "total_completion_tokens": call_result.completion_tokens,
            "num_turns": agg_num_turns,
            "num_tool_calls": agg_num_tool_calls,
            "latency_seconds": call_result.latency_seconds,
            "raw_content": call_result.content or "",
        })
        if conversation_log:
            raw_record["conversation"] = conversation_log
        tokens_used = call_result.total_tokens

        # Parse response per [[RFC-0002:C-PARSE]]
        content = call_result.content or ""
        parsed = parse_response(content, stop_reason=call_result.stop_reason)
        if parsed.truncation_flag:
            raw_record["truncation_flag"] = True
        if not parsed.success:
            raw_record["response"] = {}
            raw_record["parse_error"] = parsed.error
            with open(raw_dir / f"{item_id}.json", "w") as f:
                json.dump(raw_record, f, indent=2)
            item_result = {
                "item_id": item_id,
                "error_type": "parse_error",
                "checkpoint_score": 0.0,
                "output_score": 0.0,
                "item_score": 0.0,
                "errors": [{"error": f"parse failure: {parsed.error}"}],
            }
            if use_tools:
                item_result.update(_extract_tool_metrics(conversation_log, call_result))
            with db_lock:
                _db_write_item(db, run_id, item_id, item_problem, item_variant,
                               item_result, conversation_log)
            return item_result, tokens_used, True

        raw_record["response"] = parsed.data
        with open(raw_dir / f"{item_id}.json", "w") as f:
            json.dump(raw_record, f, indent=2)

        # Score per [[RFC-0002:C-SCORE]]
        gt_file = None
        if item_file.name == "agent.json":
            colocated = item_file.parent / "full.json"
            if colocated.exists():
                gt_file = colocated
        if gt_file is None:
            gt_file = gt_index.get(item_id)
        if gt_file is None:
            gt_file = gt_dir / f"{item_id}.json"
        if not gt_file.exists():
            item_result = {
                "item_id": item_id,
                "checkpoint_score": 0.0,
                "output_score": 0.0,
                "item_score": 0.0,
                "errors": [{"error": "no ground truth"}],
            }
            if use_tools:
                item_result.update(_extract_tool_metrics(conversation_log, call_result))
            with db_lock:
                _db_write_item(db, run_id, item_id, item_problem, item_variant,
                               item_result, conversation_log)
            return item_result, tokens_used, True

        with open(gt_file) as f:
            truth = json.load(f)

        cp_score, cp_errors = score_checkpoints(
            parsed.data.get("checkpoints", []),
            truth.get("checkpoints", []),
        )
        out_score, out_errors = score_outputs(
            parsed.data.get("outputs", {}),
            truth.get("expected_outputs", {}),
        )
        item_score_val = compute_item_score(cp_score, out_score)

        # Per [[RFC-0002:C-AUDIT]]: agentic backends get their transcripts
        # audited for ground-truth reads before the DB write. Flagged items
        # are forced to score 0 with status 'cheating_suspect'.
        audit_matches: list[dict[str, Any]] = []
        if is_agentic(config.model.backend, config.model.params):
            workspace_root = None
            for entry in (conversation_log or []):
                if entry.get("role") == "_metadata":
                    workspace_root = entry.get("agent_workspace_root")
                    if workspace_root:
                        break
            audit_matches = audit_transcript(
                conversation_log or [],
                repo_root=str(Path.cwd()),
                workspace_root=workspace_root,
            )
            if audit_matches:
                _log(format_diagnostic(item_id, audit_matches))

        if audit_matches:
            item_result = {
                "item_id": item_id,
                "error_type": "cheating_suspect",
                "checkpoint_score": 0.0,
                "output_score": 0.0,
                "item_score": 0.0,
                "errors": [
                    {"error": f"cheating_suspect pattern={m['pattern']} "
                              f"event_index={m['event_index']} "
                              f"snippet={m['snippet']!r}"}
                    for m in audit_matches
                ],
            }
        else:
            item_result = {
                "item_id": item_id,
                "error_type": None,
                "checkpoint_score": cp_score,
                "output_score": out_score,
                "item_score": item_score_val,
                "errors": cp_errors + out_errors,
            }
        if use_tools:
            item_result.update(_extract_tool_metrics(conversation_log, call_result))
        with db_lock:
            _db_write_item(db, run_id, item_id, item_problem, item_variant,
                           item_result, conversation_log, call_result)
        return item_result, tokens_used, False

    def _emit_progress(item_id: str, item_result: dict[str, Any], is_failure: bool) -> None:
        """Emit atomic per-item progress line to stderr. Per [[ADR-0009]]."""
        nonlocal completed_count
        completed_count += 1
        n = completed_count
        if is_failure:
            error_type = item_result.get("error_type", "error")
            errors = item_result.get("errors", [])
            msg = errors[0].get("error", error_type) if errors else str(error_type)
            print(f"[{n}/{total_count}] {item_id}  FAILED: {msg}", file=sys.stderr)
        else:
            cp = item_result.get("checkpoint_score", 0.0)
            out = item_result.get("output_score", 0.0)
            sc = item_result.get("item_score", 0.0)
            ntc = item_result.get("num_tool_calls")
            tc_part = f" tool_calls={ntc}" if ntc is not None else ""
            print(
                f"[{n}/{total_count}] {item_id}  score: {sc:.4f} (cp={cp:.4f}, out={out:.4f}){tc_part}",
                file=sys.stderr,
            )

    # --- Sequential path (workers=1): preserve original behavior ---
    if workers <= 1:
        for idx, item_file in enumerate(item_files, 1):
            with open(item_file) as f:
                item = json.load(f)
            item_id = item.get("id", item_file.stem)
            item_problem, item_variant = _derive_problem_variant(
                item_file, item_id, corpus_dir, problem_ids,
            )

            agent_item = strip_ground_truth(item)
            user_message = build_user_message(agent_item)

            if isinstance(backend, (AgentSDKBackend, OpenAICodexBackend)):
                call_result, conversation_log, api_error_type = backend.run_item(
                    system_prompt, user_message,
                    max_turns=config.run.max_turns,
                    tool_timeout=config.run.tool_timeout_seconds,
                    use_tools=use_tools,
                )
            elif use_tools:
                call_result, conversation_log, api_error_type = _run_item_with_tools(
                    backend, system_prompt, user_message, tools,
                    max_turns=config.run.max_turns,
                    tool_timeout=config.run.tool_timeout_seconds,
                )
            else:
                call_result, conversation_log, api_error_type = _run_item_single_call(
                    backend, system_prompt, user_message,
                )

            item_result, tokens_used, is_failure = _process_item(
                item_file, item, item_id, item_problem, item_variant,
                call_result, conversation_log, api_error_type,
            )
            results.append(item_result)
            total_tokens += tokens_used
            if is_failure:
                has_failure = True
            _emit_progress(item_id, item_result, is_failure)

    else:
        # --- Parallel path (workers>1) per [[ADR-0009]] ---

        async def _worker(
            item_file: Path,
            semaphore: _AdaptiveSemaphore,
        ) -> None:
            """Process a single item within the worker pool."""
            nonlocal total_tokens, has_failure

            with open(item_file) as f:
                item = json.load(f)
            item_id = item.get("id", item_file.stem)
            item_problem, item_variant = _derive_problem_variant(
                item_file, item_id, corpus_dir, problem_ids,
            )

            agent_item = strip_ground_truth(item)
            user_message = build_user_message(agent_item)

            # Per [[ADR-0009]]: set item prefix for all diagnostic logs from this worker
            _item_log_prefix.set(f"[{item_id}] ")

            # Per [[ADR-0009]]: failure isolation — catch ALL exceptions per item
            try:
                await semaphore.acquire()
                try:
                    if isinstance(backend, (AgentSDKBackend, OpenAICodexBackend)):
                        # Agent SDK is already async internally; run in thread
                        call_result, conversation_log, api_error_type = await asyncio.to_thread(
                            backend.run_item,
                            system_prompt, user_message,
                            config.run.max_turns,
                            config.run.tool_timeout_seconds,
                            use_tools,
                        )
                    elif use_tools:
                        call_result, conversation_log, api_error_type = await _run_item_with_tools_async(
                            backend, system_prompt, user_message, tools,
                            max_turns=config.run.max_turns,
                            tool_timeout=config.run.tool_timeout_seconds,
                            semaphore=semaphore,
                        )
                    else:
                        call_result, conversation_log, api_error_type = await _run_item_single_call_async(
                            backend, system_prompt, user_message,
                            semaphore=semaphore,
                        )
                finally:
                    semaphore.release()

                item_result, tokens_used, is_failure_item = _process_item(
                    item_file, item, item_id, item_problem, item_variant,
                    call_result, conversation_log, api_error_type,
                )
            except Exception as e:
                # Per [[ADR-0009]]: item-level exception caught, logged as error, run continues
                item_result = {
                    "item_id": item_id,
                    "error_type": "client_error",
                    "checkpoint_score": 0.0,
                    "output_score": 0.0,
                    "item_score": 0.0,
                    "errors": [{"error": f"unhandled exception: {e}"}],
                }
                if use_tools:
                    item_result.update({"num_turns": 0, "num_tool_calls": 0, "tool_time_seconds": 0.0})
                with db_lock:
                    _db_write_item(db, run_id, item_id, item_problem, item_variant,
                                   item_result, None)
                tokens_used = 0
                is_failure_item = True

            # Serialize shared state updates
            with db_lock:
                results.append(item_result)
                total_tokens += tokens_used
                if is_failure_item:
                    has_failure = True
                _emit_progress(item_id, item_result, is_failure_item)

        async def _run_all() -> None:
            semaphore = _AdaptiveSemaphore(workers)
            tasks = [_worker(f, semaphore) for f in item_files]
            await asyncio.gather(*tasks)

        asyncio.run(_run_all())

    # Generate report per [[RFC-0001:C-EVAL]]
    wall_clock_total = time.monotonic() - wall_clock_start
    scored_results = [r for r in results if r.get("error_type") is None]
    server_error_count = sum(
        1 for r in results if r.get("error_type") in ("server_error", "client_error")
    )
    benchmark_score, problem_scores = _compute_benchmark_score(
        scored_results, problem_ids, corpus_dir,
    )

    metrics: dict[str, Any] = {
        "wall_clock_seconds": round(wall_clock_total, 2),
        "total_items": len(results),
        "scored_items": len(scored_results),
        "server_errors": server_error_count,
        "total_tokens": total_tokens,
    }
    # Per [[RFC-0001:C-EVAL]]: tool-use metrics in report
    if use_tools:
        metrics["num_turns"] = sum(r.get("num_turns", 0) for r in results)
        metrics["num_tool_calls"] = sum(r.get("num_tool_calls", 0) for r in results)
        metrics["tool_time_seconds"] = round(sum(r.get("tool_time_seconds", 0.0) for r in results), 2)

    report = {
        "condition": config.run.condition,
        "agent": {"name": config.model.name, "model_version": config.model.name},
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "problem_scores": problem_scores,
        "items": results,
        "benchmark_score": benchmark_score,
    }

    report_path = run_dir / "report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    # Per [[RFC-0002:C-DB]]: update run with final aggregate metrics
    update_run_summary(
        db,
        run_id=run_id,
        benchmark_score=benchmark_score,
        wall_clock_seconds=round(wall_clock_total, 2),
        total_tokens=total_tokens,
        num_items=len(results),
    )
    db.close()

    print(
        f"\nBenchmark score: {benchmark_score:.4f}"
        f" ({len(scored_results)} scored, {server_error_count} server errors, {len(results)} total)",
        file=sys.stderr,
    )
    print(f"Report: {report_path}", file=sys.stderr)

    sys.exit(1 if has_failure else 0)


def _compute_benchmark_score(
    scored_results: list[dict[str, Any]],
    problem_ids: list[str],
    corpus_dir: Path,
) -> tuple[float, list[dict[str, Any]]]:
    """Compute per-problem mean scores, then mean across problems. Per [[RFC-0001:C-EVAL]].

    Returns (benchmark_score, problem_scores_list).
    """
    from collections import defaultdict

    # Group scored items by problem
    by_problem: dict[str, list[float]] = defaultdict(list)
    for r in scored_results:
        item_id = r["item_id"]
        problem_name = None
        for pid in problem_ids:
            if item_id == pid or item_id.startswith(f"{pid}-"):
                problem_name = pid
                break
        if problem_name is None:
            # Fallback: use item_id up to the last dash-separated segment
            parts = item_id.rsplit("-", 1)
            problem_name = parts[0] if len(parts) > 1 else item_id
        by_problem[problem_name].append(r["item_score"])

    problem_scores = []
    for pid in sorted(by_problem):
        scores = by_problem[pid]
        mean = sum(scores) / len(scores)
        problem_scores.append({
            "problem": pid,
            "score": round(mean, 4),
            "num_variants": len(scores),
        })

    benchmark_score = (
        sum(p["score"] for p in problem_scores) / len(problem_scores)
        if problem_scores
        else 0.0
    )
    return benchmark_score, problem_scores


def _db_write_item(
    db: Any,
    run_id: str,
    item_id: str,
    problem_name: str,
    variant_name: str,
    item_result: dict[str, Any],
    conversation_log: list[dict[str, Any]] | None,
    call_result: Any | None = None,
) -> None:
    """Write a single item's results to the SQLite database per [[RFC-0002:C-DB]]."""
    # Map error_type to DB status: None → 'valid', else use error_type as status
    error_type = item_result.get("error_type")
    status = "valid" if error_type is None else error_type
    insert_item(
        db,
        run_id=run_id,
        item_id=item_id,
        problem=problem_name,
        variant=variant_name,
        checkpoint_score=item_result.get("checkpoint_score", 0.0),
        output_score=item_result.get("output_score", 0.0),
        item_score=item_result.get("item_score", 0.0),
        status=status,
        num_turns=item_result.get("num_turns"),
        num_tool_calls=item_result.get("num_tool_calls"),
        tool_time_seconds=item_result.get("tool_time_seconds"),
        prompt_tokens=call_result.prompt_tokens if call_result else None,
        completion_tokens=call_result.completion_tokens if call_result else None,
        total_tokens=call_result.total_tokens if call_result else None,
        latency_seconds=call_result.latency_seconds if call_result else None,
    )
    insert_errors(db, run_id=run_id, item_id=item_id,
                  errors=item_result.get("errors", []))
    if conversation_log:
        insert_messages(db, run_id=run_id, item_id=item_id,
                        conversation_log=conversation_log)


def _extract_tool_metrics(
    conversation_log: list[dict[str, Any]] | None,
    call_result: CallResult | None = None,
) -> dict[str, Any]:
    """Extract tool-use metrics for the items table.

    Per [[RFC-0002:C-TOOL-LOG]]: aggregate counters live on CallResult /
    raw-record top-level. tool_time_seconds remains in the conversation
    log's _metadata entry (it's backend-specific instrumentation).
    """
    num_turns = (call_result.num_turns if call_result and call_result.num_turns is not None else 0)
    num_tool_calls = (
        call_result.num_tool_calls if call_result and call_result.num_tool_calls is not None else 0
    )
    tool_time_seconds = 0.0
    if conversation_log:
        for entry in reversed(conversation_log):
            if entry.get("role") == "_metadata":
                tool_time_seconds = entry.get("tool_time_seconds", 0.0) or 0.0
                break
    return {
        "num_turns": num_turns,
        "num_tool_calls": num_tool_calls,
        "tool_time_seconds": tool_time_seconds,
    }


def generate_report(config_path: str) -> None:
    """Generate a best-of consolidated report from DB for a model+condition."""
    config = load_config(config_path)
    from sass_bench.db import get_best_scores

    db_conn = open_db(config.run.output_dir.parent)
    best = get_best_scores(db_conn, config_name=Path(config_path).stem)

    if not best:
        print(f"No valid scores found for {config.model.name}/{config.run.condition}", file=sys.stderr)
        sys.exit(1)

    # Load corpus item IDs for completeness check
    corpus_dir = config.run.corpus_dir
    corpus_ids: set[str] = set()
    for f in sorted(corpus_dir.glob("*/*/agent.json")):
        corpus_ids.add(f"{f.parent.parent.name}-{f.parent.name}")
    for f in sorted(corpus_dir.glob("*/agent.json")):
        if f.parent.parent.name == corpus_dir.name:
            corpus_ids.add(f.parent.name)

    scored_ids = {r["item_id"] for r in best}
    missing_ids = corpus_ids - scored_ids

    # Classify missing items: server/client errors (exclude) vs parse errors (score 0)
    server_error_ids: set[str] = set()
    if missing_ids:
        # Query DB for items that were attempted but only have non-valid status
        rows = db_conn.execute(
            "SELECT DISTINCT i.item_id, i.status FROM items i "
            "JOIN runs r USING(run_id) "
            "WHERE r.model = ? AND r.condition = ? AND i.item_id IN ({}) "
            "ORDER BY i.item_id".format(",".join("?" for _ in missing_ids)),
            (config.model.name, config.run.condition, *sorted(missing_ids)),
        ).fetchall()
        for item_id, status in rows:
            if status in ("server_error", "client_error"):
                server_error_ids.add(item_id)
    db_conn.close()

    items = []
    for r in sorted(best, key=lambda x: x["item_id"]):
        items.append({
            "item_id": r["item_id"],
            "error_type": None,
            "checkpoint_score": r["checkpoint_score"],
            "output_score": r["output_score"],
            "item_score": r["item_score"],
            "errors": [],
            "run_id": r["run_id"],
        })
    # Missing items that are NOT server errors → score as 0.00 (parse error / never attempted)
    for mid in sorted(missing_ids - server_error_ids):
        items.append({
            "item_id": mid,
            "error_type": None,  # counts as scored — 0.00
            "checkpoint_score": 0.0,
            "output_score": 0.0,
            "item_score": 0.0,
            "errors": [{"error": "no valid score (parse failure or not attempted)"}],
        })
    # Server/client errors → excluded from scoring
    for mid in sorted(server_error_ids):
        items.append({
            "item_id": mid,
            "error_type": "server_error",
            "checkpoint_score": 0.0,
            "output_score": 0.0,
            "item_score": 0.0,
            "errors": [{"error": "server/client error across all runs"}],
        })

    # Load problem_ids for per-problem scoring per [[RFC-0001:C-EVAL]]
    problem_ids_list: list[str] = []
    for pdir in sorted(corpus_dir.iterdir()):
        if not pdir.is_dir():
            continue
        toml_path = pdir / "problem.toml"
        if not toml_path.exists():
            continue
        try:
            with toml_path.open("rb") as tf:
                conf = tomllib.load(tf)
            pid = conf.get("problem", {}).get("id")
            if isinstance(pid, str):
                problem_ids_list.append(pid)
        except Exception:
            continue
    problem_ids_list.sort(key=len, reverse=True)

    scored_items = [r for r in items if r.get("error_type") is None]
    benchmark_score, problem_scores = _compute_benchmark_score(
        scored_items, problem_ids_list, corpus_dir,
    )

    report = {
        "condition": config.run.condition,
        "agent": {"name": config.model.name, "model_version": config.model.name},
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "consolidated": True,
        "metrics": {
            "total_items": len(items),
            "scored_items": len(scored_items),
            "server_errors": len(server_error_ids),
        },
        "problem_scores": problem_scores,
        "items": items,
        "benchmark_score": benchmark_score,
    }

    report_dir = config.run.output_dir / "consolidated"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n=== Consolidated Report: {config.model.name} / {config.run.condition} ===", file=sys.stderr)
    print(f"Benchmark score: {benchmark_score:.4f} ({len(scored_items)} scored, {len(server_error_ids)} server errors, {len(items)} total)", file=sys.stderr)
    for ps in problem_scores:
        pid = ps["problem"].replace("SASS-BENCH-", "")
        print(f"  {pid:40s}  {ps['score']:.2f}  ({ps['num_variants']}v)", file=sys.stderr)
    if server_error_ids:
        print(f"  Server errors: {', '.join(sorted(server_error_ids))}", file=sys.stderr)
    print(f"\nReport: {report_path}", file=sys.stderr)
