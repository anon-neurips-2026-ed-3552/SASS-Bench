"""OpenAI-compatible API backend. Per [[ADR-0001]], [[ADR-0004]], [[ADR-0011]]."""

from __future__ import annotations

import time
from typing import Any, Iterable

import openai

from sass_bench.backends.base import Backend, CallResult, ToolCall
from sass_bench.backends.budget import (
    BudgetAnchor,
    _count_message_chars,
    cap_max_tokens,
)


class OpenAIBackend(Backend):
    """Backend using the OpenAI Chat Completions API."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        params: dict[str, Any] | None = None,
        context_window: int | None = None,
    ) -> None:
        # max_retries=0: defer all retry policy to pipeline._call_with_retry_async
        # so that non-retryable failures (e.g., reasoning-induced timeouts on
        # gpt-5.5 think-high) surface immediately instead of being silently retried
        # 2x by the SDK before each pipeline-level decision.
        self._client = openai.OpenAI(
            base_url=base_url, api_key=api_key, timeout=1800.0, max_retries=0,
        )
        self._model = model
        self._params = params or {}
        # Per [[ADR-0012]]: dynamic max_tokens capping against model context.
        self._context_window = context_window
        self._anchor: BudgetAnchor | None = None

    def call(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> CallResult:
        # Per [[ADR-0011]]: always stream. Iterate raw ChatCompletionChunks and
        # ignore unknown delta fields (Anthropic thinking deltas lack `index`,
        # which would otherwise break the SDK's .stream() helper).
        params = dict(self._params)
        stream_options = dict(params.pop("stream_options", None) or {})
        stream_options.setdefault("include_usage", True)
        stripped = _strip_non_api_fields(messages)

        # Per [[ADR-0012]]: cap max_tokens so prompt+output stays within the
        # context window. No-op when context_window is None.
        configured_max = params.pop("max_tokens", None)
        if configured_max is not None:
            effective_max = cap_max_tokens(
                stripped, configured_max, self._context_window, self._anchor
            )
            params["max_tokens"] = effective_max

        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": stripped,
            "stream": True,
            "stream_options": stream_options,
            **params,
        }
        if tools:
            kwargs["tools"] = tools

        start = time.monotonic()
        stream = self._client.chat.completions.create(**kwargs)
        content, tool_calls, thinking_blocks, usage, stop_reason = _accumulate_stream(stream)
        latency = time.monotonic() - start

        prompt_tokens = usage.get("prompt_tokens", 0)
        # Per [[ADR-0012]]: anchor future estimates to this successful response.
        if prompt_tokens:
            self._anchor = BudgetAnchor(
                prompt_tokens=prompt_tokens,
                messages_chars=_count_message_chars(stripped),
            )

        return CallResult(
            content=content,
            tool_calls=tool_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=usage.get("completion_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
            latency_seconds=latency,
            thinking_blocks=thinking_blocks,
            stop_reason=stop_reason,
        )


def _strip_non_api_fields(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Per [[ADR-0011]]: capture thinking locally but do not echo back on
    # subsequent turns for OpenAI-compat providers.
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        if "thinking_blocks" in msg:
            msg = {k: v for k, v in msg.items() if k != "thinking_blocks"}
        cleaned.append(msg)
    return cleaned


def _accumulate_stream(
    chunks: Iterable[Any],
) -> tuple[
    str | None,
    list[ToolCall] | None,
    list[dict[str, Any]] | None,
    dict[str, int],
    str | None,
]:
    """Iterate ChatCompletionChunks and accumulate content, tool_calls, thinking, usage, stop_reason.

    Per [[ADR-0011]]:
    - Tool-call fragments are keyed by per-call `index`; `id`/`function.name`
      typically arrive on the first fragment while `function.arguments` streams.
    - Reasoning/thinking (`delta.reasoning_content`, `delta.thinking`) is captured
      into a normalized thinking-block list; unknown delta fields are ignored.
    - `usage` is taken from whichever chunk carries it (final chunk when
      `stream_options.include_usage=True`).

    Per [[RFC-0002:C-PARSE]]:
    - `finish_reason` is captured from the last choice that reports one.
      Surfaces `max_tokens` / `length` etc. so the parser can flag truncation.
    """
    content_parts: list[str] = []
    tool_calls: dict[int, dict[str, Any]] = {}
    thinking_by_source: dict[str, list[str]] = {}
    usage: dict[str, int] = {}
    stop_reason: str | None = None

    for chunk in chunks:
        chunk_usage = getattr(chunk, "usage", None)
        if chunk_usage is not None:
            usage = {
                "prompt_tokens": getattr(chunk_usage, "prompt_tokens", 0) or 0,
                "completion_tokens": getattr(chunk_usage, "completion_tokens", 0) or 0,
                "total_tokens": getattr(chunk_usage, "total_tokens", 0) or 0,
            }

        choices = getattr(chunk, "choices", None) or []
        if not choices:
            continue
        choice0 = choices[0]
        fr = getattr(choice0, "finish_reason", None)
        if fr:
            stop_reason = fr
        delta = getattr(choice0, "delta", None)
        if delta is None:
            continue

        text = getattr(delta, "content", None)
        if text:
            content_parts.append(text)

        for source in ("reasoning_content", "thinking"):
            value = getattr(delta, source, None)
            if value:
                thinking_by_source.setdefault(source, []).append(value)

        for tc in getattr(delta, "tool_calls", None) or []:
            idx = getattr(tc, "index", None)
            if idx is None:
                continue
            slot = tool_calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
            tc_id = getattr(tc, "id", None)
            if tc_id:
                slot["id"] = tc_id
            fn = getattr(tc, "function", None)
            if fn is not None:
                name = getattr(fn, "name", None)
                if name:
                    slot["name"] = name
                args = getattr(fn, "arguments", None)
                if args:
                    slot["arguments"] += args

    final_content = "".join(content_parts) if content_parts else None

    final_tool_calls: list[ToolCall] | None = None
    if tool_calls:
        final_tool_calls = [
            ToolCall(id=slot["id"], function_name=slot["name"], arguments=slot["arguments"])
            for _, slot in sorted(tool_calls.items())
        ]

    final_thinking: list[dict[str, Any]] | None = None
    if thinking_by_source:
        final_thinking = [
            {"type": "thinking", "thinking": "".join(parts), "source": source}
            for source, parts in thinking_by_source.items()
        ]

    return final_content, final_tool_calls, final_thinking, usage, stop_reason
