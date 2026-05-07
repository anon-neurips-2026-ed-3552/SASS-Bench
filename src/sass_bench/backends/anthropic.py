"""Native Anthropic API backend. Per [[ADR-0005]]."""

from __future__ import annotations

import json
import time
from typing import Any

from sass_bench.backends.base import Backend, CallResult, ToolCall


class AnthropicBackend(Backend):
    """Backend using the native Anthropic Messages API.

    Translates between the pipeline's OpenAI-format messages and
    Anthropic's Messages API format per [[ADR-0005]].
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        params: dict[str, Any] | None = None,
        context_window: int | None = None,
    ) -> None:
        try:
            import anthropic
        except ImportError:
            raise ImportError(
                "The 'anthropic' package is required for the Anthropic backend. "
                "Install it with: pip install anthropic"
            )
        # timeout=1800 + max_retries=0 mirrors the openai backend: defer all
        # retry policy to pipeline._call_with_retry_async, avoid SDK-level
        # silent retries multiplying wall-time on reasoning calls.
        self._client = anthropic.Anthropic(
            base_url=base_url, api_key=api_key, timeout=1800.0, max_retries=0,
        )
        self._model = model
        self._params = params or {}
        # Per [[ADR-0012]]: dynamic max_tokens capping against model context.
        from sass_bench.backends.budget import BudgetAnchor  # local import for isolation
        self._context_window = context_window
        self._anchor: BudgetAnchor | None = None

    def call(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> CallResult:
        from sass_bench.backends.budget import (
            BudgetAnchor,
            _count_message_chars,
            cap_max_tokens,
        )

        system_prompt, api_messages = _extract_system(messages)
        anthropic_messages = _translate_messages(api_messages)

        # Copy params to avoid mutating self._params across calls
        params = dict(self._params)
        configured_max = params.pop("max_tokens", 16384)

        # Per [[ADR-0012]]: char-count prompt from the translated wire format
        # so tool_use/tool_result content block JSON is counted accurately.
        budget_messages: list[dict[str, Any]] = []
        if system_prompt:
            budget_messages.append({"role": "system", "content": system_prompt})
        budget_messages.extend(anthropic_messages)
        max_tokens = cap_max_tokens(
            budget_messages, configured_max, self._context_window, self._anchor
        )

        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": anthropic_messages,
            "max_tokens": max_tokens,
            **params,
        }
        if system_prompt:
            kwargs["system"] = system_prompt
        if tools:
            kwargs["tools"] = _translate_tools(tools)

        start = time.monotonic()
        # Use streaming to avoid 10-minute timeout on long requests.
        with self._client.messages.stream(**kwargs) as stream:
            response = stream.get_final_message()
        latency = time.monotonic() - start

        content, tool_calls, thinking_blocks = _parse_response_content(response.content)

        prompt_tokens = response.usage.input_tokens
        # Per [[ADR-0012]]: anchor future estimates to this successful response.
        if prompt_tokens:
            self._anchor = BudgetAnchor(
                prompt_tokens=prompt_tokens,
                messages_chars=_count_message_chars(budget_messages),
            )

        return CallResult(
            content=content,
            tool_calls=tool_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=response.usage.output_tokens,
            total_tokens=prompt_tokens + response.usage.output_tokens,
            latency_seconds=latency,
            thinking_blocks=thinking_blocks,
            stop_reason=getattr(response, "stop_reason", None),
        )


def _extract_system(
    messages: list[dict[str, Any]],
) -> tuple[str | None, list[dict[str, Any]]]:
    """Extract system message from OpenAI-format message list.

    Per [[ADR-0005]]: Anthropic uses a separate `system` parameter,
    not a system role in the messages array.
    """
    if messages and messages[0].get("role") == "system":
        return messages[0]["content"], messages[1:]
    return None, messages


def _translate_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate OpenAI-format messages to Anthropic Messages API format.

    Handles:
    - user/assistant text messages (pass through)
    - assistant messages with tool_calls → tool_use content blocks
    - tool result messages → tool_result content blocks
    """
    result: list[dict[str, Any]] = []

    for msg in messages:
        role = msg.get("role")

        if role == "user":
            result.append({"role": "user", "content": msg["content"]})

        elif role == "assistant":
            content_blocks: list[dict[str, Any]] = []
            # Thinking blocks MUST come before text/tool_use per Anthropic spec.
            # Kimi K2.6 rejects subsequent turns with tool_use but without the
            # preceding thinking block.
            if msg.get("thinking_blocks"):
                for tb in msg["thinking_blocks"]:
                    content_blocks.append(tb)
            if msg.get("content"):
                content_blocks.append({"type": "text", "text": msg["content"]})
            if msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    fn = tc["function"]
                    content_blocks.append({
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": fn["name"],
                        "input": json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"],
                    })
            result.append({"role": "assistant", "content": content_blocks})

        elif role == "tool":
            # Anthropic expects tool_result as a user message content block
            tool_result_block = {
                "type": "tool_result",
                "tool_use_id": msg["tool_call_id"],
                "content": msg["content"],
            }
            # Merge consecutive tool results into one user message
            if result and result[-1].get("role") == "user" and isinstance(result[-1].get("content"), list):
                result[-1]["content"].append(tool_result_block)
            else:
                result.append({"role": "user", "content": [tool_result_block]})

    return result


def _translate_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate OpenAI function calling tool definitions to Anthropic format.

    Per [[ADR-0005]]: function.name → name, function.description → description,
    function.parameters → input_schema.
    """
    result = []
    for tool in tools:
        fn = tool.get("function", tool)
        result.append({
            "name": fn["name"],
            "description": fn.get("description", ""),
            "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
        })
    return result


def _parse_response_content(
    content_blocks: list[Any],
) -> tuple[str | None, list[ToolCall] | None, list[dict[str, Any]] | None]:
    """Parse Anthropic response into (text, tool_calls, thinking_blocks)."""
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    thinking_blocks: list[dict[str, Any]] = []

    for block in content_blocks:
        if block.type == "text":
            text_parts.append(block.text)
        elif block.type == "tool_use":
            tool_calls.append(
                ToolCall(
                    id=block.id,
                    function_name=block.name,
                    arguments=json.dumps(block.input) if isinstance(block.input, dict) else block.input,
                )
            )
        elif block.type == "thinking":
            # Preserve raw thinking block for echo-back in subsequent turns
            # (required by Kimi K2.6 when thinking is enabled).
            tb: dict[str, Any] = {"type": "thinking", "thinking": block.thinking}
            sig = getattr(block, "signature", None)
            if sig:
                tb["signature"] = sig
            thinking_blocks.append(tb)

    text = "\n".join(text_parts) if text_parts else None
    return (
        text,
        tool_calls if tool_calls else None,
        thinking_blocks if thinking_blocks else None,
    )
