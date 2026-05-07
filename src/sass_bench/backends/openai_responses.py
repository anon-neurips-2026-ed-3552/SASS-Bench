"""OpenAI Responses API backend for models that use /responses instead of /chat/completions."""

from __future__ import annotations

import time
from typing import Any

import openai
from openai.types.responses import (
    Response,
    ResponseFunctionToolCall,
    ResponseOutputMessage,
)

from sass_bench.backends.base import Backend, CallResult, ToolCall


class OpenAIResponsesBackend(Backend):
    """Backend using the OpenAI Responses API (/v1/responses)."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        params: dict[str, Any] | None = None,
        context_window: int | None = None,
    ) -> None:
        # Responses API is used for deep-reasoning models (o1-pro, gpt-5.*-pro) whose
        # single call can take 20–40 min at xhigh effort. The API is non-streaming on
        # those models, so the client must hold the connection until the full response
        # lands. Bump the upper-bound timeout accordingly; fast models are unaffected.
        # max_retries=0: defer retry policy to pipeline; see backends/openai.py.
        self._client = openai.OpenAI(
            base_url=base_url, api_key=api_key, timeout=1800.0, max_retries=0,
        )
        self._model = model
        self._params = params or {}
        # Per [[ADR-0012]]: dynamic max_tokens capping against model context.
        from sass_bench.backends.budget import BudgetAnchor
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

        # Translate Chat Completions messages → Responses API input
        instructions, input_items = _translate_messages(messages)

        # Translate Chat Completions tool defs → Responses API tool defs
        resp_tools = _translate_tools(tools) if tools else None

        # Map params: max_tokens → max_output_tokens for Responses API
        params = dict(self._params)
        configured_max = params.pop("max_tokens", None)

        # Per [[ADR-0012]]: cap against context window.
        if configured_max is not None:
            budget_msgs: list[dict[str, Any]] = []
            if instructions:
                budget_msgs.append({"role": "system", "content": instructions})
            budget_msgs.extend(input_items)
            effective_max = cap_max_tokens(
                budget_msgs, configured_max, self._context_window, self._anchor
            )
            params["max_output_tokens"] = effective_max

        kwargs: dict[str, Any] = {
            "model": self._model,
            "input": input_items,
            **params,
        }
        if instructions:
            kwargs["instructions"] = instructions
        if resp_tools:
            kwargs["tools"] = resp_tools

        start = time.monotonic()
        response: Response = self._client.responses.create(**kwargs)
        latency = time.monotonic() - start

        result = _parse_response(response, latency)
        # Per [[ADR-0012]]: anchor future estimates to this successful response.
        if result.prompt_tokens:
            anchor_msgs: list[dict[str, Any]] = []
            if instructions:
                anchor_msgs.append({"role": "system", "content": instructions})
            anchor_msgs.extend(input_items)
            self._anchor = BudgetAnchor(
                prompt_tokens=result.prompt_tokens,
                messages_chars=_count_message_chars(anchor_msgs),
            )
        return result


def _translate_messages(messages: list[dict[str, Any]]) -> tuple[str | None, list[dict[str, Any]]]:
    """Convert Chat Completions messages to Responses API input items.

    Returns (instructions, input_items) where instructions is extracted
    from system messages.
    """
    instructions: str | None = None
    input_items: list[dict[str, Any]] = []

    for msg in messages:
        role = msg.get("role")

        if role == "system":
            # System messages become the instructions parameter
            instructions = msg["content"]

        elif role == "user":
            input_items.append({"role": "user", "content": msg["content"]})

        elif role == "assistant":
            # Assistant text → message output item
            if msg.get("content"):
                input_items.append({
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": msg["content"]}],
                })

            # Assistant tool_calls → function_call output items
            for tc in msg.get("tool_calls", []):
                func = tc.get("function", {})
                input_items.append({
                    "type": "function_call",
                    "name": func.get("name", ""),
                    "call_id": tc.get("id", ""),
                    "arguments": func.get("arguments", ""),
                })

        elif role == "tool":
            # Tool results → function_call_output items
            input_items.append({
                "type": "function_call_output",
                "call_id": msg.get("tool_call_id", ""),
                "output": msg.get("content", ""),
            })

    return instructions, input_items


def _translate_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert Chat Completions tool definitions to Responses API format.

    Chat format:  {"type": "function", "function": {"name": ..., "description": ..., "parameters": ...}}
    Responses format: {"type": "function", "name": ..., "description": ..., "parameters": ...}
    """
    result = []
    for tool in tools:
        if tool.get("type") == "function":
            func = tool.get("function", {})
            result.append({
                "type": "function",
                "name": func.get("name", ""),
                "description": func.get("description", ""),
                "parameters": func.get("parameters", {}),
            })
        else:
            # Pass through unknown tool types
            result.append(tool)
    return result


def _parse_response(response: Response, latency: float) -> CallResult:
    """Extract text content and tool calls from a Responses API response."""
    text_parts: list[str] = []
    parsed_tool_calls: list[ToolCall] = []

    for item in response.output:
        if isinstance(item, ResponseOutputMessage):
            for content_block in item.content:
                if hasattr(content_block, "text"):
                    text_parts.append(content_block.text)
        elif isinstance(item, ResponseFunctionToolCall):
            parsed_tool_calls.append(
                ToolCall(
                    id=item.call_id,
                    function_name=item.name,
                    arguments=item.arguments,
                )
            )

    content = "\n".join(text_parts) if text_parts else None
    usage = response.usage

    # Per [[RFC-0002:C-PARSE]]: surface truncation reason from Responses API.
    stop_reason: str | None = None
    incomplete = getattr(response, "incomplete_details", None)
    if incomplete is not None:
        stop_reason = getattr(incomplete, "reason", None)
    if stop_reason is None:
        stop_reason = getattr(response, "status", None)

    return CallResult(
        content=content,
        tool_calls=parsed_tool_calls or None,
        prompt_tokens=usage.input_tokens if usage else 0,
        completion_tokens=usage.output_tokens if usage else 0,
        total_tokens=usage.total_tokens if usage else 0,
        latency_seconds=latency,
        stop_reason=stop_reason,
    )
