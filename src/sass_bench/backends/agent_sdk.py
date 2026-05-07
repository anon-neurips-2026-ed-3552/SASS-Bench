"""Claude Agent SDK backend. Runs the full agentic tool loop internally."""

from __future__ import annotations

import asyncio
import json
from sass_bench.log_ctx import log as _log
import shutil
import sys
import tempfile
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Callable, Coroutine

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ResultMessage,
    TextBlock,
    ToolUseBlock,
    create_sdk_mcp_server,
    query,
    tool,
)

from sass_bench.backends.base import CallResult
from sass_bench.sandbox import execute_python


# ---------------------------------------------------------------------------
# Generic tool-call collector — wraps any async MCP tool handler to capture
# inputs/outputs and log progress.  Adding a new tool requires only:
#   handler = collector.wrap("tool_name", raw_handler)
# ---------------------------------------------------------------------------

class ToolCallCollector:
    """Intercepts MCP tool calls to capture results for conversation logging.

    Results are buffered internally (not appended to the conversation log
    directly) because the SDK calls tool handlers before streaming the
    corresponding AssistantMessage.  Call ``build_ordered_log()`` after
    the run to produce a correctly ordered conversation.
    """

    def __init__(self) -> None:
        self._results: list[dict[str, Any]] = []
        self._managed_tools: set[str] = set()
        self._call_count = 0

    @property
    def managed_tools(self) -> frozenset[str]:
        return frozenset(self._managed_tools)

    def wrap(
        self,
        tool_name: str,
        handler: Callable[..., Coroutine],
    ) -> Callable[..., Coroutine]:
        """Return a wrapped handler that logs calls and buffers results."""
        self._managed_tools.add(tool_name)

        async def wrapped(args: dict[str, Any]) -> dict[str, Any]:
            self._call_count += 1
            n = self._call_count
            _log(f"    tool[{n}]: {tool_name}")

            start = time.monotonic()
            result = await handler(args)
            duration = time.monotonic() - start

            # Extract text content from MCP result
            text = "".join(
                b.get("text", "")
                for b in result.get("content", [])
                if b.get("type") == "text"
            )
            is_err = result.get("is_error", False)
            _log(f"    tool[{n}]: done ({'error' if is_err else 'ok'}, {duration:.1f}s)")

            self._results.append({
                "role": "tool",
                "tool_name": tool_name,
                "content": text,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "duration_seconds": round(duration, 3),
            })
            return result

        return wrapped

    def build_ordered_log(
        self,
        raw_log: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Reorder *raw_log* so each assistant tool-call is followed by its result.

        The SDK streams events in an order that puts tool results before
        their assistant messages.  This method fixes that by matching each
        assistant tool-call for a managed tool with the next buffered result.
        """
        # Partition into non-tool entries and a FIFO of tool results
        other: list[dict[str, Any]] = []
        for entry in raw_log:
            if entry.get("role") != "tool":
                other.append(entry)
            # tool entries are in self._results; skip any that leaked into raw_log

        result_queue: deque[dict[str, Any]] = deque(self._results)

        # MCP tools are named mcp__{server}__{tool}; extract the short name
        def _short_name(mcp_name: str) -> str:
            parts = mcp_name.split("__")
            return parts[-1] if len(parts) >= 3 else mcp_name

        ordered: list[dict[str, Any]] = []
        for entry in other:
            ordered.append(entry)
            # After an assistant message, insert tool results for managed calls
            if entry.get("role") == "assistant":
                for tc in entry.get("tool_calls", []):
                    func = tc.get("function", {}).get("name", "")
                    if _short_name(func) in self._managed_tools and result_queue:
                        tool_entry = result_queue.popleft()
                        # Backfill tool_call_id from the matched assistant tool call
                        tool_entry["tool_call_id"] = tc.get("id", "")
                        ordered.append(tool_entry)

        # Append any remaining results (shouldn't happen, but be safe)
        ordered.extend(result_queue)
        return ordered


# ---------------------------------------------------------------------------
# Tool factories — pure execution logic, no logging concerns.
# ---------------------------------------------------------------------------

def _make_execute_python_tool(
    timeout: int = 30,
    collector: ToolCallCollector | None = None,
):
    """Create an MCP tool wrapping our sandboxed Python executor."""

    async def _raw_handler(args: dict[str, Any]) -> dict[str, Any]:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None, lambda: execute_python(args.get("code", ""), timeout=timeout)
        )
        return {"content": [{"type": "text", "text": json.dumps(result)}]}

    handler = collector.wrap("execute_python", _raw_handler) if collector else _raw_handler

    return tool(
        "execute_python",
        (
            f"Execute a Python script in a sandboxed environment. "
            f"The script runs in a fresh process with no filesystem access, "
            f"no network access, a {timeout}-second timeout, and a 512 MB "
            f"memory limit. Returns stdout and stderr. Use this to perform "
            f"calculations, simulate instructions, or verify intermediate results."
        ),
        {"code": str},
    )(handler)


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------

class AgentSDKBackend:
    """Backend using the Claude Agent SDK for full-loop agentic evaluation.

    Unlike other backends that implement Backend.call() for single-turn use,
    this backend runs the entire multi-turn tool loop internally via the SDK.
    """

    def __init__(
        self,
        model: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> None:
        self._model = model
        self._params = params or {}

    def run_item(
        self,
        system_prompt: str,
        user_message: str,
        max_turns: int = 32,
        tool_timeout: int = 30,
        use_tools: bool = True,
    ) -> tuple[CallResult | None, list[dict[str, Any]] | None, str | None]:
        """Run a full evaluation item through the Agent SDK.

        Returns (result, conversation_log, error_type) matching the signature
        of _run_item_with_tools / _run_item_single_call in the pipeline.
        """
        return asyncio.run(
            self._run_item_async(system_prompt, user_message, max_turns, tool_timeout, use_tools)
        )

    async def _run_item_async(
        self,
        system_prompt: str,
        user_message: str,
        max_turns: int,
        tool_timeout: int,
        use_tools: bool,
    ) -> tuple[CallResult | None, list[dict[str, Any]] | None, str | None]:
        # Run CLI in an isolated temp directory to prevent data leakage
        # (e.g., CLAUDE.md auto-loading, project file access).
        tmpdir = tempfile.mkdtemp(prefix="sass-bench-agent-")

        try:
            return await self._run_agent(
                tmpdir, system_prompt, user_message, max_turns, tool_timeout, use_tools,
            )
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    async def _run_agent(
        self,
        cwd: str,
        system_prompt: str,
        user_message: str,
        max_turns: int,
        tool_timeout: int,
        use_tools: bool,
    ) -> tuple[CallResult | None, list[dict[str, Any]] | None, str | None]:
        raw_log: list[dict[str, Any]] = [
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

        allow_builtin = self._params.get("allow_builtin_tools", False)

        # When built-in tools are allowed, use Claude Code's default system
        # prompt (which describes all tools) and append our task instructions.
        # Otherwise, replace it entirely with our benchmark prompt.
        if allow_builtin:
            sys_prompt_opt: Any = {
                "type": "preset",
                "preset": "claude_code",
                "append": system_prompt,
            }
        else:
            sys_prompt_opt = system_prompt

        options = ClaudeAgentOptions(
            system_prompt=sys_prompt_opt,
            max_turns=max_turns,
            permission_mode="bypassPermissions",
            cwd=cwd,
        )

        if self._model:
            options.model = self._model

        # Extended thinking configuration from model.params
        thinking = self._params.get("thinking")
        if thinking is not None:
            options.thinking = thinking
        effort = self._params.get("effort")
        if effort is not None:
            options.effort = effort

        # Block all built-in tools except ToolSearch (needed for MCP tool discovery),
        # unless allow_builtin_tools is set in model params.
        if not allow_builtin:
            options.disallowed_tools = [
                "Read", "Write", "Edit", "Bash", "Glob", "Grep",
                "WebSearch", "WebFetch", "AskUserQuestion",
                "Agent", "LSP", "NotebookEdit",
            ]

        collector: ToolCallCollector | None = None
        if use_tools:
            collector = ToolCallCollector()
            py_tool = _make_execute_python_tool(
                timeout=tool_timeout, collector=collector,
            )
            server = create_sdk_mcp_server(
                name="eval",
                version="1.0.0",
                tools=[py_tool],
            )
            options.mcp_servers = {"eval": server}
            options.allowed_tools = ["mcp__eval__execute_python"]

        start = time.monotonic()
        final_result: ResultMessage | None = None

        try:
            async for message in query(prompt=user_message, options=options):
                if isinstance(message, AssistantMessage):
                    _append_assistant_to_log(message, raw_log)
                elif isinstance(message, ResultMessage):
                    final_result = message
        except Exception as e:
            latency = time.monotonic() - start
            raw_log.append({
                "role": "_error",
                "content": str(e),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            conversation_log = collector.build_ordered_log(raw_log) if collector else raw_log
            return None, conversation_log, "client_error"

        latency = time.monotonic() - start

        # Reorder log so assistant tool-calls precede their tool results
        conversation_log = collector.build_ordered_log(raw_log) if collector else raw_log

        if final_result is None:
            return None, conversation_log, "server_error"

        if final_result.is_error:
            return None, conversation_log, "server_error"

        # Extract metrics from ResultMessage.
        # The SDK splits input tokens across input_tokens (non-cached),
        # cache_creation_input_tokens, and cache_read_input_tokens.
        usage = final_result.usage or {}
        input_tokens = usage.get("input_tokens", 0)
        cache_creation = usage.get("cache_creation_input_tokens", 0)
        cache_read = usage.get("cache_read_input_tokens", 0)
        total_input = input_tokens + cache_creation + cache_read
        output_tokens = usage.get("output_tokens", 0)

        # Count tool calls from conversation log
        num_tool_calls = sum(
            len(msg.get("tool_calls", []))
            for msg in conversation_log
            if msg.get("role") == "assistant" and msg.get("tool_calls")
        )

        call_result = CallResult(
            content=final_result.result,
            tool_calls=None,
            prompt_tokens=total_input,
            completion_tokens=output_tokens,
            total_tokens=total_input + output_tokens,
            latency_seconds=latency,
            num_turns=final_result.num_turns,
            num_tool_calls=num_tool_calls,
        )

        # Per [[RFC-0002:C-TOOL-LOG]] section 2: aggregate counters
        # (total_*_tokens, num_turns, num_tool_calls) live at the raw-record
        # top level, not in _metadata. _metadata carries only backend-
        # specific instrumentation.
        # Per [[RFC-0002:C-AUDIT]]: record the agent's workspace root so the
        # offline audit can detect reads outside the sandbox tmpdir (P4).
        conversation_log.append({
            "role": "_metadata",
            "input_tokens_uncached": input_tokens,
            "cache_creation_input_tokens": cache_creation,
            "cache_read_input_tokens": cache_read,
            "duration_ms": final_result.duration_ms,
            "duration_api_ms": final_result.duration_api_ms,
            "total_cost_usd": final_result.total_cost_usd,
            "agent_workspace_root": cwd,
        })

        return call_result, conversation_log, None


def _append_assistant_to_log(
    message: AssistantMessage, log: list[dict[str, Any]]
) -> None:
    """Convert an AssistantMessage to conversation log entries.

    Tool results are captured by the ToolCallCollector, not here.
    Empty messages (no text, no tool calls) are skipped.
    """
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []

    for block in message.content:
        if isinstance(block, TextBlock):
            text_parts.append(block.text)
        elif isinstance(block, ToolUseBlock):
            tool_calls.append({
                "id": block.id,
                "type": "function",
                "function": {
                    "name": block.name,
                    "arguments": json.dumps(block.input) if isinstance(block.input, dict) else str(block.input),
                },
            })

    # Skip empty assistant messages
    if not text_parts and not tool_calls:
        return

    entry: dict[str, Any] = {
        "role": "assistant",
        "content": "\n".join(text_parts) if text_parts else None,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    if tool_calls:
        entry["tool_calls"] = tool_calls
    log.append(entry)
