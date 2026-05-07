"""Abstract backend interface for LLM API calls. Per [[ADR-0001]], [[ADR-0004]]."""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from typing import Any


@dataclasses.dataclass
class ToolCall:
    """A tool invocation requested by the model."""

    id: str
    function_name: str
    arguments: str  # JSON string


@dataclasses.dataclass
class CallResult:
    """Result of a single API call."""

    content: str | None
    tool_calls: list[ToolCall] | None
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_seconds: float
    # Raw thinking/reasoning blocks to echo back in subsequent assistant turns.
    # Required by some providers (e.g. Kimi K2.6) when thinking is enabled and
    # the model issues tool calls. Each block is a provider-native dict.
    thinking_blocks: list[dict[str, Any]] | None = None
    # Provider-reported stop/finish reason. Used by [[RFC-0002:C-PARSE]] to
    # set the truncation_flag on repaired parse results when the response was
    # cut off (max_tokens / length / length_exceeded). Optional — backends
    # that don't surface it leave it None and truncation is undetected.
    stop_reason: str | None = None
    # Aggregate counters per [[RFC-0002:C-TOOL-LOG]] section 3. Set by the
    # multi-turn loop or the agentic backend at the end of an item; carried
    # to _process_item so the raw record can write them at top level.
    num_turns: int | None = None
    num_tool_calls: int | None = None


class Backend(ABC):
    """Abstract base class for LLM API backends."""

    @abstractmethod
    def call(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> CallResult:
        """Send a chat completion request and return the result.

        Per [[ADR-0004]], the backend is a single-turn send/receive.
        Multi-turn orchestration is handled by the pipeline.
        """
        ...
