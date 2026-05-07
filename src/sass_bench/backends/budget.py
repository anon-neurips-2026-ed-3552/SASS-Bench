"""Dynamic per-call max_tokens capping against the model context window.

Per [[ADR-0012]]: each backend caps `max_tokens` using an estimate of the
current prompt size so that `prompt_tokens + max_tokens <= context_window`
is never violated. Estimation uses the last successful response's
`prompt_tokens` as an anchor plus a char/4 heuristic for content added since.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any


# Safety margin absorbs char/4 estimation error. 1024 proved insufficient on
# GLM-5.1 host at 140k+ prompts (numeric-heavy tool_result JSON tokenizes at
# ~3 chars/token, underestimating the real count by ~3%, worth ~4000 tokens).
# 8192 gives ample headroom across providers without materially reducing
# usable output budget in normal ranges.
SAFETY_MARGIN_TOKENS = 8192
MIN_OUTPUT_TOKENS = 512
CHARS_PER_TOKEN = 4


class ContextExhaustedError(Exception):
    """Raised when the remaining budget after capping falls below MIN_OUTPUT_TOKENS.

    Classified as a non-retryable client error per [[RFC-0002:C-CALL]]: retrying
    the same conversation will not free up context.
    """


@dataclass
class BudgetAnchor:
    """Latest successful call's (prompt_tokens, messages_char_count) pair.

    Tracked per backend instance. Used to anchor next-turn estimates.
    """

    prompt_tokens: int
    messages_chars: int


def _count_message_chars(messages: list[dict[str, Any]]) -> int:
    """Rough character count across a messages list.

    Stringifies non-string content so tool results / content-block lists
    contribute their JSON length — matches what the provider wire format
    will carry.
    """
    total = 0
    for msg in messages:
        for v in msg.values():
            if isinstance(v, str):
                total += len(v)
            elif v is None:
                continue
            else:
                total += len(json.dumps(v, default=str))
    return total


def estimate_prompt_tokens(
    messages: list[dict[str, Any]], anchor: BudgetAnchor | None
) -> int:
    """Estimate prompt_tokens for the next call.

    When the conversation has grown since the last anchor, use
    `anchor.prompt_tokens + ceil(added_chars / 4)`. Otherwise (new item
    or conversation shrank) fall back to `ceil(total_chars / 4)`.
    """
    current_chars = _count_message_chars(messages)
    if anchor is not None and current_chars >= anchor.messages_chars:
        added = current_chars - anchor.messages_chars
        return anchor.prompt_tokens + math.ceil(added / CHARS_PER_TOKEN)
    return math.ceil(current_chars / CHARS_PER_TOKEN)


def cap_max_tokens(
    messages: list[dict[str, Any]],
    configured_max: int,
    context_window: int | None,
    anchor: BudgetAnchor | None,
) -> int:
    """Return the effective max_tokens that keeps prompt+output within context.

    When `context_window` is None, this is a no-op (returns `configured_max`).
    Raises `ContextExhaustedError` when remaining budget would be below the
    minimum output floor.
    """
    if context_window is None:
        return configured_max
    est_prompt = estimate_prompt_tokens(messages, anchor)
    remaining = context_window - est_prompt - SAFETY_MARGIN_TOKENS
    if remaining < MIN_OUTPUT_TOKENS:
        raise ContextExhaustedError(
            f"context exhausted: estimated prompt={est_prompt}, "
            f"context_window={context_window}, remaining={max(remaining, 0)} "
            f"(< MIN_OUTPUT_TOKENS={MIN_OUTPUT_TOKENS})"
        )
    return min(configured_max, remaining)
