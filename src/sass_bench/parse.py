"""Response parsing with lenient type coercion. Per [[RFC-0002:C-PARSE]], [[ADR-0013]]."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterator


@dataclass
class ParseResult:
    success: bool
    data: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    # Set when Tier 4 accepted a repaired candidate from a response whose
    # provider-reported stop_reason indicates output truncation
    # (max_tokens / length / length_exceeded). Per [[RFC-0002:C-PARSE]].
    truncation_flag: bool = False


def _coerce_int(val: Any) -> int | None:
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return int(val)
    if isinstance(val, str):
        val = val.strip()
        try:
            if val.startswith(("0x", "0X")):
                return int(val, 16)
            return int(val)
        except ValueError:
            return None
    return None


def coerce_register_values(values: list[Any]) -> list[int | None]:
    return [_coerce_int(v) for v in values]


# Per [[RFC-0002:C-PARSE]] Tier 0: the strip list is implementation policy
# and may grow without an RFC amendment as new template conventions appear.
_STRIP_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"<think>.*?</think>", re.DOTALL),
    re.compile(r"<｜[^｜]*｜>"),  # DeepSeek-family scaffolding (<｜DSML｜...｜>, etc.)
    re.compile(r"</?(?:parameter|invoke|tool_calls|tool_call)>"),
]

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```")

_TRUNCATION_STOP_REASONS = {
    "max_tokens", "length", "length_exceeded", "model_length", "max_output_tokens",
}


def parse_response(content: str, stop_reason: str | None = None) -> ParseResult:
    """Extract and validate a JSON object from model output.

    Implements the five-tier extraction pipeline specified in [[RFC-0002:C-PARSE]]:
      Tier 0 — strip known reasoning/tool-template tokens.
      Tier 1 — json.loads on the stripped content.
      Tier 2 — iterate fenced code blocks in reverse document order.
      Tier 3 — balanced-bracket scan, iterate in reverse document order.
      Tier 4 — json-repair with a schema gate on each Tier 2/3 candidate.

    Tiers 1–3 trust any returned dict; Tier 4 gates its output on a non-empty
    `checkpoints` or `outputs` key. Truncation flagging is active across all
    accepted results when stop_reason indicates output was cut off.
    """
    truncating = stop_reason in _TRUNCATION_STOP_REASONS
    stripped = _strip_wrappers(content).strip()

    # Tier 1: full content (Tier 0 already applied)
    data = _try_parse(stripped)
    if data is not None:
        return ParseResult(success=True, data=data, truncation_flag=truncating)

    # Tier 2: fenced blocks, reverse document order
    fenced = _FENCE_RE.findall(stripped)
    for body in reversed(fenced):
        data = _try_parse(body.strip())
        if data is not None:
            return ParseResult(success=True, data=data, truncation_flag=truncating)

    # Tier 3: balanced-bracket scan, reverse order
    balanced = list(_iter_balanced_braces(stripped))
    for span in reversed(balanced):
        data = _try_parse(span)
        if data is not None:
            return ParseResult(success=True, data=data, truncation_flag=truncating)

    # Tier 4: json-repair with schema gate on Tier 2/3 candidates
    candidates = list(reversed(fenced)) + [s for s in reversed(balanced) if s not in fenced]
    for cand in candidates:
        data = _try_repair(cand)
        if _passes_schema_gate(data):
            return ParseResult(success=True, data=data, truncation_flag=truncating)  # type: ignore[arg-type]

    return ParseResult(success=False, error="Failed to extract JSON from response")


def _strip_wrappers(content: str) -> str:
    for pat in _STRIP_PATTERNS:
        content = pat.sub("", content)
    return content


def _try_parse(s: str) -> dict[str, Any] | None:
    if not s:
        return None
    try:
        obj = json.loads(s)
    except (json.JSONDecodeError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def _iter_balanced_braces(content: str) -> Iterator[str]:
    """Yield top-level balanced `{...}` regions.

    The scan respects JSON string boundaries (unescaped `"`) and backslash
    escapes, so braces inside string literals are not counted toward depth.
    """
    depth = 0
    start: int | None = None
    in_string = False
    escape_next = False
    for i, c in enumerate(content):
        if escape_next:
            escape_next = False
            continue
        if in_string:
            if c == "\\":
                escape_next = True
            elif c == '"':
                in_string = False
            continue
        if c == '"':
            in_string = True
            continue
        if c == "{":
            if depth == 0:
                start = i
            depth += 1
        elif c == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    yield content[start : i + 1]
                    start = None


def _try_repair(s: str) -> dict[str, Any] | None:
    """Run json-repair on a candidate. Returns a dict or None on any failure."""
    if not s:
        return None
    try:
        from json_repair import repair_json
    except ImportError:
        return None
    try:
        obj = repair_json(s, return_objects=True)
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def _passes_schema_gate(data: Any) -> bool:
    """Per [[RFC-0002:C-PARSE]] Tier 4: require non-empty checkpoints or outputs.

    Repair libraries silently fill missing fields with null/empty defaults.
    This gate rejects trivially-filled objects that do not carry at least one
    of the expected top-level payload keys.
    """
    if not isinstance(data, dict):
        return False
    return bool(data.get("checkpoints")) or bool(data.get("outputs"))
