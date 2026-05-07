"""Shared logging context for per-item prefix in parallel mode. Per [[ADR-0009]]."""
from __future__ import annotations
import contextvars
import sys

# asyncio ContextVar: each coroutine task gets its own copy.
# pipeline._worker sets this before dispatching; all downstream code reads it.
item_log_prefix: contextvars.ContextVar[str] = contextvars.ContextVar(
    "item_log_prefix", default=""
)


def log(msg: str) -> None:
    """Print msg to stderr with the current item ID prefix (if set)."""
    prefix = item_log_prefix.get()
    print(f"{prefix}{msg}", file=sys.stderr)
