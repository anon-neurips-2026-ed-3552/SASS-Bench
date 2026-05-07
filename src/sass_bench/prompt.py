"""Prompt construction. Per [[RFC-0002:C-PROMPT]]."""

from __future__ import annotations

import json
import copy
from pathlib import Path
from typing import Any

# System prompt template paths, relative to project root.
_SYSTEM_PROMPT_PATH = Path("prompts/system.txt")
_TOOL_SYSTEM_PROMPT_PATH = Path("prompts/system_with_tools.txt")


def load_system_prompt(project_root: Path | None = None) -> str:
    """Load system prompt template from prompts/system.txt."""
    if project_root is None:
        # Walk up from this file to find project root (contains pixi.toml)
        p = Path(__file__).resolve().parent
        while p != p.parent:
            if (p / "pixi.toml").exists():
                project_root = p
                break
            p = p.parent
        if project_root is None:
            raise FileNotFoundError("Cannot locate project root (no pixi.toml found)")

    path = project_root / _SYSTEM_PROMPT_PATH
    if not path.exists():
        raise FileNotFoundError(f"System prompt template not found: {path}")
    return path.read_text().strip()


def load_tool_system_prompt(project_root: Path | None = None) -> str:
    """Load tool-use system prompt from prompts/system_with_tools.txt.

    Per [[RFC-0002:C-TOOL-PYTHON]]: separate template for tool-use conditions.
    """
    if project_root is None:
        p = Path(__file__).resolve().parent
        while p != p.parent:
            if (p / "pixi.toml").exists():
                project_root = p
                break
            p = p.parent
        if project_root is None:
            raise FileNotFoundError("Cannot locate project root (no pixi.toml found)")

    path = project_root / _TOOL_SYSTEM_PROMPT_PATH
    if not path.exists():
        raise FileNotFoundError(f"Tool system prompt template not found: {path}")
    return path.read_text().strip()


def strip_ground_truth(item: dict[str, Any]) -> dict[str, Any]:
    """Strip ground truth from a full-variant item to produce the agent variant.

    Per [[RFC-0001:C-ITEM-FORMAT]], removes checkpoints[].expected and
    expected_outputs.arrays[].data fields.
    """
    agent = copy.deepcopy(item)

    # Strip checkpoint expected values
    for cp in agent.get("checkpoints", []):
        cp.pop("expected", None)

    # Strip output array data
    outputs = agent.get("expected_outputs", {})
    for arr in outputs.get("arrays", {}).values():
        arr.pop("data", None)

    return agent


def build_user_message(item: dict[str, Any]) -> str:
    """Build the user message from a benchmark item (agent variant)."""
    return json.dumps(item, separators=(",", ":"))
