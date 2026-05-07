"""Tool definitions and condition-to-tool registry. Per [[RFC-0002:C-TOOL-PYTHON]]."""

from __future__ import annotations

import json
from typing import Any

from sass_bench.sandbox import execute_python


def make_execute_python_tool(timeout: int = 30) -> dict[str, Any]:
    """Build the execute_python tool definition with actual sandbox limits.

    Per [[RFC-0002:C-TOOL-PYTHON]]: tool description MUST reflect configured timeout.
    """
    return {
        "type": "function",
        "function": {
            "name": "execute_python",
            "description": (
                f"Execute a Python script in a sandboxed environment. "
                f"The script runs in a fresh process with no filesystem access, "
                f"no network access, a {timeout}-second timeout, and a 512 MB "
                f"memory limit. Returns stdout and stderr. Use this to perform "
                f"calculations, simulate instructions, or verify intermediate results."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python source code to execute.",
                    }
                },
                "required": ["code"],
            },
        },
    }


def get_tools_for_condition(condition: str, timeout: int = 30) -> list[dict[str, Any]]:
    """Return the tool definitions for a given evaluation condition.

    Per [[RFC-0002:C-TOOL-PYTHON]]: condition-to-tool mapping.
    """
    if condition == "llm-with-python":
        return [make_execute_python_tool(timeout)]
    # raw-llm and other conditions: no tools
    return []


def dispatch_tool_call(name: str, arguments: str, timeout: int = 30) -> str:
    """Execute a tool call and return the result as a JSON string.

    Per [[RFC-0002:C-TOOL-LOOP]] item 7: errors returned as content, not exceptions.
    """
    try:
        args = json.loads(arguments)
    except json.JSONDecodeError as e:
        return json.dumps({
            "status": "error",
            "stdout": "",
            "stderr": f"Invalid tool arguments: {e}",
            "duration_seconds": 0.0,
        })

    if name == "execute_python":
        code = args.get("code", "")
        result = execute_python(code, timeout=timeout)
        return json.dumps(result)

    return json.dumps({
        "status": "error",
        "stdout": "",
        "stderr": f"Unknown tool: {name}",
        "duration_seconds": 0.0,
    })
