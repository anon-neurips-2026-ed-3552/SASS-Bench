"""OpenAI Codex Agent SDK backend. Runs the full agentic tool loop via openai-codex-sdk.

Built-in tools (`shell`, `apply_patch`) are disabled per-invocation via a
synthesized `CODEX_HOME/config.toml`; the only execution path the agent has is
the `execute_python` tool exposed by `scripts/sass_bench_mcp_server.py`. This
matches the contract of [[ADR-0014]] and the agent-sdk backend's
`disallowed_tools` posture.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai_codex_sdk import (
    AgentMessageItem,
    Codex,
    CommandExecutionItem,
    ErrorItem,
    FileChangeItem,
    McpToolCallItem,
    ReasoningItem,
    ThreadOptions,
    TodoListItem,
    WebSearchItem,
)
from openai_codex_sdk.codex import CodexOptions

from sass_bench.backends.base import CallResult
from sass_bench.log_ctx import log as _log


_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_MCP_SERVER_SCRIPT = _PROJECT_ROOT / "scripts" / "sass_bench_mcp_server.py"
_SANDBOX_PYTHON = _PROJECT_ROOT / ".pixi" / "envs" / "default" / "bin" / "python"


class OpenAICodexBackend:
    """Backend using the OpenAI Codex Agent SDK for full-loop agentic evaluation.

    Like AgentSDKBackend, this runs the entire multi-turn tool loop internally.
    The agent's tool surface is restricted to a single MCP-injected
    `execute_python` sandbox; Codex's `shell` and `apply_patch` tools are
    disabled. `local_shell` and built-in file-read tools cannot be disabled
    today (Codex issue #6049) — those are caught post-hoc by the audit
    described in [[RFC-0002:C-AUDIT]].
    """

    def __init__(
        self,
        base_url: str | None,
        api_key: str,
        model: str,
        params: dict[str, Any] | None = None,
    ) -> None:
        self._model = model
        self._params = params or {}
        # The Codex CLI handles its own auth (ChatGPT login via ~/.codex/auth.json
        # or device-code flow); only override when the caller explicitly provides
        # a non-empty base_url + api_key pair pointing at a drop-in endpoint.
        self._user_base_url = base_url or None
        self._user_api_key = api_key or None

    def _web_search_setting(self) -> str:
        """Return the TOML-encoded value for the top-level `web_search` key.

        Default: ``"disabled"`` so the agent gets no extra capability over
        non-codex backends. Configs that want web access set
        ``web_search = true`` (alias for ``"cached"``), ``"cached"``, or
        ``"live"`` in [model.params].
        """
        v = self._params.get("web_search")
        if v is None or v is False:
            return '"disabled"'
        if v is True:
            return '"cached"'
        if isinstance(v, str) and v in ("disabled", "cached", "live"):
            return f'"{v}"'
        raise ValueError(f"invalid web_search value in params: {v!r}")

    def run_item(
        self,
        system_prompt: str,
        user_message: str,
        max_turns: int = 32,
        tool_timeout: int = 30,
        use_tools: bool = True,
    ) -> tuple[CallResult | None, list[dict[str, Any]] | None, str | None]:
        """Run a full evaluation item through the Codex Agent SDK."""
        return asyncio.run(
            self._run_async(system_prompt, user_message, max_turns, tool_timeout, use_tools)
        )

    async def _run_async(
        self,
        system_prompt: str,
        user_message: str,
        max_turns: int,
        tool_timeout: int,
        use_tools: bool,
    ) -> tuple[CallResult | None, list[dict[str, Any]] | None, str | None]:
        workspace = tempfile.mkdtemp(prefix="sass-bench-codex-")
        codex_home = tempfile.mkdtemp(prefix="sass-bench-codex-home-")
        try:
            effort = self._params.get("reasoning_effort") or self._params.get("effort")
            self._populate_codex_home(codex_home, use_tools, tool_timeout, system_prompt, effort)
            return await self._run_in_workspace(
                workspace, codex_home, system_prompt, user_message, use_tools,
            )
        finally:
            shutil.rmtree(workspace, ignore_errors=True)
            shutil.rmtree(codex_home, ignore_errors=True)

    def _populate_codex_home(
        self,
        codex_home: str,
        use_tools: bool,
        tool_timeout: int,
        system_prompt: str,
        effort: str | None = None,
    ) -> None:
        """Generate a per-item CODEX_HOME with auth + restrictive config.toml.

        The benchmark's system prompt is written to ``instructions.md`` and
        wired in via ``model_instructions_file`` so it fully replaces Codex's
        built-in agent prompt. ``include_apps_instructions = false`` and
        ``include_permissions_instructions = false`` suppress the
        coding-agent boilerplate that Codex would otherwise prepend.
        """
        # Carry forward the user's ChatGPT auth so the spawned codex can talk
        # to OpenAI without a fresh device-code flow per item.
        host_auth = Path.home() / ".codex" / "auth.json"
        if host_auth.exists():
            os.symlink(host_auth, Path(codex_home) / "auth.json")

        instructions_path = Path(codex_home) / "instructions.md"
        instructions_path.write_text(system_prompt)

        # Top-level keys MUST precede any [section] in TOML; otherwise
        # codex parses sandbox_mode under [features] and rejects it as
        # `invalid type: string "read-only", expected a boolean`.
        config_lines = [
            "# Generated per-item by OpenAICodexBackend; do not edit.",
            "# Replaces Codex's default coding-agent prompt with our SASS",
            "# simulator instructions, disables built-in tools, and registers",
            "# the sass_bench MCP server as the sole execution path.",
            "",
            f'model_instructions_file = "{instructions_path}"',
            "include_apps_instructions = false",
            "include_permissions_instructions = false",
            "",
            # Codex's bwrap-backed sandbox requires user-namespace privileges
            # we don't have on this host; any mode below danger-full-access
            # fails to launch and cancels MCP tool calls. Our isolation comes
            # from (a) shell_tool disabled, (b) execute_python being the only
            # MCP tool we register, and (c) the post-hoc cheat audit.
            'sandbox_mode = "danger-full-access"',
            "include_apply_patch_tool = false",
            # Codex CLI ships first-party web_search enabled by default for
            # gpt-5.x via the user's ChatGPT entitlement. None of the
            # `[features]`, `disabled_tools`, or `[tools]` knobs the docs
            # mention actually take effect; the only working override is
            # the top-level string `web_search = "disabled"|"cached"|"live"`.
            # Verified empirically against codex 0.124.0.
            # Default to disabled for fair cross-model comparison (other
            # backends have no web access). Opt in via `web_search = true`
            # or `web_search = "live"` in [model.params].
            f'web_search = {self._web_search_setting()}',
        ]
        # The pinned openai-codex-sdk pins ModelReasoningEffort to a Literal
        # of {minimal,low,medium,high}, so values like "xhigh" — which the
        # Codex CLI accepts — are rejected by ThreadOptions client-side.
        # Set the effort via config.toml instead, which the CLI honours.
        if effort:
            config_lines.append(f'model_reasoning_effort = "{effort}"')
        config_lines.extend([
            "",
            "[features]",
            "shell_tool = false",
            "",
        ])
        if use_tools:
            config_lines.extend([
                "[mcp_servers.sass_bench]",
                f'command = "{_SANDBOX_PYTHON}"',
                f'args = ["{_MCP_SERVER_SCRIPT}"]',
                'enabled_tools = ["execute_python"]',
                f'startup_timeout_sec = 10',
                "",
                "[mcp_servers.sass_bench.env]",
                f'PYTHONPATH = "{_PROJECT_ROOT / "src"}"',
            ])
        Path(codex_home, "config.toml").write_text("\n".join(config_lines))

    async def _run_in_workspace(
        self,
        cwd: str,
        codex_home: str,
        system_prompt: str,
        user_message: str,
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

        # The benchmark's system prompt is wired into Codex via
        # model_instructions_file; the user turn carries only the item payload.
        # model_reasoning_effort is set in config.toml (see _populate_codex_home)
        # to bypass the SDK's overly restrictive Literal validation.

        thread_opts = ThreadOptions(
            model=self._model,
            sandbox_mode="danger-full-access",
            working_directory=cwd,
            skip_git_repo_check=True,
            approval_policy="never",
            network_access_enabled=False,
            web_search_enabled=False,
        )

        # CodexOptions.env REPLACES the subprocess env (does not merge), so we
        # must forward PATH/HOME and any auth-related variables explicitly.
        env = {
            "CODEX_HOME": codex_home,
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": os.environ.get("HOME", str(Path.home())),
            "USER": os.environ.get("USER", ""),
            "LANG": os.environ.get("LANG", "C.UTF-8"),
            "TERM": os.environ.get("TERM", "xterm"),
        }
        for key in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_ORG_ID"):
            if key in os.environ:
                env[key] = os.environ[key]
        codex_options_kwargs: dict[str, Any] = {"env": env}
        if self._user_base_url:
            codex_options_kwargs["base_url"] = self._user_base_url
            codex_options_kwargs["api_key"] = self._user_api_key
        codex = Codex(CodexOptions(**codex_options_kwargs))
        thread = codex.start_thread(thread_opts)

        start = time.monotonic()
        try:
            turn = await thread.run(user_message)
        except Exception as e:
            _log(f"    codex error: {e}")
            raw_log.append({
                "role": "_error",
                "content": str(e),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            return None, raw_log, "client_error"

        latency = time.monotonic() - start

        # Walk items in order, building a conversation log analogous to the
        # agent-sdk backend's layout.
        num_tool_calls = 0
        for item in turn.items:
            if isinstance(item, AgentMessageItem):
                raw_log.append({
                    "role": "assistant",
                    "content": item.text,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
            elif isinstance(item, ReasoningItem):
                raw_log.append({
                    "role": "assistant",
                    "content": None,
                    "thinking_blocks": [{"type": "thinking", "thinking": item.text}],
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
            elif isinstance(item, CommandExecutionItem):
                num_tool_calls += 1
                raw_log.append({
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": item.id,
                        "type": "function",
                        "function": {
                            "name": "shell",
                            "arguments": json.dumps({"command": item.command}),
                        },
                    }],
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
                raw_log.append({
                    "role": "tool",
                    "tool_call_id": item.id,
                    "tool_name": "shell",
                    "content": item.aggregated_output or "",
                    "exit_code": item.exit_code,
                    "status": str(item.status),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
            elif isinstance(item, McpToolCallItem):
                num_tool_calls += 1
                tool_name = f"{item.server}.{item.tool}"
                raw_log.append({
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": item.id,
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "arguments": item.arguments or "",
                        },
                    }],
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
                # Both item.result (McpToolCallResult) and item.error
                # (McpToolCallError) are pydantic models, not JSON-serializable
                # as-is. Dump each through the pydantic layer.
                def _dump(obj: Any) -> str:
                    if obj is None:
                        return ""
                    if hasattr(obj, "model_dump"):
                        return json.dumps(obj.model_dump(mode="json"))
                    return str(obj)
                content: str
                if item.result is not None:
                    content = _dump(item.result)
                elif item.error is not None:
                    content = _dump(item.error)
                else:
                    content = ""
                raw_log.append({
                    "role": "tool",
                    "tool_call_id": item.id,
                    "tool_name": tool_name,
                    "content": content,
                    "status": str(item.status),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
            elif isinstance(item, FileChangeItem):
                # Per [[RFC-0002:C-AUDIT]]: file changes reveal the path the
                # agent read or wrote — must be captured for audit.
                raw_log.append({
                    "role": "tool",
                    "tool_call_id": item.id,
                    "tool_name": "file_change",
                    "content": json.dumps(item.model_dump(mode="json")),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
            elif isinstance(item, WebSearchItem):
                raw_log.append({
                    "role": "tool",
                    "tool_call_id": item.id,
                    "tool_name": "web_search",
                    "content": json.dumps(item.model_dump(mode="json")),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
            elif isinstance(item, TodoListItem):
                raw_log.append({
                    "role": "_codex_todo",
                    "content": json.dumps(item.model_dump(mode="json")),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
            elif isinstance(item, ErrorItem):
                raw_log.append({
                    "role": "_error",
                    "content": item.message,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })

        usage = turn.usage
        prompt_tokens = (usage.input_tokens if usage else 0) + (getattr(usage, "cached_input_tokens", 0) if usage else 0)
        completion_tokens = usage.output_tokens if usage else 0

        # num_turns: count of assistant messages with non-null content.
        num_turns = sum(
            1 for m in raw_log
            if m.get("role") == "assistant" and m.get("content")
        )

        call_result = CallResult(
            content=turn.final_response or "",
            tool_calls=None,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_seconds=latency,
            num_turns=num_turns,
            num_tool_calls=num_tool_calls,
        )

        # Per [[RFC-0002:C-TOOL-LOG]] section 2: aggregate counters live at
        # the raw-record top level. _metadata carries only backend-specific
        # instrumentation.
        # Per [[RFC-0002:C-AUDIT]]: record workspace root so the offline
        # audit can detect reads outside the agent's sandbox tmpdir (P4).
        raw_log.append({
            "role": "_metadata",
            "thread_id": thread.id,
            "agent_workspace_root": cwd,
            "codex_home": codex_home,
        })

        return call_result, raw_log, None
