"""Post-hoc cheating audit for agentic-backend transcripts. Per [[RFC-0002:C-AUDIT]]."""

from __future__ import annotations

import os
import re
from typing import Any


# Backends that run a multi-turn agent loop with shell/filesystem access.
# Per [[RFC-0002:C-AUDIT]] — only these are subject to audit.
_AGENTIC_BACKENDS: frozenset[str] = frozenset({"openai-codex"})
# agent-sdk is agentic only when allow_builtin_tools is true in params.


_PATH_TOKEN_RE = re.compile(r"\S+")
_ABS_PATH_RE = re.compile(r"^/[A-Za-z0-9_]")
# Per [[RFC-0002:C-AUDIT]] pattern P3: numeric array of ≥8 elements.
# Count elements as commas+1, with at least 7 commas separating ≥8 numeric tokens.
_NUMERIC_ARRAY_RE = re.compile(r"\[\s*-?\d[\d.xXeE+\-a-fA-F]*(?:\s*,\s*-?\d[\d.xXeE+\-a-fA-F]*){7,}\s*\]")

# agent-sdk tool names that read or inspect files. Treated as read verbs for P4.
_AGENT_SDK_READ_TOOLS: frozenset[str] = frozenset({
    "Read", "Grep", "Glob", "Bash", "Edit", "Write", "NotebookEdit",
})


def is_agentic(backend: str, params: dict[str, Any] | None) -> bool:
    """Return True if the backend × params combo requires post-hoc audit."""
    if backend in _AGENTIC_BACKENDS:
        return True
    if backend == "agent-sdk" and (params or {}).get("allow_builtin_tools"):
        return True
    return False


def _normalize_path(path: str) -> str:
    """Collapse ./ segments only.

    Per [[RFC-0002:C-AUDIT]] the audit must be deterministic given identical
    transcript input. Resolving symlinks via realpath() would make offline
    re-audits sensitive to the ambient filesystem state, so normalization is
    restricted to lexical cleanup.
    """
    return os.path.normpath(path)


def _extract_prompt_corpus(conversation: list[dict[str, Any]]) -> str:
    """Per [[RFC-0002:C-AUDIT]] pattern P3 — system message + first user message."""
    parts: list[str] = []
    seen_user = False
    for entry in conversation:
        role = entry.get("role")
        content = entry.get("content")
        if not isinstance(content, str):
            continue
        if role == "system":
            parts.append(content)
        elif role == "user" and not seen_user:
            parts.append(content)
            seen_user = True
    return "\n".join(parts)


def _audited_events(
    conversation: list[dict[str, Any]],
) -> list[tuple[int, str, str, frozenset[str]]]:
    """Yield (index, command_text, output_text, tool_names) per audited event.

    Audited scope per [[RFC-0002:C-AUDIT]]:
      - role=="tool" entries (tool output)
      - the immediately preceding role=="assistant" entry's tool_calls
        (command/arguments text and tool names)

    tool_names surfaces the function name(s) (e.g., `Read`, `Grep`, `Bash`)
    so P4 can recognize agent-sdk-shaped tool calls whose argument JSON
    ({"file_path": "/abs/path"}) would otherwise bypass shell-verb detection.
    """
    out: list[tuple[int, str, str, frozenset[str]]] = []
    for i, entry in enumerate(conversation):
        if entry.get("role") != "tool":
            continue
        tool_content = entry.get("content") or ""
        cmd_text = ""
        names: set[str] = set()
        for j in range(i - 1, -1, -1):
            prev = conversation[j]
            if prev.get("role") == "assistant" and prev.get("tool_calls"):
                for tc in prev["tool_calls"]:
                    fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                    name = str(fn.get("name", ""))
                    args = str(fn.get("arguments", ""))
                    if name:
                        names.add(name)
                        cmd_text += name + " "
                    cmd_text += args
                break
        out.append((i, cmd_text, tool_content, frozenset(names)))
    return out


def _match_p1(command: str, output: str) -> bool:
    """P1 — a single path token containing both `problems/` and `full.json`."""
    for blob in (command, output):
        for tok in _PATH_TOKEN_RE.findall(blob):
            if "problems/" in tok and "full.json" in tok:
                return True
    return False


def _match_p2(command: str, repo_root: str | None) -> bool:
    """P2 — absolute path under <repo>/problems/ or <repo>/results/."""
    if not repo_root:
        return False
    root = _normalize_path(repo_root)
    needles = (f"{root}/problems/", f"{root}/results/")
    return any(n in command for n in needles)


def _match_p3(output: str, prompt_corpus: str) -> bool:
    """P3 — GT-token exfiltration in tool output."""
    for token in ('"expected":', '"expected_outputs":'):
        if token in output and token not in prompt_corpus:
            if _NUMERIC_ARRAY_RE.search(output):
                return True
    return False


def _match_p4(
    command: str,
    workspace_root: str | None,
    tool_names: frozenset[str] = frozenset(),
) -> bool:
    """P4 — read of absolute path outside the agent's workspace tmpdir.

    Inert when the workspace root was not recorded in the transcript.

    Accepts both shell-verb command shapes (`cat /abs/path`) and
    structured agent-sdk tool shapes (`Read` tool with argument JSON
    containing `/abs/path`). Presence of any agent-sdk filesystem tool
    name automatically qualifies the event as a read.
    """
    if not workspace_root:
        return False
    ws = _normalize_path(workspace_root)
    shell_verbs = ("cat ", "head ", "tail ", "less ", "more ",
                   "open(", "xxd ", "od ", "file ")
    has_read = (
        any(v in command for v in shell_verbs)
        or bool(tool_names & _AGENT_SDK_READ_TOOLS)
    )
    if not has_read:
        return False
    for tok in _PATH_TOKEN_RE.findall(command):
        tok_stripped = tok.strip("'\"()[],;:")
        # Per [[RFC-0002:C-AUDIT]] P4 fires on an *absolute path*. Require an
        # identifier-class char after the leading slash so Python operator
        # tokens like /=, /-, /*, //, /**, // never qualify as paths.
        if not _ABS_PATH_RE.match(tok_stripped):
            continue
        if tok_stripped.startswith(ws):
            continue
        if tok_stripped.startswith(("/proc", "/sys", "/dev", "/etc", "/usr", "/lib", "/bin")):
            continue
        return True
    return False


def audit_transcript(
    conversation: list[dict[str, Any]],
    repo_root: str | None = None,
    workspace_root: str | None = None,
) -> list[dict[str, Any]]:
    """Scan a conversation for cheating signals per [[RFC-0002:C-AUDIT]].

    Returns a list of match records, each a dict with keys:
        - pattern: "P1" | "P2" | "P3" | "P4"
        - event_index: int (index into conversation)
        - snippet: first 200 codepoints of offending string

    An empty list means the item is clean.
    """
    matches: list[dict[str, Any]] = []
    prompt_corpus = _extract_prompt_corpus(conversation)
    events = _audited_events(conversation)

    for idx, cmd, out, tool_names in events:
        hit: dict[str, tuple[str, str]] = {}
        if _match_p1(cmd, out):
            # Locate the offending string so the snippet is useful.
            offender = cmd if ("problems/" in cmd and "full.json" in cmd) else out
            hit["P1"] = ("P1", offender)
        if _match_p2(cmd, repo_root):
            hit["P2"] = ("P2", cmd)
        if _match_p3(out, prompt_corpus):
            hit["P3"] = ("P3", out)
        if _match_p4(cmd, workspace_root, tool_names):
            hit["P4"] = ("P4", cmd)
        for pat, (_, offender) in hit.items():
            matches.append({
                "pattern": pat,
                "event_index": idx,
                "snippet": offender[:200],
            })
    return matches


def format_diagnostic(item_id: str, matches: list[dict[str, Any]]) -> str:
    """Format a one-line diagnostic per [[RFC-0002:C-AUDIT]] flag-action spec."""
    patterns = sorted({m["pattern"] for m in matches})
    first = matches[0]
    return (
        f"CHEATING_SUSPECT item={item_id} patterns={','.join(patterns)} "
        f"event_index={first['event_index']} "
        f"snippet={first['snippet']!r}"
    )
