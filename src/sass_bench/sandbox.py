"""Sandboxed Python execution. Per [[RFC-0002:C-TOOL-SANDBOX]]."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

# Per [[RFC-0002:C-TOOL-SANDBOX]]: max output sizes before truncation.
_MAX_STDOUT = 50_000
_MAX_STDERR = 10_000

# The wrapper script runs inside the subprocess. It sets up restrictions
# then executes user code delivered via stdin.
# Per [[RFC-0002:C-TOOL-SANDBOX]]: code delivery via stdin (item 8).
_WRAPPER_TEMPLATE = textwrap.dedent('''\
    import sys
    import resource
    import builtins

    # --- Resource limits (item 6) ---
    _MEM = 512 * 1024 * 1024
    _CPU = {timeout}
    try:
        resource.setrlimit(resource.RLIMIT_AS, (_MEM, _MEM))
    except (ValueError, OSError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (_CPU, _CPU))
    except (ValueError, OSError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
    except (ValueError, OSError):
        pass

    # --- Pre-import allowed modules (item 7) ---
    import struct, math, decimal, fractions, array
    import itertools, functools, collections, re, json
    import hashlib, bisect, heapq, operator
    import enum, dataclasses, typing, copy

    # --- Import blocker (items 2, 3, 4) ---
    _BLOCKED = frozenset({{
        'os', 'pathlib', 'shutil', 'glob', 'tempfile', 'subprocess',
        'importlib', 'linecache', 'codecs', 'code', 'codeop',
        'socket', 'http', 'urllib', 'requests', 'httpx', 'aiohttp',
        'ftplib', 'smtplib', 'xmlrpc',
        'ctypes', 'cffi', 'signal', 'gc', '_thread',
    }})

    from importlib.abc import MetaPathFinder

    class _ImportBlocker(MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            top = fullname.split('.')[0]
            if top in _BLOCKED:
                raise ImportError(f"Module '{{fullname}}' is not allowed in the sandbox")
            return None

    sys.meta_path.insert(0, _ImportBlocker())

    # Remove blocked modules from sys.modules so re-import is caught by blocker
    for _mod_name in list(sys.modules):
        _top = _mod_name.split('.')[0]
        if _top in _BLOCKED:
            del sys.modules[_mod_name]

    # --- Block builtins.open (item 2) ---
    def _blocked_open(*args, **kwargs):
        raise PermissionError("File access is not allowed in the sandbox")

    builtins.open = _blocked_open

    # Also patch io.open and io.FileIO if io is cached
    _io = sys.modules.get('io')
    if _io:
        _io.open = _blocked_open
        if hasattr(_io, 'FileIO'):
            _io.FileIO = type('FileIO', (), {{'__init__': lambda *a, **k: (_ for _ in ()).throw(PermissionError("File access is not allowed"))}})

    # --- Execute user code ---
    _user_code = {code_repr}
    exec(compile(_user_code, '<sandbox>', 'exec'))
''')


def _check_unshare_available() -> bool:
    """Test if unshare --net works on this system (cached)."""
    if not hasattr(_check_unshare_available, "_result"):
        if shutil.which("unshare") is None:
            _check_unshare_available._result = False
        else:
            try:
                r = subprocess.run(
                    ["unshare", "--net", "--map-root-user", sys.executable, "-c", ""],
                    capture_output=True,
                    timeout=5,
                )
                _check_unshare_available._result = r.returncode == 0
            except (OSError, subprocess.TimeoutExpired):
                _check_unshare_available._result = False
    return _check_unshare_available._result


def _run_subprocess(
    input_bytes: bytes, timeout: int, env: dict[str, str]
) -> subprocess.CompletedProcess | None:
    """Run Python in a subprocess, with optional network isolation.

    Returns None on timeout. Per [[RFC-0002:C-TOOL-SANDBOX]] item 3,
    network isolation via unshare is SHOULD, not MUST.
    """
    python = sys.executable
    if _check_unshare_available():
        cmd = ["unshare", "--net", "--map-root-user", python, "-"]
    else:
        cmd = [python, "-"]

    try:
        return subprocess.run(
            cmd,
            input=input_bytes,
            capture_output=True,
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return None


def execute_python(code: str, timeout: int = 30) -> dict:
    """Execute a Python script in a sandboxed subprocess.

    Returns a dict with status, stdout, stderr, duration_seconds per
    [[RFC-0002:C-TOOL-PYTHON]] tool result format.
    """
    # Build the wrapper script with the user code embedded
    wrapper = _WRAPPER_TEMPLATE.format(
        timeout=timeout,
        code_repr=repr(code),
    )

    # Include Python's bin dir in PATH so the subprocess can find shared libs
    python_bin = str(Path(sys.executable).parent)
    env = {"PATH": f"{python_bin}:/usr/bin:/bin", "HOME": "/tmp", "LANG": "C.UTF-8"}

    start = time.monotonic()
    result = _run_subprocess(wrapper.encode("utf-8"), timeout, env)

    if result is None:
        duration = time.monotonic() - start
        return {
            "status": "timeout",
            "stdout": "",
            "stderr": f"Execution timed out after {timeout} seconds",
            "duration_seconds": round(duration, 3),
        }

    duration = time.monotonic() - start
    stdout = result.stdout.decode("utf-8", errors="replace")
    stderr = result.stderr.decode("utf-8", errors="replace")

    # Truncate per [[RFC-0002:C-TOOL-PYTHON]]
    if len(stdout) > _MAX_STDOUT:
        stdout = stdout[:_MAX_STDOUT] + "\n... (truncated)"
    if len(stderr) > _MAX_STDERR:
        stderr = stderr[:_MAX_STDERR] + "\n... (truncated)"

    status = "success" if result.returncode == 0 else "error"

    return {
        "status": status,
        "stdout": stdout,
        "stderr": stderr,
        "duration_seconds": round(duration, 3),
    }
