"""Run configuration loading and validation. Per [[RFC-0002:C-CONFIG]]."""

from __future__ import annotations

import os
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    name: str
    backend: str
    base_url: str
    api_key_env: str
    params: dict[str, Any] = field(default_factory=dict)
    # Per [[ADR-0012]]: total input+output ceiling of the model in tokens.
    # When set, backends dynamically cap max_tokens so prompt+output fit within
    # this window. Optional — when None, behaves as before (raw max_tokens).
    context_window: int | None = None


# Per [[RFC-0001:C-EVAL]]: recognized evaluation conditions.
VALID_CONDITIONS = {"raw-llm", "llm-with-python"}


@dataclass
class RunConfig:
    condition: str
    corpus_dir: Path
    ground_truth_dir: Path
    output_dir: Path
    max_turns: int = 32
    tool_timeout_seconds: int = 30
    workers: int = 1  # Per [[ADR-0009]]: concurrent worker count for parallel item execution
    # Optional knowledge-injection primer: path (relative to project root) to a
    # text/markdown file appended to the system prompt for every item in the run.
    # Used for the knowledge-injection ablation: same prompt + corpus + scoring,
    # only the primer changes. None disables injection (default).
    knowledge_primer: Path | None = None


@dataclass
class Config:
    model: ModelConfig
    run: RunConfig

    def resolve_api_key(self) -> str:
        """Read API key from the environment variable specified by api_key_env.

        Returns an empty string when the env var is unset; some backends
        (e.g. openai-codex) authenticate via a CLI-managed token store and
        do not require an API key at all.
        """
        return os.environ.get(self.model.api_key_env, "")


_REQUIRED_MODEL = {"name", "api_key_env"}
_REQUIRED_RUN = {"condition", "corpus_dir", "ground_truth_dir", "output_dir"}

_BACKEND_DEFAULTS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "openai-responses": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",  # Per [[ADR-0005]]
    "agent-sdk": "",  # Agent SDK manages its own API connection
    "openai-codex": "",  # Codex SDK defaults to OpenAI's endpoint; override via base_url
}


def load_config(path: str | Path) -> Config:
    """Load and validate a TOML run configuration file."""
    path = Path(path)
    if not path.exists():
        print(f"error: config file not found: {path}", file=sys.stderr)
        sys.exit(1)

    with open(path, "rb") as f:
        raw = tomllib.load(f)

    # Validate required sections
    model_raw = raw.get("model")
    if not isinstance(model_raw, dict):
        print("error: missing [model] section in config", file=sys.stderr)
        sys.exit(1)

    run_raw = raw.get("run")
    if not isinstance(run_raw, dict):
        print("error: missing [run] section in config", file=sys.stderr)
        sys.exit(1)

    # Validate required model fields
    for key in _REQUIRED_MODEL:
        if key not in model_raw:
            print(f"error: missing required field model.{key}", file=sys.stderr)
            sys.exit(1)

    # Validate required run fields
    for key in _REQUIRED_RUN:
        if key not in run_raw:
            print(f"error: missing required field run.{key}", file=sys.stderr)
            sys.exit(1)

    backend = model_raw.get("backend", "openai")
    base_url = model_raw.get("base_url", _BACKEND_DEFAULTS.get(backend, ""))
    # Agent SDK manages its own API connection; no base_url needed
    if not base_url and backend not in ("agent-sdk", "openai-codex"):
        print(f"error: no default base_url for backend '{backend}'; set model.base_url explicitly", file=sys.stderr)
        sys.exit(1)

    params = model_raw.get("params", {})
    # Note: no default temperature — some models (e.g., Opus 4.7) deprecated it.
    # Configs that want deterministic output should set temperature explicitly.

    context_window_raw = model_raw.get("context_window")
    context_window = int(context_window_raw) if context_window_raw is not None else None

    model = ModelConfig(
        name=model_raw["name"],
        backend=backend,
        base_url=base_url,
        api_key_env=model_raw["api_key_env"],
        params=params,
        context_window=context_window,
    )

    condition = run_raw["condition"]
    if condition not in VALID_CONDITIONS:
        available = ", ".join(sorted(VALID_CONDITIONS))
        print(f"error: unknown condition '{condition}'. Available: {available}", file=sys.stderr)
        sys.exit(1)

    primer_raw = run_raw.get("knowledge_primer")
    knowledge_primer = Path(primer_raw) if primer_raw else None

    run = RunConfig(
        condition=condition,
        corpus_dir=Path(run_raw["corpus_dir"]),
        ground_truth_dir=Path(run_raw["ground_truth_dir"]),
        output_dir=Path(run_raw["output_dir"]),
        max_turns=int(run_raw.get("max_turns", 32)),
        tool_timeout_seconds=int(run_raw.get("tool_timeout_seconds", 30)),
        workers=int(run_raw.get("workers", 1)),  # Per [[ADR-0009]]
        knowledge_primer=knowledge_primer,
    )

    return Config(model=model, run=run)
