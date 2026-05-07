"""SQLite result database per [[RFC-0002:C-DB]], [[ADR-0006]]."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

_SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS runs (
    run_id            TEXT PRIMARY KEY,
    model             TEXT NOT NULL,
    backend           TEXT NOT NULL,
    condition         TEXT NOT NULL,
    config_name       TEXT NOT NULL DEFAULT '',
    timestamp         TEXT NOT NULL,
    config_json       TEXT,
    benchmark_score   REAL,
    wall_clock_seconds REAL,
    total_tokens      INTEGER,
    num_items         INTEGER
);

CREATE TABLE IF NOT EXISTS items (
    run_id            TEXT NOT NULL,
    item_id           TEXT NOT NULL,
    problem           TEXT NOT NULL,
    variant           TEXT NOT NULL,
    checkpoint_score  REAL NOT NULL,
    output_score      REAL NOT NULL,
    item_score        REAL NOT NULL,
    status            TEXT NOT NULL DEFAULT 'valid',
    num_turns         INTEGER,
    num_tool_calls    INTEGER,
    tool_time_seconds REAL,
    prompt_tokens     INTEGER,
    completion_tokens INTEGER,
    total_tokens      INTEGER,
    latency_seconds   REAL,
    PRIMARY KEY (run_id, item_id),
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE TABLE IF NOT EXISTS errors (
    run_id                  TEXT NOT NULL,
    item_id                 TEXT NOT NULL,
    error_type              TEXT,
    checkpoint_id           TEXT,
    array_name              TEXT,
    reg                     TEXT,
    first_divergence_thread INTEGER,
    expected                TEXT,
    actual                  TEXT,
    error_message           TEXT,
    value_type              TEXT,
    FOREIGN KEY (run_id, item_id) REFERENCES items(run_id, item_id)
);

CREATE TABLE IF NOT EXISTS messages (
    run_id            TEXT NOT NULL,
    item_id           TEXT NOT NULL,
    turn              INTEGER NOT NULL,
    role              TEXT NOT NULL,
    content           TEXT,
    tool_calls        TEXT,
    tool_call_id      TEXT,
    timestamp         TEXT,
    prompt_tokens     INTEGER,
    completion_tokens INTEGER,
    total_tokens      INTEGER,
    PRIMARY KEY (run_id, item_id, turn),
    FOREIGN KEY (run_id, item_id) REFERENCES items(run_id, item_id)
);

CREATE INDEX IF NOT EXISTS idx_items_problem ON items(problem);
CREATE INDEX IF NOT EXISTS idx_items_variant ON items(variant);
CREATE INDEX IF NOT EXISTS idx_items_score ON items(item_score);
CREATE INDEX IF NOT EXISTS idx_items_status ON items(status);
CREATE INDEX IF NOT EXISTS idx_messages_item ON messages(run_id, item_id);

-- Per [[RFC-0002:C-DB]]: composite view, latest valid result per (config_name, problem, variant).
-- config_name (derived from TOML filename) is the primary aggregation key,
-- distinguishing runs like opus46-agent-sdk vs opus46-agent-sdk-high.
DROP VIEW IF EXISTS model_scores;
CREATE VIEW model_scores AS
SELECT r.model, r.condition, r.config_name, i.problem, i.variant,
       i.item_score, i.checkpoint_score, i.output_score,
       i.run_id, i.item_id, i.status,
       i.num_turns, i.num_tool_calls, i.total_tokens, i.latency_seconds
FROM items i
JOIN runs r USING(run_id)
WHERE i.status = 'valid'
  AND r.timestamp = (
    SELECT MAX(r2.timestamp) FROM runs r2
    JOIN items i2 ON i2.run_id = r2.run_id
    WHERE r2.config_name = r.config_name
      AND i2.problem = i.problem AND i2.variant = i.variant
      AND i2.status = 'valid'
  );
"""


def open_db(output_dir: Path) -> sqlite3.Connection:
    """Open (or create) the results database at output_dir/bench.db."""
    db_path = output_dir / "bench.db"
    conn = sqlite3.connect(str(db_path), timeout=60)
    conn.execute("PRAGMA busy_timeout=60000")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    for _attempt in range(3):
        try:
            conn.executescript(_SCHEMA_SQL)
            break
        except sqlite3.OperationalError:
            import time
            time.sleep(0.5)
    else:
        conn.executescript(_SCHEMA_SQL)
    conn.commit()
    return conn


def insert_run(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    model: str,
    backend: str,
    condition: str,
    config_name: str = "",
    timestamp: str,
    config_json: str | None = None,
) -> None:
    """Insert a run row at the start of evaluation."""
    conn.execute(
        "INSERT INTO runs (run_id, model, backend, condition, config_name, timestamp, config_json) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (run_id, model, backend, condition, config_name, timestamp, config_json),
    )
    conn.commit()


def update_run_summary(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    benchmark_score: float,
    wall_clock_seconds: float,
    total_tokens: int,
    num_items: int,
) -> None:
    """Update the run row with final aggregate metrics."""
    conn.execute(
        "UPDATE runs SET benchmark_score=?, wall_clock_seconds=?, total_tokens=?, num_items=? "
        "WHERE run_id=?",
        (benchmark_score, wall_clock_seconds, total_tokens, num_items, run_id),
    )
    conn.commit()


def insert_item(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    item_id: str,
    problem: str,
    variant: str,
    checkpoint_score: float,
    output_score: float,
    item_score: float,
    status: str = "valid",
    num_turns: int | None = None,
    num_tool_calls: int | None = None,
    tool_time_seconds: float | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    total_tokens: int | None = None,
    latency_seconds: float | None = None,
) -> None:
    """Insert an item result row."""
    conn.execute(
        "INSERT INTO items (run_id, item_id, problem, variant, "
        "checkpoint_score, output_score, item_score, status, "
        "num_turns, num_tool_calls, tool_time_seconds, "
        "prompt_tokens, completion_tokens, total_tokens, latency_seconds) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            run_id, item_id, problem, variant,
            checkpoint_score, output_score, item_score, status,
            num_turns, num_tool_calls, tool_time_seconds,
            prompt_tokens, completion_tokens, total_tokens, latency_seconds,
        ),
    )
    conn.commit()


def insert_errors(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    item_id: str,
    errors: list[dict[str, Any]],
) -> None:
    """Insert error rows for a scored item."""
    for err in errors:
        # Classify error type
        if "error" in err:
            error_type = "api" if "API" in err["error"] else "parse"
            conn.execute(
                "INSERT INTO errors (run_id, item_id, error_type, error_message) "
                "VALUES (?, ?, ?, ?)",
                (run_id, item_id, error_type, err["error"]),
            )
        elif "checkpoint_id" in err:
            conn.execute(
                "INSERT INTO errors (run_id, item_id, error_type, checkpoint_id, reg, "
                "first_divergence_thread, expected, actual, value_type) "
                "VALUES (?, ?, 'checkpoint', ?, ?, ?, ?, ?, ?)",
                (
                    run_id, item_id,
                    err.get("checkpoint_id"),
                    err.get("reg"),
                    err.get("first_divergence_thread"),
                    str(err.get("expected", "")),
                    str(err.get("actual", "")),
                    err.get("value_type", "uint32"),
                ),
            )
        elif "array_name" in err:
            conn.execute(
                "INSERT INTO errors (run_id, item_id, error_type, array_name, "
                "expected, actual, value_type) "
                "VALUES (?, ?, 'output', ?, ?, ?, ?)",
                (
                    run_id, item_id,
                    err.get("array_name"),
                    str(err.get("expected", "")),
                    str(err.get("actual", "")),
                    err.get("value_type", "uint32"),
                ),
            )
    conn.commit()


def insert_messages(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    item_id: str,
    conversation_log: list[dict[str, Any]],
) -> None:
    """Insert conversation messages for turn-by-turn replay."""
    for turn, msg in enumerate(conversation_log):
        # Skip the _metadata entry
        if msg.get("role") == "_metadata":
            continue
        tool_calls_json = None
        if msg.get("tool_calls"):
            tool_calls_json = json.dumps(msg["tool_calls"])
        usage = msg.get("usage", {})
        conn.execute(
            "INSERT INTO messages (run_id, item_id, turn, role, content, "
            "tool_calls, tool_call_id, timestamp, "
            "prompt_tokens, completion_tokens, total_tokens) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                run_id, item_id, turn,
                msg.get("role", ""),
                msg.get("content"),
                tool_calls_json,
                msg.get("tool_call_id"),
                msg.get("timestamp"),
                usage.get("prompt_tokens"),
                usage.get("completion_tokens"),
                usage.get("total_tokens"),
            ),
        )
    conn.commit()


_VALID_STATUSES = ("valid", "excluded", "server_error", "client_error", "parse_error", "cheating_suspect")


def set_item_status(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    item_id: str,
    status: str,
) -> bool:
    """Set item status per [[RFC-0002:C-DB]].

    Returns True if the item was found and updated.
    """
    if status not in _VALID_STATUSES:
        raise ValueError(f"Invalid status: {status!r}. Must be one of {_VALID_STATUSES}.")
    cursor = conn.execute(
        "UPDATE items SET status = ? WHERE run_id = ? AND item_id = ?",
        (status, run_id, item_id),
    )
    conn.commit()
    return cursor.rowcount > 0


def get_valid_item_ids(
    conn: sqlite3.Connection,
    *,
    config_name: str,
) -> set[str]:
    """Return item_ids that have at least one valid score for this config."""
    rows = conn.execute(
        "SELECT DISTINCT i.item_id FROM items i "
        "JOIN runs r USING(run_id) "
        "WHERE r.config_name = ? AND i.status = 'valid'",
        (config_name,),
    ).fetchall()
    return {row[0] for row in rows}


def get_best_scores(
    conn: sqlite3.Connection,
    *,
    config_name: str,
) -> list[dict[str, Any]]:
    """Return latest valid score per item for this config via model_scores view."""
    rows = conn.execute(
        "SELECT item_id, problem, variant, item_score, checkpoint_score, output_score, "
        "num_turns, num_tool_calls, total_tokens, latency_seconds, run_id "
        "FROM model_scores WHERE config_name = ?",
        (config_name,),
    ).fetchall()
    return [
        {
            "item_id": r[0],
            "problem": r[1],
            "variant": r[2],
            "item_score": r[3],
            "checkpoint_score": r[4],
            "output_score": r[5],
            "num_turns": r[6],
            "num_tool_calls": r[7],
            "total_tokens": r[8],
            "latency_seconds": r[9],
            "run_id": r[10],
        }
        for r in rows
    ]
