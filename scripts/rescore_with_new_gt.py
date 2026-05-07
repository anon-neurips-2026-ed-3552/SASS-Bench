"""Re-score items whose ground truth changed after a fix to problem.toml or convert.py.

Usage:
    pixi run python scripts/rescore_with_new_gt.py [--dry-run] PROBLEM_ID [PROBLEM_ID ...]

Walks every (run, item) row whose `problem` matches one of the supplied
problem IDs, loads the parsed response from the raw json file on disk,
re-scores against the freshly regenerated `problems/<problem>/<variant>/full.json`,
and rewrites the DB row + raw file with the corrected scores. Only `status='valid'`
rows are touched — failures (parse_error, server_error, client_error,
cheating_suspect) are left alone.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from sass_bench.score import (
    compute_item_score,
    score_checkpoints,
    score_outputs,
)

DB_PATH = Path("results/bench.db")
RESULTS_DIR = Path("results")
PROBLEMS_DIR = Path("problems")


def gt_path(problem: str, variant: str) -> Path | None:
    p = PROBLEMS_DIR / problem / variant / "full.json"
    return p if p.exists() else None


def rescore_item(
    conn: sqlite3.Connection,
    run_id: str,
    item_id: str,
    config_name: str,
    problem: str,
    variant: str,
    dry_run: bool,
) -> tuple[str, tuple[float, float] | None]:
    raw_file = RESULTS_DIR / config_name / run_id / "raw" / f"{item_id}.json"
    if not raw_file.exists():
        return "no_raw_file", None
    with open(raw_file) as f:
        raw = json.load(f)
    response = raw.get("response")
    if not response:
        return "no_response", None
    gt = gt_path(problem, variant)
    if gt is None:
        return "no_ground_truth", None
    with open(gt) as f:
        truth = json.load(f)

    cp_score, cp_errors = score_checkpoints(
        response.get("checkpoints", []),
        truth.get("checkpoints", []),
    )
    out_score, out_errors = score_outputs(
        response.get("outputs", {}),
        truth.get("expected_outputs", {}),
    )
    item_score = compute_item_score(cp_score, out_score)

    if dry_run:
        return "rescored", (item_score, out_score)

    cur = conn.cursor()
    cur.execute(
        "UPDATE items SET checkpoint_score=?, output_score=?, item_score=? "
        "WHERE run_id=? AND item_id=?",
        (cp_score, out_score, item_score, run_id, item_id),
    )
    cur.execute("DELETE FROM errors WHERE run_id=? AND item_id=?", (run_id, item_id))
    for err in cp_errors + out_errors:
        cur.execute(
            "INSERT INTO errors (run_id, item_id, error_type, checkpoint_id, "
            "array_name, reg, first_divergence_thread, expected, actual, "
            "error_message, value_type) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                run_id, item_id,
                "checkpoint_mismatch" if "checkpoint_id" in err else "output_mismatch",
                err.get("checkpoint_id"),
                err.get("array_name"),
                err.get("reg"),
                err.get("first_divergence_thread"),
                json.dumps(err.get("expected")) if "expected" in err else None,
                json.dumps(err.get("actual")) if "actual" in err else None,
                err.get("error"),
                err.get("value_type"),
            ),
        )
    return "rescored", (item_score, out_score)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("problems", nargs="+", help="Problem IDs to re-score")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    conn = sqlite3.connect(DB_PATH)
    placeholders = ",".join("?" * len(args.problems))
    rows = list(conn.execute(
        f"SELECT i.run_id, i.item_id, i.problem, i.variant, r.config_name, "
        f"i.item_score AS old_item, i.output_score AS old_out "
        f"FROM items i JOIN runs r ON i.run_id=r.run_id "
        f"WHERE i.problem IN ({placeholders}) AND i.status='valid'",
        tuple(args.problems),
    ))
    print(f"Affected items: {len(rows)} (dry_run={args.dry_run})")

    deltas: list[tuple[str, str, float, float, float, float]] = []
    outcomes: dict[str, int] = {}
    for run_id, item_id, problem, variant, config_name, old_item, old_out in rows:
        outcome, scores = rescore_item(
            conn, run_id, item_id, config_name, problem, variant, args.dry_run,
        )
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
        if scores is not None:
            new_item, new_out = scores
            deltas.append((config_name, item_id, old_item, new_item, old_out, new_out))

    if not args.dry_run:
        # Refresh runs.benchmark_score for each affected run.
        affected_runs = {r[0] for r in rows}
        for rid in affected_runs:
            mean = conn.execute(
                "SELECT AVG(item_score) FROM items WHERE run_id=?", (rid,)
            ).fetchone()[0]
            conn.execute("UPDATE runs SET benchmark_score=? WHERE run_id=?",
                         (mean, rid))
        conn.commit()

    print()
    print("Outcomes:", outcomes)
    print()
    print("Score deltas (cfg, item, old_item→new_item, old_out→new_out):")
    for cfg, item, oi, ni, oo, no in deltas[:30]:
        sym = "↑" if ni > oi else "↓" if ni < oi else "="
        print(f"  {sym} {cfg}/{item}: {oi:.3f}→{ni:.3f}  out {oo:.3f}→{no:.3f}")
    if len(deltas) > 30:
        print(f"  ... ({len(deltas)-30} more)")


if __name__ == "__main__":
    main()
