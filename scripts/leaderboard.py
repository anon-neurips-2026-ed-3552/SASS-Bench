#!/usr/bin/env python3
"""Leaderboard and apples-to-apples score comparison from bench.db.

Usage:
  # Full leaderboard (all configs, using items each config completed)
  pixi run python scripts/leaderboard.py

  # Apples-to-apples: show all configs' scores on items common to the given configs.
  # Useful when some configs are still running — pass the in-progress configs to
  # compute the common item set, then see how every other config scored on those items.
  pixi run python scripts/leaderboard.py --common opus47-python opus46-python-thinking dsv4-python-high

  # Show per-config progress (item count + own-score)
  pixi run python scripts/leaderboard.py --progress
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path


def _print_table(rows: list[tuple], headers: tuple[str, ...], aligns: tuple[str, ...]) -> None:
    """Print an aligned text table.

    rows: list of tuples matching headers.
    aligns: one of 'l', 'r', 'f4' (float 4-dec right) per column.
    """
    n_cols = len(headers)
    # Convert values to display strings
    str_rows: list[list[str]] = []
    for row in rows:
        disp: list[str] = []
        for i, v in enumerate(row):
            if aligns[i] == "f4":
                disp.append(f"{v:.4f}" if v is not None else "")
            else:
                disp.append(str(v) if v is not None else "")
        str_rows.append(disp)
    # Compute column widths
    widths = [len(h) for h in headers]
    for disp in str_rows:
        for i, s in enumerate(disp):
            widths[i] = max(widths[i], len(s))

    def fmt_cell(s: str, w: int, align: str) -> str:
        if align == "l":
            return s.ljust(w)
        return s.rjust(w)

    # Header with explicit | separators (robust across renderers)
    header_parts = [fmt_cell(headers[i], widths[i], "l" if aligns[i] == "l" else "r") for i in range(n_cols)]
    line = "| " + " | ".join(header_parts) + " |"
    sep = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    print(line)
    print(sep)
    for disp in str_rows:
        parts = [fmt_cell(disp[i], widths[i], "l" if aligns[i] == "l" else "r") for i in range(n_cols)]
        print("| " + " | ".join(parts) + " |")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default="results/bench.db", help="Path to bench.db")
    p.add_argument("--common", nargs="+", default=None,
                   help="Compute common-items subset from these configs, then score ALL configs on it")
    p.add_argument("--progress", action="store_true", help="Show per-config progress")
    args = p.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        print(f"error: {db_path} not found", file=sys.stderr)
        return 1
    db = sqlite3.connect(str(db_path))

    all_configs = [r[0] for r in db.execute(
        "SELECT DISTINCT config_name FROM runs WHERE config_name != ''"
    ).fetchall()]

    if args.progress:
        rows = []
        for cfg in all_configs:
            r = db.execute(
                "SELECT COUNT(*), AVG(item_score), MAX(problem) FROM model_scores WHERE config_name = ?",
                (cfg,),
            ).fetchone()
            if r[0]:
                short_prob = r[2].split("-")[2] if r[2] and "-" in r[2] else (r[2] or "")
                rows.append((cfg, r[0], r[1], short_prob))
        rows.sort(key=lambda x: -x[2])
        _print_table(rows, ("config", "items", "score", "max_problem"), ("l", "r", "f4", "r"))
        return 0

    if args.common:
        for cfg in args.common:
            if cfg not in all_configs:
                print(f"warning: {cfg!r} has no records in DB", file=sys.stderr)
        placeholders = ",".join(["?"] * len(args.common))
        rows = db.execute(
            f"SELECT item_id, config_name FROM model_scores WHERE config_name IN ({placeholders})",
            args.common,
        ).fetchall()
        by_item: dict[str, set[str]] = {}
        for iid, cfg in rows:
            by_item.setdefault(iid, set()).add(cfg)
        common_items = [iid for iid, cfgs in by_item.items() if len(cfgs) == len(args.common)]
        if not common_items:
            print("error: no common items across specified configs", file=sys.stderr)
            return 1

        results = []
        for cfg in all_configs:
            p_ = ",".join(["?"] * len(common_items))
            r = db.execute(
                f"SELECT item_score FROM model_scores WHERE config_name = ? AND item_id IN ({p_})",
                [cfg, *common_items],
            ).fetchall()
            if r:
                results.append((cfg, len(r), sum(x[0] for x in r) / len(r)))
        results.sort(key=lambda x: -x[2])

        print(f"Common-item subset: {len(common_items)} items "
              f"(intersection of {', '.join(args.common)})\n")
        table_rows = [
            (f"{i}{'*' if cfg in args.common else ''}", cfg, n, s)
            for i, (cfg, n, s) in enumerate(results, 1)
        ]
        _print_table(table_rows, ("#", "config", "n", "score"), ("l", "l", "r", "f4"))
        print("\n* = config used to compute common-item set")
        return 0

    # Default: full leaderboard
    results = []
    for cfg in all_configs:
        r = db.execute(
            "SELECT COUNT(*), AVG(item_score) FROM model_scores WHERE config_name = ?",
            (cfg,),
        ).fetchone()
        if r[0]:
            results.append((cfg, r[0], r[1]))
    results.sort(key=lambda x: -x[2])
    table_rows = [(i, cfg, n, s) for i, (cfg, n, s) in enumerate(results, 1)]
    _print_table(table_rows, ("#", "config", "n", "score"), ("r", "l", "r", "f4"))
    print("\nNote: scores are over items each config actually completed.")
    print("Use --common CFG1 CFG2 ... for apples-to-apples on a shared item subset.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
