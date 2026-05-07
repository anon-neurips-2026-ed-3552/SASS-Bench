"""Export consolidated evaluation data to CSVs for paper figures and tables.

Run via:
  pixi run python manuscript/data/export_data.py
"""

from __future__ import annotations

import csv
import re
import sqlite3
import subprocess
import sys
import tomllib
from collections import defaultdict
from pathlib import Path
from typing import Any

from sass_bench.db import get_best_scores, open_db
from sass_bench.pipeline import _compute_benchmark_score

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = Path(__file__).resolve().parent
TABLES_DIR = DATA_DIR.parent / "tables"
PROBLEMS_DIR = ROOT / "problems"
RESULTS_DIR = ROOT / "results"


# ---------------------------------------------------------------------------
# Locked 13-model main lineup (sorted by composite_w0 score, descending).
# Each entry's `macro_key` becomes the prefix for all per-model macros emitted
# by compute_paper_numbers.py (e.g., \GPTFiveScore, \OpusSixCoverage).
# ---------------------------------------------------------------------------
RUN_CONFIGS = [
    # --- 13 main lineup configs (include_in_main=True) ---
    {
        "config_name": "gpt-5.5",
        "display_name": "GPT-5.5",
        "macro_key": "GPTFive",
        "condition": "llm-with-python",
        "include_in_main": True,
    },
    {
        "config_name": "gpt-5.4",
        "display_name": "GPT-5.4",
        "macro_key": "GPTFour",
        "condition": "llm-with-python",
        "include_in_main": True,
    },
    {
        "config_name": "claude-opus-4.6",
        "display_name": "Claude Opus 4.6",
        "macro_key": "OpusSix",
        "condition": "llm-with-python",
        "include_in_main": True,
    },
    {
        "config_name": "claude-opus-4.7",
        "display_name": "Claude Opus 4.7",
        "macro_key": "OpusSeven",
        "condition": "llm-with-python",
        "include_in_main": True,
    },
    {
        "config_name": "claude-sonnet-4.6",
        "display_name": "Claude Sonnet 4.6",
        "macro_key": "Sonnet",
        "condition": "llm-with-python",
        "include_in_main": True,
    },
    {
        "config_name": "gemini-3.1-pro",
        "display_name": "Gemini 3.1 Pro",
        "macro_key": "Gemini",
        "condition": "llm-with-python",
        "include_in_main": True,
    },
    {
        "config_name": "glm-5.1",
        "display_name": "GLM-5.1",
        "macro_key": "GLM",
        "condition": "llm-with-python",
        "include_in_main": True,
    },
    {
        "config_name": "mimo-2.5-pro",
        "display_name": "MiMo v2.5-Pro",
        "macro_key": "Mimo",
        "condition": "llm-with-python",
        "include_in_main": True,
    },
    {
        "config_name": "kimi-k2.6",
        "display_name": "Kimi K2.6",
        "macro_key": "KimiSix",
        "condition": "llm-with-python",
        "include_in_main": True,
    },
    {
        "config_name": "deepseek-v4-pro",
        "display_name": "DeepSeek-V4-Pro",
        "macro_key": "DSvFourMOne",
        "condition": "llm-with-python",
        "include_in_main": True,
    },
    {
        "config_name": "deepseek-v4-flash",
        "display_name": "DeepSeek-V4-Flash",
        "macro_key": "DSvFourMTwo",
        "condition": "llm-with-python",
        "include_in_main": True,
    },
    {
        "config_name": "minimax-m2.7",
        "display_name": "MiniMax M2.7",
        "macro_key": "MiniMax",
        "condition": "llm-with-python",
        "include_in_main": True,
    },
    # --- 3 raw-LLM baselines (separate block in Table 2; not include_in_main) ---
    {
        "config_name": "gpt-5.5_raw-think",
        "display_name": "GPT-5.5 (think)",
        "macro_key": "GPTFiveRawThink",
        "condition": "raw-llm",
        "include_in_main": False,
    },
    {
        "config_name": "gpt-5.5_raw-nothink",
        "display_name": "GPT-5.5 (nothink)",
        "macro_key": "GPTFiveRawNoThink",
        "condition": "raw-llm",
        "include_in_main": False,
    },
    {
        "config_name": "gpt-5.4_raw-nothink",
        "display_name": "GPT-5.4 (nothink)",
        "macro_key": "GPTFourRaw",
        "condition": "raw-llm",
        "include_in_main": False,
    },
    # --- 3 with-primer configs (drives §5.5 ablation; not include_in_main) ---
    {
        "config_name": "gpt-5.5_with-primer",
        "display_name": "GPT-5.5 (xhigh) +primer",
        "macro_key": "GPTFivePrimer",
        "condition": "llm-with-python",
        "include_in_main": False,
    },
    {
        "config_name": "claude-opus-4.6_with-primer",
        "display_name": "Claude Opus 4.6 +primer",
        "macro_key": "OpusSixPrimer",
        "condition": "llm-with-python",
        "include_in_main": False,
    },
    {
        "config_name": "claude-opus-4.7_with-primer",
        "display_name": "Claude Opus 4.7 +primer",
        "macro_key": "OpusSevenPrimer",
        "condition": "llm-with-python",
        "include_in_main": False,
    },
]


# ---------------------------------------------------------------------------
# Tool-impact pairs (raw → with-tools deltas). The primary pair drives §6.1
# discussion; the others are appendix material.
# ---------------------------------------------------------------------------
TOOL_IMPACT_PAIRS = [
    {
        "label": "GPT-5.5",
        "raw_config": "gpt-5.5_raw-nothink",
        "tool_config": "gpt-5.5",
    },
    {
        "label": "GPT-5.5 (default reasoning)",
        "raw_config": "gpt-5.5_raw-think",
        "tool_config": "gpt-5.5",
    },
    {
        "label": "GPT-5.4",
        "raw_config": "gpt-5.4_raw-nothink",
        "tool_config": "gpt-5.4",
    },
]


# ---------------------------------------------------------------------------
# Primer-ablation pairs. Each pair provides (baseline, +primer) data for
# §5.5 knowledge-injection ablation. The model_key matches the baseline
# config's macro_key so per-(model, problem) macros line up with the main
# table model identity.
# ---------------------------------------------------------------------------
PRIMER_PAIRS = [
    {
        "model_key": "GPTFive",
        "model_display": "GPT-5.5",
        "baseline_config": "gpt-5.5",
        "primer_config": "gpt-5.5_with-primer",
    },
    {
        "model_key": "OpusSix",
        "model_display": "Claude Opus 4.6",
        "baseline_config": "claude-opus-4.6",
        "primer_config": "claude-opus-4.6_with-primer",
    },
    {
        "model_key": "OpusSeven",
        "model_display": "Claude Opus 4.7",
        "baseline_config": "claude-opus-4.7",
        "primer_config": "claude-opus-4.7_with-primer",
    },
]


def load_problem_metadata() -> dict[str, dict[str, Any]]:
    """Load problem metadata needed for paper exports."""
    metadata: dict[str, dict[str, Any]] = {}
    for pdir in sorted(PROBLEMS_DIR.iterdir()):
        toml_path = pdir / "problem.toml"
        if not toml_path.exists():
            continue

        with toml_path.open("rb") as f:
            conf = tomllib.load(f)

        pid = conf["problem"]["id"]
        launch = conf.get("launch", {})
        grid = launch.get("grid", [1, 1, 1])
        block = launch.get("block", [1, 1, 1])
        meta = conf.get("metadata", {})
        variants = conf.get("variants", [])

        num_instr = 0
        num_cp = 0
        for vdir in sorted(pdir.iterdir()):
            full_json = vdir / "full.json"
            if not full_json.exists():
                continue
            import json

            with full_json.open() as f:
                item = json.load(f)
            num_instr = len(item.get("kernel", {}).get("sass_listing", []))
            num_cp = len(item.get("checkpoints", []))
            break

        metadata[pid] = {
            "problem_id": pid,
            "name": conf["problem"]["name"],
            "description": conf["problem"]["description"],
            "primary_dimensions": meta.get("primary_dimensions", []),
            "tags": meta.get("tags", []),
            "num_instructions": num_instr,
            "num_checkpoints": num_cp,
            "num_variants": len(variants),
            "grid": "x".join(str(g) for g in grid),
            "block": "x".join(str(b) for b in block),
        }
    return metadata


def load_problem_ids() -> list[str]:
    problem_ids = list(load_problem_metadata().keys())
    problem_ids.sort(key=len, reverse=True)
    return problem_ids


def load_corpus_item_ids() -> set[str]:
    corpus_ids: set[str] = set()
    for fpath in sorted(PROBLEMS_DIR.glob("*/*/agent.json")):
        corpus_ids.add(f"{fpath.parent.parent.name}-{fpath.parent.name}")
    for fpath in sorted(PROBLEMS_DIR.glob("*/agent.json")):
        if fpath.parent.parent.name == PROBLEMS_DIR.name:
            corpus_ids.add(fpath.parent.name)
    return corpus_ids


def config_rows() -> dict[str, dict[str, Any]]:
    return {row["config_name"]: row for row in RUN_CONFIGS}


def load_run_metadata(conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
    rows = conn.execute(
        "SELECT config_name, model, condition, COUNT(*) AS runs "
        "FROM runs "
        "GROUP BY config_name, model, condition",
    ).fetchall()
    metadata: dict[str, dict[str, Any]] = {}
    for config_name, model, condition, runs in rows:
        metadata[config_name] = {
            "model": model,
            "condition": condition,
            "runs": runs,
        }
    return metadata


def build_consolidated_report(
    conn: sqlite3.Connection,
    *,
    config_name: str,
    model: str,
    condition: str,
    problem_ids: list[str],
    corpus_ids: set[str],
) -> dict[str, Any]:
    """Mirror the consolidated report logic used by the evaluation pipeline.

    Best-of: any run with status='valid' wins for the (problem, variant);
    otherwise the latest non-valid status from THIS config's runs is used to
    classify the missing item (server_error / client_error / parse_error /
    not_attempted). All non-valid statuses contribute item_score = 0 to the
    composite_w0 benchmark score.
    """
    best = get_best_scores(conn, config_name=config_name)
    scored_ids = {row["item_id"] for row in best}
    missing_ids = corpus_ids - scored_ids

    # Classify missing items by their latest non-valid status under THIS config
    # (filter on r.config_name; previous logic filtered only on model+condition
    # which conflated different configs sharing a model).
    status_by_id: dict[str, str] = {}
    if missing_ids:
        query = (
            "SELECT i.item_id, i.status "
            "FROM items i JOIN runs r USING(run_id) "
            f"WHERE r.config_name = ? AND i.item_id IN ({','.join('?' for _ in missing_ids)}) "
            "ORDER BY r.timestamp DESC"
        )
        rows = conn.execute(query, (config_name, *sorted(missing_ids))).fetchall()
        for item_id, status in rows:
            # Keep the latest (first encountered under DESC) non-valid status.
            if item_id not in status_by_id and status != "valid":
                status_by_id[item_id] = status

    items: list[dict[str, Any]] = []
    for row in sorted(best, key=lambda x: x["item_id"]):
        items.append(
            {
                "item_id": row["item_id"],
                "problem": row["problem"],
                "variant": row["variant"],
                "error_type": None,
                "checkpoint_score": row["checkpoint_score"],
                "output_score": row["output_score"],
                "item_score": row["item_score"],
                "num_turns": row["num_turns"],
                "num_tool_calls": row["num_tool_calls"],
                "total_tokens": row["total_tokens"],
                "latency_seconds": row["latency_seconds"],
                "run_id": row["run_id"],
            }
        )

    for item_id in sorted(missing_ids):
        problem, variant = item_id.rsplit("-", 1)
        status = status_by_id.get(item_id)  # None means truly never attempted
        items.append(
            {
                "item_id": item_id,
                "problem": problem,
                "variant": variant,
                "error_type": status if status else "not_attempted",
                "checkpoint_score": 0.0,
                "output_score": 0.0,
                "item_score": 0.0,
                "num_turns": None,
                "num_tool_calls": None,
                "total_tokens": None,
                "latency_seconds": None,
                "run_id": None,
            }
        )

    scored_items = [row for row in items if row["error_type"] is None]
    benchmark_score, problem_scores = _compute_benchmark_score(scored_items, problem_ids, PROBLEMS_DIR)
    # Backfill problems where every variant failed (so problem_scores covers all 50).
    # Without this, downstream consumers that assert len(problem_scores) == 50 fail
    # for partial-coverage configs (GLM, K2.6, DSv4-M1, MiMo) and for the
    # primer configs that intentionally only ran a 10-problem subset.
    seen_problems = {ps["problem"] for ps in problem_scores}
    expected_variants_per_problem: dict[str, int] = defaultdict(int)
    for it in items:
        expected_variants_per_problem[it["problem"]] += 1
    for pid in problem_ids:
        if pid in seen_problems:
            continue
        problem_scores.append({
            "problem": pid,
            "score": 0.0,
            "num_variants": expected_variants_per_problem.get(pid, 0),
        })
    problem_scores.sort(key=lambda ps: ps["problem"])
    # Recompute benchmark_score over the full 50-problem list (zeros included).
    benchmark_score = (
        sum(ps["score"] for ps in problem_scores) / len(problem_scores)
        if problem_scores else 0.0
    )

    error_counts: dict[str, int] = defaultdict(int)
    for it in items:
        et = it["error_type"]
        if et is not None:
            error_counts[et] += 1

    return {
        "items": items,
        "problem_scores": problem_scores,
        "benchmark_score": benchmark_score,
        "metrics": {
            "total_items": len(items),
            "scored_items": len(scored_items),
            "server_errors": error_counts.get("server_error", 0),
            "client_errors": error_counts.get("client_error", 0),
            "parse_errors": error_counts.get("parse_error", 0),
            "not_attempted": error_counts.get("not_attempted", 0),
        },
        "source_run_ids": sorted({row["run_id"] for row in items if row["run_id"]}),
    }


def collect_reports() -> dict[str, dict[str, Any]]:
    """Build consolidated reports for all configured result sets."""
    problem_ids = load_problem_ids()
    corpus_ids = load_corpus_item_ids()
    conn = open_db(RESULTS_DIR)
    run_meta = load_run_metadata(conn)

    reports: dict[str, dict[str, Any]] = {}
    for row in RUN_CONFIGS:
        config_name = row["config_name"]
        meta = run_meta.get(config_name)
        if meta is None:
            # Soft warning: some primer/raw configs may not yet be in the DB
            # during incremental data collection. Skip rather than fail.
            print(f"  WARNING: no runs found for {config_name} (skipping)", file=sys.stderr)
            continue
        report = build_consolidated_report(
            conn,
            config_name=config_name,
            model=meta["model"],
            condition=meta["condition"],
            problem_ids=problem_ids,
            corpus_ids=corpus_ids,
        )
        report.update(
            {
                "config_name": config_name,
                "display_name": row["display_name"],
                "macro_key": row.get("macro_key", ""),
                "condition": row["condition"],
                "include_in_main": row["include_in_main"],
                "model": meta["model"],
                "num_runs": meta["runs"],
            }
        )
        reports[config_name] = report
    conn.close()
    return reports


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def export_problem_catalog(problem_meta: dict[str, dict[str, Any]]) -> None:
    rows = []
    for problem_id in sorted(problem_meta):
        meta = problem_meta[problem_id]
        rows.append(
            {
                "problem_id": meta["problem_id"],
                "name": meta["name"],
                "description": meta["description"],
                "primary_dimensions": "|".join(meta["primary_dimensions"]),
                "tags": "|".join(meta["tags"]),
                "num_instructions": meta["num_instructions"],
                "num_checkpoints": meta["num_checkpoints"],
                "num_variants": meta["num_variants"],
                "grid": meta["grid"],
                "block": meta["block"],
            }
        )
    write_csv(
        DATA_DIR / "problem_catalog.csv",
        [
            "problem_id",
            "name",
            "description",
            "primary_dimensions",
            "tags",
            "num_instructions",
            "num_checkpoints",
            "num_variants",
            "grid",
            "block",
        ],
        rows,
    )
    print(f"  problem_catalog.csv: {len(rows)} problems")


def export_leaderboard(reports: dict[str, dict[str, Any]]) -> None:
    rows = []
    for report in sorted(
        reports.values(),
        key=lambda row: (-row["benchmark_score"], row["condition"], row["display_name"]),
    ):
        perfect = sum(1 for ps in report["problem_scores"] if abs(ps["score"] - 1.0) < 1e-9)
        zeros = sum(1 for ps in report["problem_scores"] if abs(ps["score"]) < 1e-9)
        rows.append(
            {
                "config_name": report["config_name"],
                "model": report["display_name"],
                "macro_key": report.get("macro_key", ""),
                "condition": report["condition"],
                "include_in_main": report["include_in_main"],
                "benchmark_score": round(report["benchmark_score"], 6),
                "perfect_problems": perfect,
                "zero_problems": zeros,
                "total_items": report["metrics"]["total_items"],
                "scored_items": report["metrics"]["scored_items"],
                "server_errors": report["metrics"]["server_errors"],
                "client_errors": report["metrics"]["client_errors"],
                "parse_errors": report["metrics"]["parse_errors"],
                "not_attempted": report["metrics"]["not_attempted"],
                "num_runs": report["num_runs"],
                "num_source_runs": len(report["source_run_ids"]),
                "source_run_ids": "|".join(report["source_run_ids"]),
            }
        )
    write_csv(
        DATA_DIR / "leaderboard.csv",
        [
            "config_name",
            "model",
            "macro_key",
            "condition",
            "include_in_main",
            "benchmark_score",
            "perfect_problems",
            "zero_problems",
            "total_items",
            "scored_items",
            "server_errors",
            "client_errors",
            "parse_errors",
            "not_attempted",
            "num_runs",
            "num_source_runs",
            "source_run_ids",
        ],
        rows,
    )
    print(f"  leaderboard.csv: {len(rows)} rows")


def export_consolidated_scores(reports: dict[str, dict[str, Any]]) -> None:
    rows = []
    for report in reports.values():
        for problem_score in report["problem_scores"]:
            rows.append(
                {
                    "config_name": report["config_name"],
                    "model": report["display_name"],
                    "macro_key": report.get("macro_key", ""),
                    "condition": report["condition"],
                    "include_in_main": report["include_in_main"],
                    "problem_id": problem_score["problem"],
                    "problem_score": round(problem_score["score"], 6),
                    "num_variants": problem_score["num_variants"],
                }
            )
    write_csv(
        DATA_DIR / "consolidated_scores.csv",
        [
            "config_name",
            "model",
            "macro_key",
            "condition",
            "include_in_main",
            "problem_id",
            "problem_score",
            "num_variants",
        ],
        rows,
    )
    print(f"  consolidated_scores.csv: {len(rows)} rows")


def export_item_scores(reports: dict[str, dict[str, Any]]) -> None:
    rows = []
    for report in reports.values():
        for item in report["items"]:
            rows.append(
                {
                    "config_name": report["config_name"],
                    "model": report["display_name"],
                    "macro_key": report.get("macro_key", ""),
                    "condition": report["condition"],
                    "include_in_main": report["include_in_main"],
                    "item_id": item["item_id"],
                    "problem": item["problem"],
                    "variant": item["variant"],
                    "checkpoint_score": item["checkpoint_score"],
                    "output_score": item["output_score"],
                    "item_score": item["item_score"],
                    "error_type": item["error_type"],
                    "run_id": item["run_id"],
                }
            )
    write_csv(
        DATA_DIR / "item_scores.csv",
        [
            "config_name",
            "model",
            "macro_key",
            "condition",
            "include_in_main",
            "item_id",
            "problem",
            "variant",
            "checkpoint_score",
            "output_score",
            "item_score",
            "error_type",
            "run_id",
        ],
        rows,
    )
    print(f"  item_scores.csv: {len(rows)} rows")


def export_dimension_scores(
    reports: dict[str, dict[str, Any]],
    problem_meta: dict[str, dict[str, Any]],
) -> None:
    problem_dims = {
        pid: meta["primary_dimensions"]
        for pid, meta in problem_meta.items()
    }
    all_dims = sorted({dim for dims in problem_dims.values() for dim in dims})

    rows = []
    for report in reports.values():
        scores = {ps["problem"]: ps["score"] for ps in report["problem_scores"]}
        for dim in all_dims:
            dim_problems = [pid for pid, dims in problem_dims.items() if dim in dims]
            dim_scores = [scores[pid] for pid in dim_problems if pid in scores]
            if not dim_scores:
                continue
            rows.append(
                {
                    "config_name": report["config_name"],
                    "model": report["display_name"],
                    "macro_key": report.get("macro_key", ""),
                    "condition": report["condition"],
                    "include_in_main": report["include_in_main"],
                    "dimension": dim,
                    "mean_score": round(sum(dim_scores) / len(dim_scores), 6),
                    "num_problems": len(dim_scores),
                }
            )

    write_csv(
        DATA_DIR / "dimension_scores.csv",
        [
            "config_name",
            "model",
            "macro_key",
            "condition",
            "include_in_main",
            "dimension",
            "mean_score",
            "num_problems",
        ],
        rows,
    )
    print(f"  dimension_scores.csv: {len(rows)} rows")


def _load_family_mapping() -> dict[str, str]:
    """Map short pid (e.g., '001') -> family code (e.g., 'SIMT').

    Mirrors load_catalog_fam in compute_paper_numbers.py: family is sourced
    from the rendered catalog_table.tex rather than problem.toml because the
    family taxonomy is fixed at corpus-construction time.
    """
    text = (TABLES_DIR / "catalog_table.tex").read_text()
    return {pid: fam for pid, _name, fam in re.findall(r"(\d{3}) & (\S+) & (\w+) &", text)}


def export_family_scores(reports: dict[str, dict[str, Any]]) -> None:
    fam_of = _load_family_mapping()

    rows = []
    for report in reports.values():
        scores = {ps["problem"]: ps["score"] for ps in report["problem_scores"]}
        family_buckets: dict[str, list[float]] = {}
        for pid, score in scores.items():
            short = pid.split("-")[2]
            fam = fam_of.get(short)
            if fam is None:
                continue
            family_buckets.setdefault(fam, []).append(score)
        for fam, fs in family_buckets.items():
            if not fs:
                continue
            rows.append(
                {
                    "config_name": report["config_name"],
                    "model": report["display_name"],
                    "macro_key": report.get("macro_key", ""),
                    "condition": report["condition"],
                    "include_in_main": report["include_in_main"],
                    "family": fam,
                    "mean_score": round(sum(fs) / len(fs), 6),
                    "num_problems": len(fs),
                }
            )

    write_csv(
        DATA_DIR / "family_scores.csv",
        [
            "config_name",
            "model",
            "macro_key",
            "condition",
            "include_in_main",
            "family",
            "mean_score",
            "num_problems",
        ],
        rows,
    )
    print(f"  family_scores.csv: {len(rows)} rows")


def export_run_metrics(reports: dict[str, dict[str, Any]]) -> None:
    rows = []
    for report in reports.values():
        valid_items = [item for item in report["items"] if item["error_type"] is None]

        wall_clock_seconds = 0.0
        total_tokens = 0
        num_turns = 0
        total_tool_calls = 0
        tool_time_seconds = 0.0
        any_report_metrics = False

        for run_id in report["source_run_ids"]:
            report_path = RESULTS_DIR / report["config_name"] / run_id / "report.json"
            if not report_path.exists():
                continue
            import json

            with report_path.open() as f:
                raw_report = json.load(f)
            metrics = raw_report.get("metrics", {})
            if not metrics:
                continue
            any_report_metrics = True
            wall_clock_seconds += metrics.get("wall_clock_seconds", 0.0) or 0.0
            total_tokens += metrics.get("total_tokens", 0) or 0
            num_turns += metrics.get("num_turns", 0) or 0
            total_tool_calls += metrics.get("num_tool_calls", 0) or 0
            tool_time_seconds += metrics.get("tool_time_seconds", 0.0) or 0.0

        if not any_report_metrics:
            total_tool_calls = sum(item["num_tool_calls"] or 0 for item in valid_items)
            total_tokens = sum(item["total_tokens"] or 0 for item in valid_items)
            latencies = [item["latency_seconds"] for item in valid_items if item["latency_seconds"] is not None]
            avg_latency_seconds = round(sum(latencies) / len(latencies), 6) if latencies else None
        else:
            latencies = [item["latency_seconds"] for item in valid_items if item["latency_seconds"] is not None]
            avg_latency_seconds = round(sum(latencies) / len(latencies), 6) if latencies else None

        rows.append(
            {
                "config_name": report["config_name"],
                "model": report["display_name"],
                "macro_key": report.get("macro_key", ""),
                "condition": report["condition"],
                "include_in_main": report["include_in_main"],
                "num_items": len(valid_items),
                "wall_clock_seconds": round(wall_clock_seconds, 2) if any_report_metrics else None,
                "num_turns": num_turns if any_report_metrics else None,
                "total_tool_calls": total_tool_calls,
                "total_tokens": total_tokens,
                "tool_time_seconds": round(tool_time_seconds, 2) if any_report_metrics else None,
                "avg_latency_seconds": avg_latency_seconds,
                "num_source_runs": len(report["source_run_ids"]),
            }
        )

    write_csv(
        DATA_DIR / "run_metrics.csv",
        [
            "config_name",
            "model",
            "macro_key",
            "condition",
            "include_in_main",
            "num_items",
            "wall_clock_seconds",
            "num_turns",
            "total_tool_calls",
            "total_tokens",
            "tool_time_seconds",
            "avg_latency_seconds",
            "num_source_runs",
        ],
        rows,
    )
    print(f"  run_metrics.csv: {len(rows)} rows")


def export_tool_impact(reports: dict[str, dict[str, Any]]) -> None:
    rows = []
    for pair in TOOL_IMPACT_PAIRS:
        raw = reports.get(pair["raw_config"])
        tool = reports.get(pair["tool_config"])
        if raw is None or tool is None:
            print(f"  WARNING: missing raw/tool pair for {pair['label']} (skipping)", file=sys.stderr)
            continue
        raw_scores = {ps["problem"]: ps["score"] for ps in raw["problem_scores"]}
        tool_scores = {ps["problem"]: ps["score"] for ps in tool["problem_scores"]}
        for problem_id in sorted(set(raw_scores) & set(tool_scores)):
            raw_score = raw_scores[problem_id]
            tool_score = tool_scores[problem_id]
            rows.append(
                {
                    "label": pair["label"],
                    "raw_config": pair["raw_config"],
                    "tool_config": pair["tool_config"],
                    "problem_id": problem_id,
                    "raw_score": round(raw_score, 6),
                    "tool_score": round(tool_score, 6),
                    "delta": round(tool_score - raw_score, 6),
                }
            )

    write_csv(
        DATA_DIR / "tool_impact.csv",
        [
            "label",
            "raw_config",
            "tool_config",
            "problem_id",
            "raw_score",
            "tool_score",
            "delta",
        ],
        rows,
    )
    print(f"  tool_impact.csv: {len(rows)} rows")


def export_model_summary(reports: dict[str, dict[str, Any]]) -> None:
    rows = []
    for report in sorted(
        reports.values(),
        key=lambda row: (-row["benchmark_score"], row["condition"], row["display_name"]),
    ):
        high_partial = sum(1 for ps in report["problem_scores"] if 0.8 <= ps["score"] < 1.0)
        mid_partial = sum(1 for ps in report["problem_scores"] if 0.2 <= ps["score"] < 0.8)
        low_partial = sum(1 for ps in report["problem_scores"] if 0 < ps["score"] < 0.2)
        perfect = sum(1 for ps in report["problem_scores"] if abs(ps["score"] - 1.0) < 1e-9)
        zero = sum(1 for ps in report["problem_scores"] if abs(ps["score"]) < 1e-9)
        rows.append(
            {
                "config_name": report["config_name"],
                "model": report["display_name"],
                "macro_key": report.get("macro_key", ""),
                "condition": report["condition"],
                "include_in_main": report["include_in_main"],
                "benchmark_score": round(report["benchmark_score"], 6),
                "perfect": perfect,
                "high_partial": high_partial,
                "mid_partial": mid_partial,
                "low_partial": low_partial,
                "zero": zero,
            }
        )

    write_csv(
        DATA_DIR / "model_summary.csv",
        [
            "config_name",
            "model",
            "macro_key",
            "condition",
            "include_in_main",
            "benchmark_score",
            "perfect",
            "high_partial",
            "mid_partial",
            "low_partial",
            "zero",
        ],
        rows,
    )
    print(f"  model_summary.csv: {len(rows)} rows")


def export_coverage(reports: dict[str, dict[str, Any]]) -> None:
    """Per-config coverage breakdown for the Coverage column in Table 2.

    Mirrors the categorization used by `scripts/missing_by_status.py` but is
    derived from the `reports` dict (best-of-N policy) so it stays consistent
    with the Score column. Run `scripts/missing_by_status.py` separately to
    obtain the K=1 first-attempt sensitivity view.
    """
    rows = []
    for report in reports.values():
        m = report["metrics"]
        rows.append(
            {
                "config_name": report["config_name"],
                "model": report["display_name"],
                "macro_key": report.get("macro_key", ""),
                "condition": report["condition"],
                "include_in_main": report["include_in_main"],
                "total_items": m["total_items"],
                "valid_items": m["scored_items"],
                "server_errors": m["server_errors"],
                "client_errors": m["client_errors"],
                "parse_errors": m["parse_errors"],
                "not_attempted": m["not_attempted"],
                "coverage_pct": round(100.0 * m["scored_items"] / m["total_items"], 2)
                if m["total_items"] else 0.0,
                "imputable_missing": m["server_errors"] + m["client_errors"] + m["not_attempted"],
                "non_imputable": m["parse_errors"],
            }
        )
    write_csv(
        DATA_DIR / "coverage.csv",
        [
            "config_name",
            "model",
            "macro_key",
            "condition",
            "include_in_main",
            "total_items",
            "valid_items",
            "server_errors",
            "client_errors",
            "parse_errors",
            "not_attempted",
            "coverage_pct",
            "imputable_missing",
            "non_imputable",
        ],
        rows,
    )
    print(f"  coverage.csv: {len(rows)} rows")


def export_primer_ablation(reports: dict[str, dict[str, Any]]) -> None:
    """Per-(model, problem) baseline vs +primer scores for §5.5 ablation."""
    rows = []
    for pair in PRIMER_PAIRS:
        baseline = reports.get(pair["baseline_config"])
        primer = reports.get(pair["primer_config"])
        if baseline is None or primer is None:
            print(
                f"  WARNING: missing baseline/primer pair for {pair['model_key']} (skipping)",
                file=sys.stderr,
            )
            continue
        # The primer config was run with --problem regex restricted to the
        # ablation set, so its problem_scores only meaningfully cover those
        # problems. Restrict the export to problems where the primer config
        # actually attempted variants (ie. has at least one valid item).
        primer_attempted = {
            it["problem"]
            for it in primer["items"]
            if it["error_type"] is None
        }
        baseline_scores = {ps["problem"]: ps["score"] for ps in baseline["problem_scores"]}
        primer_scores = {ps["problem"]: ps["score"] for ps in primer["problem_scores"]}
        for problem_id in sorted(primer_attempted):
            base = baseline_scores.get(problem_id, 0.0)
            prim = primer_scores.get(problem_id, 0.0)
            rows.append(
                {
                    "model_key": pair["model_key"],
                    "model_display": pair["model_display"],
                    "baseline_config": pair["baseline_config"],
                    "primer_config": pair["primer_config"],
                    "problem_id": problem_id,
                    "baseline_score": round(base, 6),
                    "primer_score": round(prim, 6),
                    "delta": round(prim - base, 6),
                }
            )
    write_csv(
        DATA_DIR / "primer_ablation.csv",
        [
            "model_key",
            "model_display",
            "baseline_config",
            "primer_config",
            "problem_id",
            "baseline_score",
            "primer_score",
            "delta",
        ],
        rows,
    )
    print(f"  primer_ablation.csv: {len(rows)} rows")


def export_missing_by_status() -> None:
    """Refresh `manuscript/data/missing_by_status.csv` via scripts/missing_by_status.py.

    Run as a subprocess so the K=1 sensitivity stays in sync with bench.db
    on every paper-repro pass without re-implementing the logic here.
    """
    script = ROOT / "scripts" / "missing_by_status.py"
    if not script.exists():
        print(f"  WARNING: {script} not found, skipping K=1 sensitivity refresh", file=sys.stderr)
        return
    try:
        subprocess.run(
            ["python", str(script)],
            check=True,
            cwd=ROOT,
            capture_output=True,
        )
        print("  missing_by_status.csv: refreshed via scripts/missing_by_status.py")
    except subprocess.CalledProcessError as e:
        print(
            f"  WARNING: missing_by_status.py failed ({e.returncode}); "
            f"stderr: {e.stderr.decode()[:200] if e.stderr else ''}",
            file=sys.stderr,
        )


def main() -> None:
    print("Exporting paper data...")
    problem_meta = load_problem_metadata()
    reports = collect_reports()
    export_problem_catalog(problem_meta)
    export_leaderboard(reports)
    export_consolidated_scores(reports)
    export_item_scores(reports)
    export_dimension_scores(reports, problem_meta)
    export_family_scores(reports)
    export_run_metrics(reports)
    export_tool_impact(reports)
    export_model_summary(reports)
    export_coverage(reports)
    export_primer_ablation(reports)
    export_missing_by_status()
    print("Done.")


if __name__ == "__main__":
    main()
