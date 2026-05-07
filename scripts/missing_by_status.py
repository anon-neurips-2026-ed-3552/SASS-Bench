"""Per-config breakdown of missing items by error type, under both
best-of-N (current paper policy) and K=1 first-attempt (fairness sensitivity).

For each `config_name` in `results/bench.db`, computes how many of the
corpus's (problem, variant) tuples land in each terminal status under two
policies:

  best_of:  "any run for this config recorded status='valid' for this
             (problem, variant) → count as valid; otherwise the latest run's
             status; otherwise not_attempted." This matches the consolidated
             report behavior used in the paper.

  k1:       "the EARLIEST run for this config that recorded a row for this
             (problem, variant) determines the status — later retries are
             ignored. If no run touched the tuple, count as not_attempted."
             This is the K=1-fairness sensitivity check: every config gets
             one shot per item, normalizing the retry-budget asymmetry.

Both policies use only the items table — no consolidated report is consulted —
so this script reflects the raw DB and can be re-run after any DB update.

Outputs:
    manuscript/data/missing_by_status.csv

CSV columns (per config):
    config_name
    total                        -- corpus size (135 = sum of variants over 50 problems)
    num_runs                     -- number of runs in DB for this config
                                    (retry budget used; high = many reruns)
    bestof_valid
    bestof_server_error
    bestof_client_error
    bestof_parse_error
    bestof_not_attempted
    bestof_coverage_pct
    bestof_score                 -- benchmark score under best-of-N (RFC-0002:C-SCORE
                                    aggregation: problem-mean of variant-means;
                                    missing variants count as 0).
    k1_valid
    k1_server_error
    k1_client_error
    k1_parse_error
    k1_not_attempted
    k1_coverage_pct
    k1_score                     -- same aggregation under K=1 first-attempt.
    score_delta                  -- bestof_score - k1_score (how much retries lift)

The script is read-only on the database.
"""
from __future__ import annotations

import csv
import sqlite3
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "results" / "bench.db"
OUT_CSV = ROOT / "manuscript" / "data" / "missing_by_status.csv"


def corpus_tuples() -> set[tuple[str, str]]:
    """Return the set of (problem, variant) tuples expected in the corpus."""
    tuples: set[tuple[str, str]] = set()
    problems_dir = ROOT / "problems"
    for pdir in sorted(problems_dir.iterdir()):
        if not pdir.is_dir():
            continue
        for vdir in sorted(pdir.iterdir()):
            if not vdir.is_dir():
                continue
            if (vdir / "agent.json").exists() or (vdir / "full.json").exists():
                tuples.add((pdir.name, vdir.name))
    return tuples


def per_config_breakdown(
    db: sqlite3.Connection, expected: set[tuple[str, str]]
) -> dict[str, dict[str, dict[str, int | float]]]:
    """Aggregate per-(config, policy) status counts and benchmark scores.

    Returns: {config_name: {policy: {status_count_or_score_keys: int|float}}}
    where policy ∈ {"bestof", "k1"}.
    """
    rows = db.execute(
        "SELECT r.config_name, i.problem, i.variant, i.status, i.item_score, r.timestamp "
        "FROM items i JOIN runs r USING(run_id) "
        "ORDER BY r.config_name, i.problem, i.variant, r.timestamp ASC"
    ).fetchall()

    # bestof[config][(problem, variant)] = (best_status, best_item_score)
    #   If any row is valid, prefer that and use its item_score.
    #   Otherwise track the LATEST row's status.
    # k1[config][(problem, variant)] = (status, item_score) from the FIRST row.
    bestof: dict[str, dict[tuple[str, str], tuple[str, float]]] = defaultdict(dict)
    k1: dict[str, dict[tuple[str, str], tuple[str, float]]] = defaultdict(dict)

    for config_name, problem, variant, status, item_score, timestamp in rows:
        key = (problem, variant)
        score = float(item_score) if item_score is not None else 0.0

        # K=1 first attempt: only set if not already seen
        if key not in k1[config_name]:
            k1[config_name][key] = (status, score)

        # Best-of: prefer valid; else update to latest (rows are ASC by ts so
        # later overwrites earlier).
        existing = bestof[config_name].get(key)
        if existing is None:
            bestof[config_name][key] = (status, score)
        else:
            cur_status, cur_score = existing
            if cur_status == "valid":
                # Already valid; keep it (we already have a valid score).
                continue
            if status == "valid":
                bestof[config_name][key] = (status, score)
            else:
                # Both non-valid: keep the LATEST (rows are ASC so update).
                bestof[config_name][key] = (status, score)

    summary: dict[str, dict[str, dict[str, int | float]]] = {}
    statuses = ("valid", "server_error", "client_error", "parse_error", "not_attempted")
    for config_name in set(bestof) | set(k1):
        summary[config_name] = {}
        for policy_name, view in (("bestof", bestof[config_name]), ("k1", k1[config_name])):
            counts = {k: 0 for k in statuses}
            score_by_problem: dict[str, list[float]] = defaultdict(list)
            for key in expected:
                if key in view:
                    s, sc = view[key]
                    if s == "valid":
                        counts["valid"] += 1
                        score_by_problem[key[0]].append(sc)
                    elif s in counts:
                        counts[s] += 1
                        score_by_problem[key[0]].append(0.0)
                    else:
                        counts["parse_error"] += 1
                        score_by_problem[key[0]].append(0.0)
                else:
                    counts["not_attempted"] += 1
                    score_by_problem[key[0]].append(0.0)
            # benchmark score = mean over problems of mean over variants
            problem_means = [
                sum(scores) / len(scores) for scores in score_by_problem.values()
            ]
            score = sum(problem_means) / len(problem_means) if problem_means else 0.0
            summary[config_name][policy_name] = {**counts, "score": score}
    return summary


def num_runs_per_config(db: sqlite3.Connection) -> dict[str, int]:
    rows = db.execute(
        "SELECT config_name, COUNT(*) FROM runs GROUP BY config_name"
    ).fetchall()
    return {r[0]: int(r[1]) for r in rows}


def main() -> None:
    expected = corpus_tuples()
    total = len(expected)
    print(f"corpus tuples: {total}")

    db = sqlite3.connect(DB_PATH)
    summary = per_config_breakdown(db, expected)
    n_runs = num_runs_per_config(db)
    db.close()

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "config_name", "total", "num_runs",
        "bestof_valid", "bestof_server_error", "bestof_client_error",
        "bestof_parse_error", "bestof_not_attempted",
        "bestof_coverage_pct", "bestof_score",
        "k1_valid", "k1_server_error", "k1_client_error",
        "k1_parse_error", "k1_not_attempted",
        "k1_coverage_pct", "k1_score",
        "score_delta",
    ]
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for config_name in sorted(summary):
            b = summary[config_name]["bestof"]
            k = summary[config_name]["k1"]
            w.writerow({
                "config_name": config_name,
                "total": total,
                "num_runs": n_runs.get(config_name, 0),
                "bestof_valid": b["valid"],
                "bestof_server_error": b["server_error"],
                "bestof_client_error": b["client_error"],
                "bestof_parse_error": b["parse_error"],
                "bestof_not_attempted": b["not_attempted"],
                "bestof_coverage_pct": f"{100.0 * b['valid'] / total:.1f}",
                "bestof_score": f"{b['score']:.4f}",
                "k1_valid": k["valid"],
                "k1_server_error": k["server_error"],
                "k1_client_error": k["client_error"],
                "k1_parse_error": k["parse_error"],
                "k1_not_attempted": k["not_attempted"],
                "k1_coverage_pct": f"{100.0 * k['valid'] / total:.1f}",
                "k1_score": f"{k['score']:.4f}",
                "score_delta": f"{b['score'] - k['score']:+.4f}",
            })

    print(f"wrote {OUT_CSV}")
    print()
    print(
        f"{'config_name':50s} {'runs':>5} "
        f"{'bo_val':>6} {'bo_cov':>6} {'bo_sc':>6} | "
        f"{'k1_val':>6} {'k1_cov':>6} {'k1_sc':>6} {'Δsc':>7}"
    )
    # Sort by best-of score desc to mirror leaderboard ordering
    for config_name in sorted(summary, key=lambda c: -summary[c]["bestof"]["score"]):
        b = summary[config_name]["bestof"]
        k = summary[config_name]["k1"]
        print(
            f"{config_name:50s} {n_runs.get(config_name, 0):>5} "
            f"{b['valid']:>6} {100.0 * b['valid'] / total:>5.1f}% {b['score']:>6.4f} | "
            f"{k['valid']:>6} {100.0 * k['valid'] / total:>5.1f}% {k['score']:>6.4f} "
            f"{b['score'] - k['score']:>+7.4f}"
        )


if __name__ == "__main__":
    main()
