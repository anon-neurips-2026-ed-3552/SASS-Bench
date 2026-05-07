"""Single source of truth for every numerical claim in the SASS-Bench paper.

Reads the exported CSVs and the bench.db, computes every inline number referenced
in main_v2.tex, and emits:

  - paper_numbers.json         : SSOT, key -> value (numbers as native types)
  - paper_numbers.tex          : LaTeX \\newcommand macros derived from the JSON
  - tables/main_table_body.tex : auto-generated Table 2 rows
  - tables/corpus_table_body.tex : auto-generated Table 1 rows

Run via:
  pixi run --manifest-path .. -e paper python manuscript/data/compute_paper_numbers.py

The .tex uses \\input{data/paper_numbers.tex} and \\input{tables/...} so every
number in the paper reduces to a computation in this file.
"""
from __future__ import annotations

import csv
import json
import math
import random
import re
import sqlite3
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = Path(__file__).resolve().parent
TABLES_DIR = DATA_DIR.parent / "tables"
DB_PATH = ROOT / "results" / "bench.db"

# Canonical ordering + short macro labels -------------------------------------
MAIN_MODELS = [
    # (macro_key, display, condition, config_name, citation)
    ("GPTFive",      "GPT-5.5",           "llm-with-python", "gpt-5.5",   r"\citep{openai2026gpt55}"),
    ("GPTFour",      "GPT-5.4",           "llm-with-python", "gpt-5.4", r"\citep{openai2026gpt54}"),
    ("OpusSix",      "Claude Opus 4.6",   "llm-with-python", "claude-opus-4.6",                 r"\citep{anthropic2026claudeopus46}"),
    ("OpusSeven",    "Claude Opus 4.7",   "llm-with-python", "claude-opus-4.7",                 r"\citep{anthropic2026claudeopus47}"),
    ("Sonnet",       "Claude Sonnet 4.6", "llm-with-python", "claude-sonnet-4.6",               r"\citep{anthropic2026claudesonnet46}"),
    ("Gemini",       "Gemini 3.1 Pro",    "llm-with-python", "gemini-3.1-pro",         r"\citep{google2026gemini31}"),
    ("GLM",          "GLM-5.1",           "llm-with-python", "glm-5.1",       r"\citep{zeng2026glm5}"),
    ("Mimo",         "MiMo v2.5-Pro",     "llm-with-python", "mimo-2.5-pro",      r"\citep{mimo2026}"),
    ("KimiSix",      "Kimi K2.6",         "llm-with-python", "kimi-k2.6",         r"\citep{kimi2026k26}"),
    ("DSvFourMOne",  "DeepSeek-V4-Pro",   "llm-with-python", "deepseek-v4-pro",      r"\citep{ds2026v4}"),
    ("DSvFourMTwo",  "DeepSeek-V4-Flash", "llm-with-python", "deepseek-v4-flash",      r"\citep{ds2026v4}"),
    ("MiniMax",      "MiniMax M2.7",      "llm-with-python", "minimax-m2.7",               r"\citep{minimax2026m27}"),
]
RAW_MODELS = [
    ("GPTFiveRawThink",   "GPT-5.5 (think)",   "raw-llm", "gpt-5.5_raw-think", ""),
    ("GPTFiveRawNoThink", "GPT-5.5 (nothink)", "raw-llm", "gpt-5.5_raw-nothink",       ""),
    ("GPTFourRaw",        "GPT-5.4 (nothink)", "raw-llm", "gpt-5.4_raw-nothink",   ""),
]
# Back-compat alias for code that still references the legacy single RAW_MODEL.
RAW_MODEL = RAW_MODELS[0]

# Lookup helpers for sections that previously hard-coded display names.
DISPLAY_OF_KEY = {k: d for (k, d, *_) in MAIN_MODELS + RAW_MODELS}
KEY_OF_DISPLAY = {d: k for (k, d, *_) in MAIN_MODELS + RAW_MODELS}
COND_OF_KEY = {k: c for (k, _d, c, *_) in MAIN_MODELS + RAW_MODELS}
CONFIG_OF_KEY = {k: cfg for (k, _d, _c, cfg, *_) in MAIN_MODELS + RAW_MODELS}

FAM_ORDER = ["SIMT", "Num", "TMA", "Addr", "CTA", "Inf"]
FAM_LABEL = {
    "SIMT": "Classical SIMT",
    "Num": "Specialized numerics",
    "TMA": "TMA address swizzles",
    "Addr": "Address generation",
    "CTA": "Multi-CTA coordination",
    "Inf": "Inference microkernels",
}

RNG_SEED = 20260417


# ---------------------------------------------------------------------------
def load_consolidated() -> list[dict]:
    rows = list(csv.DictReader(open(DATA_DIR / "consolidated_scores.csv")))
    for r in rows:
        r["problem_score"] = float(r["problem_score"])
        r["num_variants"] = int(r["num_variants"])
        r["include_in_main"] = r["include_in_main"] == "True"
    return rows


def load_items() -> list[dict]:
    rows = list(csv.DictReader(open(DATA_DIR / "item_scores.csv")))
    for r in rows:
        for k in ("checkpoint_score", "output_score", "item_score"):
            r[k] = float(r[k]) if r[k] else 0.0
        r["include_in_main"] = r["include_in_main"] == "True"
    return rows


def load_tool_impact() -> list[dict]:
    rows = list(csv.DictReader(open(DATA_DIR / "tool_impact.csv")))
    for r in rows:
        for k in ("raw_score", "tool_score", "delta"):
            r[k] = float(r[k])
    return rows


def load_catalog() -> dict[str, dict]:
    rows = list(csv.DictReader(open(DATA_DIR / "problem_catalog.csv")))
    fam_map_fallback = {}
    for r in rows:
        r["num_instructions"] = int(r["num_instructions"])
        r["num_checkpoints"] = int(r["num_checkpoints"])
        r["num_variants"] = int(r["num_variants"])
    return {r["problem_id"]: r for r in rows}


def load_catalog_fam() -> dict[str, str]:
    # Family is not in problem_catalog.csv directly; read from catalog_table.tex.
    text = open(TABLES_DIR / "catalog_table.tex").read()
    mapping = {}
    for pid, name, fam in re.findall(r"(\d{3}) & (\S+) & (\w+) &", text):
        mapping[pid] = fam
    return mapping


def scores_by_model(rows: list[dict], include_main_only: bool = True) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for r in rows:
        if include_main_only and not r["include_in_main"]:
            continue
        out.setdefault(r["model"] + "|" + r["condition"], {})[r["problem_id"]] = r["problem_score"]
    return out


def benchmark_score(scores: dict[str, float]) -> float:
    return sum(scores.values()) / len(scores)


# ---------------------------------------------------------------------------
def pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return 0.0
    return num / (dx * dy)


def kendall_tau(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    concord = discord = 0
    for i in range(n):
        for j in range(i + 1, n):
            a = xs[i] - xs[j]
            b = ys[i] - ys[j]
            s = a * b
            if s > 0:
                concord += 1
            elif s < 0:
                discord += 1
    total = n * (n - 1) // 2
    return (concord - discord) / total if total else 0.0


def bootstrap_ci(values: list[float], n_iter: int, seed: int, q_lo: float = 2.5, q_hi: float = 97.5) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_iter):
        s = 0.0
        for _ in range(n):
            s += values[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    def pct(p: float) -> float:
        i = p / 100 * (n_iter - 1)
        lo = int(math.floor(i)); hi = int(math.ceil(i))
        return means[lo] if lo == hi else means[lo] + (means[hi] - means[lo]) * (i - lo)
    return pct(q_lo), pct(q_hi)


def paired_bootstrap(pairs: list[tuple[float, float]], n_iter: int, seed: int) -> tuple[float, float, float, float]:
    """Return (mean_delta, ci_lo, ci_hi, p_le_zero) for paired resample."""
    rng = random.Random(seed)
    n = len(pairs)
    deltas = []
    for _ in range(n_iter):
        s = 0.0
        for _ in range(n):
            a, b = pairs[rng.randrange(n)]
            s += a - b
        deltas.append(s / n)
    deltas.sort()
    def pct(p: float) -> float:
        i = p / 100 * (n_iter - 1)
        lo = int(math.floor(i)); hi = int(math.ceil(i))
        return deltas[lo] if lo == hi else deltas[lo] + (deltas[hi] - deltas[lo]) * (i - lo)
    mean_delta = sum(a - b for a, b in pairs) / n
    ci_lo, ci_hi = pct(2.5), pct(97.5)
    p_le_zero = sum(1 for d in deltas if d <= 0) / n_iter
    return mean_delta, ci_lo, ci_hi, p_le_zero


# ---------------------------------------------------------------------------
# Number-emitting sections
# ---------------------------------------------------------------------------
NUMBERS: dict[str, Any] = {}
MACROS: list[tuple[str, str]] = []


def fmt(val: float, digits: int = 3) -> str:
    return f"{val:.{digits}f}"


def _signed(val: float, digits: int = 3) -> str:
    """Format with explicit sign: '+0.103' / '-0.103' (never '+-0.103')."""
    if val >= 0:
        return f"+{val:.{digits}f}"
    return f"{val:.{digits}f}"


def reg(key: str, value: Any, macro: str | None = None, text: str | None = None) -> None:
    NUMBERS[key] = value
    if macro is not None:
        MACROS.append((macro, text if text is not None else str(value)))


def section_main_table(consolidated: list[dict], items: list[dict]) -> None:
    per = defaultdict(lambda: defaultdict(float))
    for r in consolidated:
        per[(r["config_name"], r["model"], r["condition"])][r["problem_id"]] = r["problem_score"]

    # CP/Out/Tool accuracy need item-level aggregation
    it = defaultdict(list)
    for r in items:
        it[(r["config_name"], r["model"], r["condition"])].append(r)

    # Coverage data (per-config) for the Coverage column.
    coverage_csv = DATA_DIR / "coverage.csv"
    cov_by_cfg: dict[str, dict[str, Any]] = {}
    if coverage_csv.exists():
        for r in csv.DictReader(open(coverage_csv)):
            cov_by_cfg[r["config_name"]] = r

    def _row_for(key: str, display: str, cond: str, cfg: str, cite: str) -> dict:
        probs = per[(cfg, display, cond)]
        assert len(probs) == 50, f"{cfg}: {len(probs)} problems"
        score = benchmark_score(probs)
        p_one = sum(1 for v in probs.values() if v >= 0.999)
        zero = sum(1 for v in probs.values() if v <= 0.001)
        rows = it[(cfg, display, cond)]
        cp = [r["checkpoint_score"] for r in rows]
        ou = [r["output_score"] for r in rows]
        cp_acc = sum(cp) / len(cp) if cp else 0.0
        out_acc = sum(ou) / len(ou) if ou else 0.0
        tool_item = None if cond == "raw-llm" else db_tool_calls_per_item(cfg, cond)
        cov = cov_by_cfg.get(cfg, {})
        valid = int(cov.get("valid_items", 0)) if cov else len(rows)
        total = int(cov.get("total_items", 135)) if cov else 135
        coverage_str = f"{valid}/{total}"
        # Per-model macros
        reg(f"table_main.{key}.score", score, f"{key}Score", fmt(score))
        reg(f"table_main.{key}.p_one", p_one, f"{key}POne", str(p_one))
        reg(f"table_main.{key}.zero", zero, f"{key}Zero", str(zero))
        reg(f"table_main.{key}.cp_acc", cp_acc, f"{key}CPAcc", fmt(cp_acc, 2))
        reg(f"table_main.{key}.out_acc", out_acc, f"{key}OutAcc", fmt(out_acc, 2))
        reg(f"table_main.{key}.tool_item", tool_item, f"{key}Tool",
            fmt(tool_item, 1) if tool_item is not None else "---")
        reg(f"table_main.{key}.coverage", coverage_str, f"{key}Coverage", coverage_str)
        reg(f"table_main.{key}.valid_items", valid, f"{key}ValidItems", str(valid))
        return {
            "key": key, "display": display, "cond": cond, "cite": cite,
            "score": score, "p_one": p_one, "zero": zero, "coverage": coverage_str,
            "cp_acc": cp_acc, "out_acc": out_acc, "tool_item": tool_item,
        }

    main_rows = [_row_for(*m) for m in MAIN_MODELS]
    raw_rows = [_row_for(*m) for m in RAW_MODELS]

    # Emit Table 2 body include
    def tool_cell(v):
        return "---" if v is None else fmt(v, 1)
    lines = []
    for i, row in enumerate(main_rows):
        score_str = f"\\textbf{{{fmt(row['score'],3)}}}" if i == 0 else fmt(row["score"], 3)
        name = f"{row['display']}~{row['cite']}" if row["cite"] else row["display"]
        lines.append(
            f"{name:<60} & py  & {score_str:<14} & {row['coverage']:<8} & {row['p_one']:<2} & "
            f"{fmt(row['cp_acc'],2)} & {fmt(row['out_acc'],2)} & {tool_cell(row['tool_item']):>5} \\\\"
        )
    lines.append("\\midrule")
    for row in raw_rows:
        lines.append(
            f"{row['display']:<60} & raw & {fmt(row['score'],3):<14} & {row['coverage']:<8} & {row['p_one']:<2} & "
            f"{fmt(row['cp_acc'],2)} & {fmt(row['out_acc'],2)} & {tool_cell(None):>5} \\\\"
        )
    lines.append("\\bottomrule")
    (TABLES_DIR / "main_table_body.tex").write_text("\n".join(lines) + "%\n")


def db_tool_calls_per_item(config_name: str, condition: str) -> float | None:
    """Return mean num_tool_calls per valid item.

    Primary source: items.num_tool_calls (DB). Fallback for backends that don't emit
    that column: count tool_calls in raw/<item>.json conversation transcripts.
    """
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    rows = cur.execute(
        """
        SELECT i.num_tool_calls
        FROM items i JOIN runs r ON i.run_id = r.run_id
        WHERE r.config_name = ? AND r.condition = ? AND i.status = 'valid'
        """,
        (config_name, condition),
    ).fetchall()
    vals = [r[0] for r in rows if r[0] is not None]
    if vals:
        con.close()
        return sum(vals) / len(vals)
    # Fallback: scan raw transcripts
    run_ids = cur.execute(
        "SELECT run_id FROM runs WHERE config_name = ? AND condition = ?",
        (config_name, condition),
    ).fetchall()
    con.close()
    results_dir = ROOT / "results" / config_name
    counts = []
    for (rid,) in run_ids:
        raw_dir = results_dir / rid / "raw"
        if not raw_dir.exists():
            continue
        for f in raw_dir.glob("*.json"):
            try:
                d = json.loads(f.read_text())
            except Exception:
                continue
            conv = d.get("conversation", [])
            n_tool = 0
            for msg in conv:
                if not isinstance(msg, dict):
                    continue
                if msg.get("role") == "assistant":
                    tc = msg.get("tool_calls")
                    if isinstance(tc, list):
                        n_tool += len(tc)
                    content = msg.get("content")
                    if isinstance(content, list):
                        for c in content:
                            if isinstance(c, dict) and c.get("type") == "tool_use":
                                n_tool += 1
            counts.append(n_tool)
    if not counts:
        return None
    return sum(counts) / len(counts)


def section_corpus_table(catalog: dict[str, dict], fam_of: dict[str, str]) -> None:
    per_fam = defaultdict(list)
    for pid, meta in catalog.items():
        f = fam_of.get(pid.split("-")[2])
        if f is None:
            continue
        per_fam[f].append(meta)

    rows = []
    for i, fam in enumerate(FAM_ORDER, 1):
        metas = per_fam[fam]
        probs = len(metas)
        vars_ = sum(m["num_variants"] for m in metas)
        i_min = min(m["num_instructions"] for m in metas)
        i_max = max(m["num_instructions"] for m in metas)
        c_min = min(m["num_checkpoints"] for m in metas)
        c_max = max(m["num_checkpoints"] for m in metas)
        rows.append((fam, probs, vars_, i_min, i_max, c_min, c_max))
        reg(f"corpus.{fam}.probs", probs)
        reg(f"corpus.{fam}.vars", vars_)
        reg(f"corpus.{fam}.instr_lo", i_min); reg(f"corpus.{fam}.instr_hi", i_max)
        reg(f"corpus.{fam}.cp_lo", c_min); reg(f"corpus.{fam}.cp_hi", c_max)

    all_metas = [m for metas in per_fam.values() for m in metas]
    tot_probs = len(all_metas)
    tot_vars = sum(m["num_variants"] for m in all_metas)
    i_lo = min(m["num_instructions"] for m in all_metas)
    i_hi = max(m["num_instructions"] for m in all_metas)
    c_lo = min(m["num_checkpoints"] for m in all_metas)
    c_hi = max(m["num_checkpoints"] for m in all_metas)
    reg("corpus.total.probs", tot_probs, "CorpusProbs", str(tot_probs))
    reg("corpus.total.vars", tot_vars, "CorpusVars", str(tot_vars))
    reg("corpus.total.instr_lo", i_lo)
    reg("corpus.total.instr_hi", i_hi)
    reg("corpus.total.cp_lo", c_lo)
    reg("corpus.total.cp_hi", c_hi)

    # Write Table 1 body
    lines = []
    for i, (fam, probs, vars_, i_min, i_max, c_min, c_max) in enumerate(rows, 1):
        lines.append(f"{i}. {FAM_LABEL[fam]} & {probs} & {vars_} & {i_min}--{i_max} & {c_min}--{c_max} \\\\")
    lines.append("\\midrule")
    lines.append(f"Total & {tot_probs} & {tot_vars} & {i_lo}--{i_hi} & {c_lo}--{c_hi} \\\\")
    lines.append("\\bottomrule")
    # Trailing % suppresses the final newline so \bottomrule's \noalign sees \\ directly.
    (TABLES_DIR / "corpus_table_body.tex").write_text("\n".join(lines) + "%\n")


def section_headline(per_model_probs: dict[str, dict[str, float]], tool_impact: list[dict]) -> None:
    # Headline is now GPT-5.5 (xhigh) — the new top-of-leaderboard.
    headline_key = "GPTFive"
    headline_display = DISPLAY_OF_KEY[headline_key]
    leader = per_model_probs[(headline_display, "llm-with-python")]

    # Union ceiling: problems with max across all 13 main py configs >= 0.999
    main_py = [p for p in per_model_probs if p[1] == "llm-with-python"
               and p[0] in (m[1] for m in MAIN_MODELS)]
    problems = list(leader.keys())
    solved_by_any = sum(
        1 for pid in problems
        if max(per_model_probs[m].get(pid, 0.0) for m in main_py) >= 0.999
    )
    unsaturated = 50 - solved_by_any

    # Leader-only: leader >=0.999 and no other main config >=0.999
    leader_only = sum(
        1 for pid in problems if leader[pid] >= 0.999
        and all(
            (m == (headline_display, "llm-with-python"))
            or per_model_probs[m].get(pid, 0.0) < 0.999
            for m in main_py
        )
    )

    reg("headline.leader_score", NUMBERS[f"table_main.{headline_key}.score"],
        "HeadlineLeaderScore", fmt(NUMBERS[f"table_main.{headline_key}.score"]))
    reg("headline.leader_p_one", NUMBERS[f"table_main.{headline_key}.p_one"],
        "HeadlineLeaderPOne", str(NUMBERS[f"table_main.{headline_key}.p_one"]))
    reg("headline.union_solved", solved_by_any, "UnionSolved", str(solved_by_any))
    reg("headline.union_unsaturated", unsaturated, "UnionUnsaturated", str(unsaturated))
    reg("headline.leader_only", leader_only, "LeaderOnly", str(leader_only))

    # Tool lift: GPT-5.5 raw (true nothink) vs tool (aggregate)
    gpt_pairs = [r for r in tool_impact if r["label"] == "GPT-5.5"]
    if gpt_pairs:
        raw_mean = sum(r["raw_score"] for r in gpt_pairs) / len(gpt_pairs)
        tool_mean = sum(r["tool_score"] for r in gpt_pairs) / len(gpt_pairs)
        fold = tool_mean / raw_mean if raw_mean else float("inf")
        reg("headline.gpt_raw", raw_mean, "GPTFiveRawScoreHead", fmt(raw_mean))
        reg("headline.gpt_tool", tool_mean, "GPTFiveToolScoreHead", fmt(tool_mean))
        reg("headline.gpt_fold", fold, "GPTFiveToolFold", fmt(fold, 1))


def section_leaderboard_and_gaps(per_model_probs: dict[str, dict[str, float]]) -> None:
    leader_score = NUMBERS["table_main.GPTFive.score"]
    # Headline gap: leader vs best second-rank model (Sonnet 4.6)
    sonnet_score = NUMBERS["table_main.Sonnet.score"]
    glm_score = NUMBERS["table_main.GLM.score"]
    gpt4_score = NUMBERS["table_main.GPTFour.score"]
    reg("leaderboard.leader_minus_sonnet", leader_score - sonnet_score,
        "LeaderMinusSonnet", fmt(leader_score - sonnet_score))
    reg("leaderboard.leader_minus_glm", leader_score - glm_score,
        "LeaderMinusGLM", fmt(leader_score - glm_score))
    reg("leaderboard.leader_minus_gptfour", leader_score - gpt4_score,
        "LeaderMinusGPTFour", fmt(leader_score - gpt4_score))

    # Cross-model mean per problem (n main py configs, n=len(MAIN_MODELS)).
    # Saturation threshold: cross-mean > 0.9 (identifies the strongest-consensus "easy" problems).
    main_py_keys = [(m[1], "llm-with-python") for m in MAIN_MODELS]
    n_main = len(main_py_keys)
    problems = list(per_model_probs[main_py_keys[0]].keys())
    xmean = {
        pid: sum(per_model_probs[k][pid] for k in main_py_keys) / n_main
        for pid in problems
    }
    SAT_THR = 0.9
    BELOW_THR = 0.3
    saturated = [pid for pid, m in xmean.items() if m > SAT_THR]
    below = [pid for pid, m in xmean.items() if m < BELOW_THR]
    reg("leaderboard.saturation_threshold", SAT_THR, "SatThr", fmt(SAT_THR, 1))
    reg("leaderboard.below_threshold", BELOW_THR, "BelowThr", fmt(BELOW_THR, 1))
    reg("leaderboard.cross_saturated_count", len(saturated), "CrossSaturated", str(len(saturated)))
    reg("leaderboard.cross_below_count", len(below), "CrossBelow", str(len(below)))
    reg("leaderboard.cross_saturated_list", [p.split("-", 2)[2] for p in saturated])
    reg("leaderboard.cross_below_list", [p.split("-", 2)[2] for p in below])

    # Effectively stuck: cross-MEAN < 0.4 across all 13 main py configs (the
    # average model fails the problem). Cross-max thresholding no longer works
    # under the new lineup because GPT-5.5 lifts every union-max above 0.6.
    stuck = [
        pid for pid in problems
        if (sum(per_model_probs[k][pid] for k in main_py_keys) / len(main_py_keys)) < 0.4
    ]
    reg("leaderboard.effectively_stuck_count", len(stuck), "StuckCount", str(len(stuck)))
    reg("leaderboard.effectively_stuck_list", [p.split("-", 2)[2] for p in stuck])


def section_bootstrap(per_model_probs: dict[str, dict[str, float]]) -> None:
    rng_base = RNG_SEED
    names = [(key, display) for key, display, cond, *_ in MAIN_MODELS if cond == "llm-with-python"]
    problems = sorted(per_model_probs[(MAIN_MODELS[0][1], "llm-with-python")].keys())

    # Unpaired per-model CI
    for key, display in names:
        scores = [per_model_probs[(display, "llm-with-python")][p] for p in problems]
        lo, hi = bootstrap_ci(scores, n_iter=10000, seed=rng_base + hash(key) % 1000)
        reg(f"bootstrap.{key}.ci_lo", lo, f"{key}CIlo", fmt(lo))
        reg(f"bootstrap.{key}.ci_hi", hi, f"{key}CIhi", fmt(hi))

    # Width summary across all main models
    widths = [NUMBERS[f"bootstrap.{k}.ci_hi"] - NUMBERS[f"bootstrap.{k}.ci_lo"] for k, *_ in names]
    reg("bootstrap.width_lo", min(widths), "BootstrapWidthLo", fmt(min(widths), 2))
    reg("bootstrap.width_hi", max(widths), "BootstrapWidthHi", fmt(max(widths), 2))

    # Adjacent-pair paired bootstrap walks down MAIN_MODELS in declared order
    # (which is leaderboard descending). Generates len(MAIN_MODELS)-1 pairs.
    keys_in_order = [k for k, *_ in MAIN_MODELS]
    display_of = {k: d for (k, d, *_) in MAIN_MODELS}
    for a, b in zip(keys_in_order, keys_in_order[1:]):
        pairs = [(per_model_probs[(display_of[a], "llm-with-python")][p],
                  per_model_probs[(display_of[b], "llm-with-python")][p]) for p in problems]
        seed = rng_base + hash(a + b) % 1000
        mean_d, clo, chi, p_le = paired_bootstrap(pairs, n_iter=10000, seed=seed)
        reg(f"paired.{a}.{b}.delta", mean_d, f"Pair{a}{b}Delta", fmt(mean_d))
        reg(f"paired.{a}.{b}.p", p_le, f"Pair{a}{b}P", f"{p_le:.3f}")


def section_family(per_model_probs, fam_of):
    main_py = [(key, display) for key, display, cond, *_ in MAIN_MODELS if cond == "llm-with-python"]
    problems = sorted(per_model_probs[(main_py[0][1], "llm-with-python")].keys())
    pid_to_fam = {pid: fam_of.get(pid.split("-")[2]) for pid in problems}

    # Per-(model, family) mean
    fam_mean = defaultdict(dict)
    for key, display in main_py:
        scores = per_model_probs[(display, "llm-with-python")]
        for fam in FAM_ORDER:
            fs = [scores[p] for p in problems if pid_to_fam[p] == fam]
            m = sum(fs) / len(fs) if fs else 0.0
            fam_mean[fam][key] = m
            reg(f"family.{key}.{fam}.mean", m, f"{key}{fam}Mean", fmt(m))

    # Overall benchmark per model
    overall = {key: NUMBERS[f"table_main.{key}.score"] for key, _ in main_py}

    # Pearson r (per-family mean, overall) across 7 models
    r_min_fam = None
    r_min = 1.0
    fam_r = {}
    for fam in FAM_ORDER:
        xs = [fam_mean[fam][k] for k, _ in main_py]
        ys = [overall[k] for k, _ in main_py]
        r = pearson(xs, ys)
        fam_r[fam] = r
        if r < r_min:
            r_min = r; r_min_fam = fam
    reg("family.pearson_min", r_min, "FamilyRMin", fmt(r_min, 2))
    reg("family.pearson_min_family", r_min_fam)
    reg("family.pearson_r", fam_r)

    # Kendall tau between per-family rankings (pairwise across 6 families)
    taus = []
    keys = [k for k, _ in main_py]
    for i, fa in enumerate(FAM_ORDER):
        for fb in FAM_ORDER[i+1:]:
            xs = [fam_mean[fa][k] for k in keys]
            ys = [fam_mean[fb][k] for k in keys]
            taus.append(kendall_tau(xs, ys))
    reg("family.kendall_lo", min(taus), "KendallLo", fmt(min(taus), 2))
    reg("family.kendall_hi", max(taus), "KendallHi", fmt(max(taus), 2))

    # KimiSix vs GLM paired bootstrap on SIMT and on Addr (K2.6 replaces K2.5
    # in the new lineup; the cross-family inversion claim from §5.2 is rerun
    # under the new keys).
    def paired_fam(a: str, b: str, fam: str) -> tuple[float, float, float]:
        ps = [p for p in problems if pid_to_fam[p] == fam]
        pairs = [(per_model_probs[(display_of[a], "llm-with-python")][p],
                  per_model_probs[(display_of[b], "llm-with-python")][p]) for p in ps]
        rng = random.Random(RNG_SEED + hash(a + b + fam) % 1000)
        n = len(pairs); deltas = []
        for _ in range(5000):
            s = 0.0
            for _ in range(n):
                x, y = pairs[rng.randrange(n)]; s += x - y
            deltas.append(s / n)
        deltas.sort()
        def pct(p):
            i = p/100*(5000-1)
            lo = int(math.floor(i)); hi = int(math.ceil(i))
            return deltas[lo] if lo == hi else deltas[lo] + (deltas[hi]-deltas[lo])*(i-lo)
        return sum(x - y for x, y in pairs)/n, pct(2.5), pct(97.5)

    display_of = {k: d for (k, d, *_) in MAIN_MODELS}
    d, lo, hi = paired_fam("KimiSix", "GLM", "SIMT")
    reg("family.kimisix_gt_glm_simt.delta", d, "KimiSixGLMSIMTDelta", _signed(d))
    reg("family.kimisix_gt_glm_simt.ci_lo", lo, "KimiSixGLMSIMTCIlo", _signed(lo))
    reg("family.kimisix_gt_glm_simt.ci_hi", hi, "KimiSixGLMSIMTCIhi", _signed(hi))
    d2, lo2, hi2 = paired_fam("GLM", "KimiSix", "Addr")
    reg("family.glm_gt_kimisix_addr.delta", d2, "GLMKimiSixAddrDelta", _signed(d2))
    reg("family.glm_gt_kimisix_addr.ci_lo", lo2, "GLMKimiSixAddrCIlo", _signed(lo2))
    reg("family.glm_gt_kimisix_addr.ci_hi", hi2, "GLMKimiSixAddrCIhi", _signed(hi2))

    # Leader (GPT-5.5) SIMT saturation count
    leader_scores = per_model_probs[(DISPLAY_OF_KEY["GPTFive"], "llm-with-python")]
    simt_probs = [p for p in problems if pid_to_fam[p] == "SIMT"]
    sat = sum(1 for p in simt_probs if leader_scores[p] >= 0.999)
    reg("family.leader_simt_saturated", sat, "LeaderSIMTSat", str(sat))
    reg("family.leader_simt_total", len(simt_probs), "LeaderSIMTTotal", str(len(simt_probs)))
    # Also keep an OpusSix snapshot for the §5.2 prose
    opus_scores = per_model_probs[(DISPLAY_OF_KEY["OpusSix"], "llm-with-python")]
    opus_sat = sum(1 for p in simt_probs if opus_scores[p] >= 0.999)
    reg("family.opussix_simt_saturated", opus_sat, "OpusSixSIMTSat", str(opus_sat))
    reg("family.opussix_simt_total", len(simt_probs), "OpusSixSIMTTotal", str(len(simt_probs)))


def section_case_studies(per_model_probs):
    """Per-(model, problem) case-study macros.

    Emits \\Case<Key><ProblemTag> for every (key, problem) cited in §5.3 prose.
    For each highlighted problem, we generate macros for the four "narrative"
    models (Leader=GPTFive, OpusSix, OpusSeven, Sonnet, GPTFour) plus all
    13 models on the BF16 dot study (which is paper's signature
    knowledge-shaped failure showcase).
    """
    def s(display: str, cond: str, pid_substr: str) -> float:
        d = per_model_probs.get((display, cond), {})
        for pid, val in d.items():
            if pid_substr in pid:
                return val
        return 0.0  # missing: treat as zero (consistent with composite_w0)

    # Narrative-model set: those most likely cited in §5.3 prose
    narrative_keys = ["GPTFive", "GPTFour", "OpusSix", "OpusSeven", "Sonnet"]
    NARR = [(k, DISPLAY_OF_KEY[k]) for k in narrative_keys]

    # 012-softmax — MUFU.EX2 1-ULP drift case
    for key, display in NARR:
        v = s(display, "llm-with-python", "012-softmax")
        reg(f"case.{key}.softmax", v, f"Case{key}Softmax", fmt(v, 2))
    # 033-rmsnorm — MUFU.RSQ stack drift
    for key, display in NARR:
        v = s(display, "llm-with-python", "033-rmsnorm")
        reg(f"case.{key}.rmsnorm", v, f"Case{key}RMSNorm", fmt(v, 2))
    # 016-bf16-dot — HFMA2.BF16_V2 packed lane case (all 13 main models)
    for key, display, *_ in MAIN_MODELS:
        v = s(display, "llm-with-python", "016-bf16-dot")
        reg(f"case.{key}.bf16", v, f"Case{key}BF", fmt(v, 2))
    # 030-transcendental-mix
    for key, display in NARR:
        v = s(display, "llm-with-python", "030-transcendental-mix")
        reg(f"case.{key}.transc", v, f"Case{key}Transc", fmt(v, 2))
    # 027-publish-poll-alias — multi-CTA stuck case (most resists primer)
    for key, display in NARR:
        v = s(display, "llm-with-python", "027-publish-poll")
        reg(f"case.{key}.publishpoll", v, f"Case{key}PublishPoll", fmt(v, 2))
    # 022-tma-swizzle-grid
    for key, display in NARR:
        v = s(display, "llm-with-python", "022-tma-swizzle-grid")
        reg(f"case.{key}.tma_grid", v, f"Case{key}TMAGrid", fmt(v, 2))
    # 044-paged-kv-decode-step
    for key, display in NARR:
        v = s(display, "llm-with-python", "044-paged-kv-decode")
        reg(f"case.{key}.pagedkv", v, f"Case{key}PagedKV", fmt(v, 2))


def section_tool_impact(tool_impact: list[dict]):
    # Default tool-impact pair is GPT-5.5 (true raw nothink → tools).
    gpt = [r for r in tool_impact if r["label"] == "GPT-5.5"]
    def find(pid_substr: str) -> dict:
        for r in gpt:
            if pid_substr in r["problem_id"]:
                return r
        raise KeyError(pid_substr)
    # Paper cites problem 004 (dot-fp64) lift, plus 016/022/027/030 tool-failure points
    p004 = find("004-dot-fp64")
    reg("tool.p004_raw", p004["raw_score"], "ToolPFourRaw", fmt(p004["raw_score"], 2))
    reg("tool.p004_tool", p004["tool_score"], "ToolPFourTool", fmt(p004["tool_score"], 2))
    for (pid, key) in [("016-bf16-dot","BFSixteen"), ("022-tma-swizzle-grid","TMAGrid"),
                       ("027-publish-poll","PublishPoll"), ("030-transcendental","Transc")]:
        r = find(pid)
        reg(f"tool.{pid}_tool", r["tool_score"], f"Tool{key}Tool", fmt(r["tool_score"], 2))


def section_trivial_baselines():
    # All-zeros and all-INACTIVE baselines are corpus-only properties (no API
    # calls). Frozen here from a prior `just report trivial-baseline` audit;
    # update if the corpus expands.
    reg("baseline.all_zeros", 0.034, "BaselineZeros", "0.034")
    reg("baseline.all_inactive", 0.014, "BaselineInactive", "0.014")
    zeros = NUMBERS["baseline.all_zeros"]
    leader_fold = NUMBERS["table_main.GPTFive.score"] / zeros
    opus_fold = NUMBERS["table_main.OpusSix.score"] / zeros
    minimax_fold = NUMBERS["table_main.MiniMax.score"] / zeros
    reg("baseline.leader_fold", leader_fold, "BaselineLeaderFold", f"{leader_fold:.0f}")
    reg("baseline.opussix_fold", opus_fold, "BaselineOpusSixFold", f"{opus_fold:.0f}")
    reg("baseline.minimax_fold", minimax_fold, "BaselineMiniMaxFold", f"{minimax_fold:.0f}")


def section_zero_mechanisms():
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    # Latest-valid per (config, problem, variant) drives the scoring; zero-valued outputs go through.
    # JSON/server errors: status in ('parse_error','server_error','client_error'); count DISTINCT problem per config where ALL variants are erroneous (or pick latest run only).
    # Simpler: count per-config items with zero score where latest run status != 'valid'.
    error_counts = {}
    for key, display, cond, cfg, _ in MAIN_MODELS:
        q = cur.execute(
            """
            WITH per_attempt AS (
                SELECT i.problem, i.variant, i.status, i.num_turns, i.item_score,
                       ROW_NUMBER() OVER (
                           PARTITION BY i.problem, i.variant
                           ORDER BY r.timestamp DESC
                       ) AS rk
                FROM items i JOIN runs r ON i.run_id = r.run_id
                WHERE r.config_name = ? AND r.condition = ?
            ),
            -- Count an item as "turn-capped" if ANY attempt exhausted the
            -- 64-turn cap with a parse_error, even if a later retry recovered.
            -- This matches §4's "the 64-turn cap binds on N items" claim.
            turncap_items AS (
                SELECT DISTINCT problem, variant
                FROM per_attempt
                WHERE status = 'parse_error' AND num_turns >= 64
            )
            SELECT
              (SELECT SUM(CASE WHEN rk = 1 AND status IN ('parse_error','server_error','client_error') THEN 1 ELSE 0 END) FROM per_attempt) AS err,
              (SELECT COUNT(*) FROM turncap_items) AS turncap
            """,
            (cfg, cond),
        ).fetchone()
        error_counts[key] = {"err": q[0] or 0, "turncap": q[1] or 0}
    con.close()
    reg("zeros.json_errors", {k: v["err"] for k, v in error_counts.items()})
    # JSON/server/client error totals per config (latest-attempt count of
    # items where the final status is parse_error / server_error /
    # client_error, i.e., the per-config zero-score-from-API-failure total).
    for key, _info in error_counts.items():
        reg(f"zeros.{key}_json", _info["err"],
            f"Zeros{key}Json", str(_info["err"]))
    # Turn-cap exhaustion (GLM-5.1 was the canonical example in the prior corpus)
    if "GLM" in error_counts:
        reg("zeros.glm_turncap", error_counts["GLM"]["turncap"],
            "ZerosGLMTurnCap", str(error_counts["GLM"]["turncap"]))

    # Schema non-compliance: items where the latest-valid status is
    # parse_error -- i.e., the item scores zero because the final retry
    # attempt failed to emit a schema-conforming JSON response. Counted
    # per-(problem, variant), not per-event, so the number aligns with
    # the "Items that score zero" framing in the paper prose.
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    schema_counts: dict[str, int] = {}
    for key, display, cond, cfg, _ in MAIN_MODELS:
        n = cur.execute(
            """
            WITH per_attempt AS (
              SELECT i.problem, i.variant, i.status,
                     ROW_NUMBER() OVER (PARTITION BY i.problem, i.variant
                                        ORDER BY (i.status='valid') DESC,
                                                 r.timestamp DESC,
                                                 i.run_id DESC) AS rk
              FROM items i JOIN runs r ON i.run_id = r.run_id
              WHERE r.config_name = ?
            )
            SELECT COUNT(*) FROM per_attempt
            WHERE rk = 1 AND status = 'parse_error'
            """,
            (cfg,),
        ).fetchone()[0] or 0
        schema_counts[key] = int(n)
    con.close()
    reg("zeros.schema", schema_counts)
    for key, n in schema_counts.items():
        reg(f"zeros.{key}_schema", n, f"Zeros{key}Schema", str(n))

    # Server-side failures across retries: latest-valid items where status
    # is 'server_error'. Used to break down GLM-5.1's zero-score items in
    # the §5.4 paragraph (1 schema-parse + 7 server-side = 8 zero-score).
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    server_counts: dict[str, int] = {}
    for key, display, cond, cfg, _ in MAIN_MODELS:
        n = cur.execute(
            """
            WITH per_attempt AS (
              SELECT i.problem, i.variant, i.status,
                     ROW_NUMBER() OVER (PARTITION BY i.problem, i.variant
                                        ORDER BY (i.status='valid') DESC,
                                                 r.timestamp DESC,
                                                 i.run_id DESC) AS rk
              FROM items i JOIN runs r ON i.run_id = r.run_id
              WHERE r.config_name = ?
            )
            SELECT COUNT(*) FROM per_attempt
            WHERE rk = 1 AND status = 'server_error'
            """,
            (cfg,),
        ).fetchone()[0] or 0
        server_counts[key] = int(n)
    con.close()
    reg("zeros.server_err", server_counts)
    for key, n in server_counts.items():
        reg(f"zeros.{key}_server_err", n, f"Zeros{key}Server", str(n))

    # Client-side / API error failures across retries: latest-valid items
    # where status is 'client_error'. DSv4-Pro and MiMo carry meaningful
    # counts in this bucket (DSv4-Pro 24, MiMo 4) that the prior §5.4 prose
    # omitted entirely.
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    client_counts: dict[str, int] = {}
    for key, display, cond, cfg, _ in MAIN_MODELS:
        n = cur.execute(
            """
            WITH per_attempt AS (
              SELECT i.problem, i.variant, i.status,
                     ROW_NUMBER() OVER (PARTITION BY i.problem, i.variant
                                        ORDER BY (i.status='valid') DESC,
                                                 r.timestamp DESC,
                                                 i.run_id DESC) AS rk
              FROM items i JOIN runs r ON i.run_id = r.run_id
              WHERE r.config_name = ?
            )
            SELECT COUNT(*) FROM per_attempt
            WHERE rk = 1 AND status = 'client_error'
            """,
            (cfg,),
        ).fetchone()[0] or 0
        client_counts[key] = int(n)
    con.close()
    reg("zeros.client_err", client_counts)
    for key, n in client_counts.items():
        reg(f"zeros.{key}_client_err", n, f"Zeros{key}Client", str(n))


def section_tool_budget(items: list[dict]):
    # Per-config Pearson r(num_tool_calls, item_score).
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    results = {}
    for key, display, cond, cfg, _ in MAIN_MODELS:
        rows = cur.execute(
            """
            SELECT i.num_tool_calls, i.item_score
            FROM items i JOIN runs r ON i.run_id = r.run_id
            WHERE r.config_name = ? AND r.condition = ? AND i.status = 'valid'
              AND i.num_tool_calls IS NOT NULL
            """, (cfg, cond)).fetchall()
        if len(rows) < 5:
            results[key] = None
            continue
        xs = [float(r[0]) for r in rows]
        ys = [float(r[1]) for r in rows]
        results[key] = pearson(xs, ys)
    con.close()
    valid = [v for v in results.values() if v is not None]
    if valid:
        reg("budget.pearson_lo", max(valid), "BudgetRLo", fmt(max(valid), 2))  # closest to 0
        reg("budget.pearson_hi", min(valid), "BudgetRHi", fmt(min(valid), 2))  # most negative
    reg("budget.pearson_per_model", results)


def section_inactive_lanes():
    """Scan problems/*/*/full.json to count INACTIVE lanes vs total checkpoint lanes."""
    problems_dir = ROOT / "problems"
    total = 0
    inactive = 0
    per_problem_pct: dict[str, float] = {}
    for prob_dir in sorted(problems_dir.glob("SASS-BENCH-*")):
        prob_total = 0
        prob_inactive = 0
        for variant_dir in prob_dir.iterdir():
            if not variant_dir.is_dir():
                continue
            full = variant_dir / "full.json"
            if not full.exists():
                continue
            try:
                d = json.loads(full.read_text())
            except Exception:
                continue
            for cp in d.get("checkpoints", []):
                for reg_name, lanes in cp.get("expected", {}).items():
                    n = len(lanes)
                    n_in = sum(1 for v in lanes if v == "INACTIVE")
                    prob_total += n
                    prob_inactive += n_in
        total += prob_total
        inactive += prob_inactive
        if prob_total:
            per_problem_pct[prob_dir.name] = 100 * prob_inactive / prob_total
    pct = 100 * inactive / total if total else 0.0
    # Format thousands with \, for LaTeX
    reg("inactive.total_lanes", total, "InactiveTotal", f"{total:,}".replace(",", "{,}"))
    reg("inactive.inactive_lanes", inactive, "InactiveCount", f"{inactive:,}".replace(",", "{,}"))
    reg("inactive.inactive_pct", pct, "InactivePct", f"{pct:.1f}")
    # Max-pct problem
    if per_problem_pct:
        mx_prob, mx_pct = max(per_problem_pct.items(), key=lambda x: x[1])
        short = mx_prob.split("-", 2)[2] if mx_prob.count("-") >= 2 else mx_prob
        reg("inactive.max_problem", short)
        reg("inactive.max_pct", mx_pct, "InactiveMaxPct", f"{mx_pct:.1f}")


def section_probe_positions():
    """Compute median first/last checkpoint position (instr_idx / kernel_length) across all variants."""
    problems_dir = ROOT / "problems"
    first_positions: list[float] = []
    last_positions: list[float] = []
    for prob_dir in sorted(problems_dir.glob("SASS-BENCH-*")):
        for variant_dir in prob_dir.iterdir():
            if not variant_dir.is_dir():
                continue
            full = variant_dir / "full.json"
            if not full.exists():
                continue
            try:
                d = json.loads(full.read_text())
            except Exception:
                continue
            listing = d.get("kernel", {}).get("sass_listing", [])
            if not listing:
                continue
            kernel_len = max((i.get("idx", 0) for i in listing), default=0) + 1
            cps = d.get("checkpoints", [])
            if not cps:
                continue
            indices = [cp.get("location", {}).get("instr_idx") for cp in cps]
            indices = [i for i in indices if i is not None]
            if not indices:
                continue
            first_positions.append(min(indices) / kernel_len)
            last_positions.append(max(indices) / kernel_len)
    if first_positions:
        fp = sorted(first_positions)
        lp = sorted(last_positions)
        med_f = fp[len(fp)//2]
        med_l = lp[len(lp)//2]
        reg("probes.first_pos_median", med_f, "ProbeFirstMed", f"{med_f:.2f}")
        reg("probes.last_pos_median", med_l, "ProbeLastMed", f"{med_l:.2f}")


def section_tool_call_stats():
    # Tool-call spread between high-call (Sonnet/Opus 4.6) and low-call (GPT-5.5)
    # configs, plus the Sonnet/Opus 4.6 ratio that the §5.4 prose cites.
    sonnet_t = NUMBERS.get("table_main.Sonnet.tool_item")
    opus_t = NUMBERS.get("table_main.OpusSix.tool_item")
    gpt_t = NUMBERS.get("table_main.GPTFive.tool_item")
    if sonnet_t is not None and gpt_t:
        reg("calls.spread_fold", sonnet_t / gpt_t, "CallsSpreadFold", fmt(sonnet_t / gpt_t, 0))
    if sonnet_t is not None and opus_t:
        reg("calls.sonnet_opussix_ratio", sonnet_t / opus_t,
            "SonnetOpusSixCallsRatio", fmt(sonnet_t / opus_t, 1))
    reg("calls.opussix_minus_sonnet_score",
        NUMBERS["table_main.OpusSix.score"] - NUMBERS["table_main.Sonnet.score"],
        "OpusSixMinusSonnetScore",
        fmt(NUMBERS["table_main.OpusSix.score"] - NUMBERS["table_main.Sonnet.score"]))


# ---------------------------------------------------------------------------
# Aggregation policy — latest-valid (A) / first-valid (B) / first-run-only (C)
# ---------------------------------------------------------------------------
def section_agg_policy():
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    results = {}
    for key, display, cond, cfg, _ in MAIN_MODELS:
        # Latest-valid = the table_main.score already computed (policy A)
        A = NUMBERS[f"table_main.{key}.score"]
        # First-valid (policy B): earliest-timestamp valid item per (problem, variant).
        # Missing items (no valid run across history) score as 0, consistent with policy A.
        rows = cur.execute("""
            SELECT i.problem, i.variant, i.item_score
            FROM items i JOIN runs r ON i.run_id = r.run_id
            WHERE r.config_name = ? AND r.condition = ? AND i.status = 'valid'
            ORDER BY r.timestamp ASC
        """, (cfg, cond)).fetchall()
        all_variants = cur.execute("""
            SELECT DISTINCT i.problem, i.variant
            FROM items i JOIN runs r ON i.run_id = r.run_id
            WHERE r.config_name = ? AND r.condition = ?
        """, (cfg, cond)).fetchall()
        first_valid: dict[tuple[str, str], float] = {(p, v): 0.0 for p, v in all_variants}
        seen: set[tuple[str, str]] = set()
        for p, v, s in rows:
            if (p, v) not in seen:
                first_valid[(p, v)] = s
                seen.add((p, v))
        by_prob: dict[str, list[float]] = defaultdict(list)
        for (p, v), s in first_valid.items():
            by_prob[p].append(s)
        B = sum(sum(vs) / len(vs) for vs in by_prob.values()) / 50 if len(by_prob) >= 50 else None
        # First-run-only (policy C): drop every run after the config's first run with
        # valid item output (some early runs abort with zero items; we skip those).
        first_run = cur.execute("""
            SELECT r.run_id FROM runs r
            WHERE r.config_name = ? AND r.condition = ?
              AND EXISTS (SELECT 1 FROM items i WHERE i.run_id = r.run_id AND i.status = 'valid')
            ORDER BY r.timestamp ASC LIMIT 1
        """, (cfg, cond)).fetchone()
        if first_run:
            rows2 = cur.execute("""
                SELECT problem, variant, item_score, status FROM items WHERE run_id = ?
            """, (first_run[0],)).fetchall()
            by_prob2: dict[str, list[float]] = defaultdict(list)
            variants_by_prob = cur.execute("""
                SELECT DISTINCT problem, variant FROM items WHERE run_id IN
                  (SELECT run_id FROM runs WHERE config_name = ? AND condition = ?)
            """, (cfg, cond)).fetchall()
            all_problems = sorted({p for p, _ in variants_by_prob})
            variants_of = defaultdict(list)
            for p, v in variants_by_prob:
                variants_of[p].append(v)
            for p, v, s, st in rows2:
                if st == 'valid':
                    by_prob2[p].append(s)
            # Missing items score as zero
            for p in all_problems:
                n_expected = len(variants_of[p])
                n_have = len(by_prob2[p])
                by_prob2[p].extend([0.0] * (n_expected - n_have))
            C = sum(sum(vs) / len(vs) for vs in by_prob2.values()) / 50 if len(by_prob2) >= 50 else None
        else:
            C = None
        results[key] = (A, B, C)
        reg(f"agg.{key}.A", A, f"Agg{key}A", fmt(A))
        reg(f"agg.{key}.B", B if B is not None else A, f"Agg{key}B", fmt(B if B is not None else A))
        reg(f"agg.{key}.C", C if C is not None else A, f"Agg{key}C", fmt(C if C is not None else A))
    con.close()
    # Summary deltas for leaderboard-stability paragraph
    maxAB = max(abs(a - b) for a, b, _ in results.values() if b is not None)
    reg("agg.max_AB_delta", maxAB, "AggMaxABDelta", fmt(maxAB, 3))
    AC_deltas = {k: (a - c) for k, (a, b, c) in results.items() if c is not None}
    maxAC = max(AC_deltas.values())
    reg("agg.max_AC_delta", maxAC, "AggMaxACDelta", fmt(maxAC, 3))
    reg("agg.AC_deltas", AC_deltas)
    # Per-model named deltas used in the leaderboard-stability prose
    for k in ["KTwo", "Sonnet", "GLM"]:
        d = AC_deltas.get(k, 0.0)
        reg(f"agg.{k}_AC_delta", d, f"Agg{k}ACDelta", fmt(d, 3))


# ---------------------------------------------------------------------------
# Within-problem range (per-(model, problem) max-min across variants)
# ---------------------------------------------------------------------------
def section_variant_range(items: list[dict]):
    from statistics import median, quantiles
    # Group item scores by (model, problem); aggregate score per item already = (0.4cp+0.6out)
    # Note: items.csv records item_score; we take max - min over that problem's variants.
    per_mp = defaultdict(list)
    for r in items:
        if not r["include_in_main"]:
            continue
        per_mp[(r["model"], r["problem"])].append(r["item_score"])
    for key, display, cond, cfg, _ in MAIN_MODELS:
        ranges = []
        for (m, p), vs in per_mp.items():
            if m != display:
                continue
            if len(vs) >= 2:
                ranges.append(max(vs) - min(vs))
        ranges.sort()
        if not ranges:
            continue
        med = median(ranges)
        # p75 via np-equivalent
        p75 = ranges[int(0.75 * (len(ranges) - 1))] if len(ranges) > 1 else ranges[0]
        n_above_half = sum(1 for r in ranges if r > 0.5)
        reg(f"range.{key}.median", med, f"Range{key}Med", fmt(med, 3))
        reg(f"range.{key}.p75", p75, f"Range{key}PSev", fmt(p75, 3))
        reg(f"range.{key}.above_half", n_above_half, f"Range{key}AboveHalf", str(n_above_half))


# ---------------------------------------------------------------------------
# Item-score weighting sweep (alpha)
# ---------------------------------------------------------------------------
def section_alpha_sweep(items: list[dict]):
    alphas = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]
    reg("alpha.values", alphas)
    for key, display, cond, cfg, _ in MAIN_MODELS:
        model_items = [r for r in items if r["model"] == display and r["include_in_main"]]
        if not model_items:
            continue
        per_prob = defaultdict(list)
        for r in model_items:
            per_prob[r["problem"]].append(r)
        row = []
        for a in alphas:
            prob_means = []
            for p, lst in per_prob.items():
                vs = [a * r["checkpoint_score"] + (1 - a) * r["output_score"] for r in lst]
                prob_means.append(sum(vs) / len(vs))
            score = sum(prob_means) / len(prob_means)
            row.append(score)
            reg(f"alpha.{key}.a{a}", score)
        reg(f"alpha.{key}.row", row)


# ---------------------------------------------------------------------------
# Tool-budget detail (Pearson r per config, zero-score median calls)
# ---------------------------------------------------------------------------
def _item_tool_counts_from_raw(config_name: str) -> dict[str, int]:
    """Map item_id -> tool-call count by scanning results/<cfg>/*/raw/*.json transcripts."""
    out: dict[str, int] = {}
    cfg_dir = ROOT / "results" / config_name
    if not cfg_dir.exists():
        return out
    for run_dir in cfg_dir.iterdir():
        raw_dir = run_dir / "raw"
        if not raw_dir.is_dir():
            continue
        for f in raw_dir.glob("*.json"):
            try:
                d = json.loads(f.read_text())
            except Exception:
                continue
            item_id = d.get("item_id", f.stem)
            conv = d.get("conversation", [])
            n = 0
            for msg in conv:
                if not isinstance(msg, dict) or msg.get("role") != "assistant":
                    continue
                tc = msg.get("tool_calls")
                if isinstance(tc, list):
                    n += len(tc)
                content = msg.get("content")
                if isinstance(content, list):
                    for c in content:
                        if isinstance(c, dict) and c.get("type") == "tool_use":
                            n += 1
            out[item_id] = n
    return out


def section_tool_budget_detail():
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    rs = {}
    for key, display, cond, cfg, _ in MAIN_MODELS:
        rows = cur.execute("""
            SELECT i.item_id, i.num_tool_calls, i.item_score
            FROM items i JOIN runs r ON i.run_id = r.run_id
            WHERE r.config_name = ? AND r.condition = ? AND i.status = 'valid'
        """, (cfg, cond)).fetchall()
        xs, ys = [], []
        if rows and rows[0][1] is not None:
            # DB already has num_tool_calls populated
            for _, n, s in rows:
                if n is not None:
                    xs.append(float(n)); ys.append(float(s))
        else:
            # Fall back to raw-transcript scan
            raw_counts = _item_tool_counts_from_raw(cfg)
            for iid, _, s in rows:
                if iid in raw_counts:
                    xs.append(float(raw_counts[iid])); ys.append(float(s))
        if len(xs) < 5:
            rs[key] = None
            continue
        r_val = pearson(xs, ys)
        rs[key] = r_val
        reg(f"tool_budget.{key}.pearson", r_val, f"BudgetR{key}", fmt(r_val, 2))
    valid = [v for v in rs.values() if v is not None]
    if valid:
        reg("tool_budget.r_max", max(valid), "BudgetRMax", fmt(max(valid), 2))
        reg("tool_budget.r_min", min(valid), "BudgetRMin", fmt(min(valid), 2))
    # GPT-5.4 zero-score items median tool calls (canonical config is now
    # gpt-5.4 after the migration).
    rows = cur.execute("""
        SELECT i.num_tool_calls
        FROM items i JOIN runs r ON i.run_id = r.run_id
        WHERE r.config_name = 'gpt-5.4'
          AND i.item_score <= 0.001 AND i.num_tool_calls IS NOT NULL
    """).fetchall()
    if rows:
        calls = sorted(float(r[0]) for r in rows)
        m = calls[len(calls)//2]
        reg("tool_budget.gpt_zero_median_calls", m,
            "BudgetGPTFourZeroMedCalls", f"{m:.0f}")
    con.close()


# ---------------------------------------------------------------------------
# Zero-score mechanisms detail
# ---------------------------------------------------------------------------
def section_zero_detail():
    con = sqlite3.connect(DB_PATH)
    cur = con.cursor()
    # (a) Items with no valid response across ANY run (truly unrecoverable under aggregation A).
    # Broken down by whether the failures are persistent (>=2 attempts) or single-attempt.
    for key, display, cond, cfg, _ in MAIN_MODELS:
        rows = cur.execute("""
            SELECT i.problem, i.variant, COUNT(*) AS n_attempts,
                   SUM(CASE WHEN i.status = 'valid' THEN 1 ELSE 0 END) AS n_valid,
                   GROUP_CONCAT(DISTINCT i.status) AS statuses
            FROM items i JOIN runs r ON i.run_id = r.run_id
            WHERE r.config_name = ? AND r.condition = ?
            GROUP BY i.problem, i.variant
            HAVING n_valid = 0
        """, (cfg, cond)).fetchall()
        total = len(rows)
        persistent = sum(1 for r in rows if r[2] >= 2)
        single = sum(1 for r in rows if r[2] == 1)
        reg(f"zeros.{key}.json_err", total, f"ZerosJson{key}", str(total))
        reg(f"zeros.{key}.json_err_persistent", persistent, f"ZerosJsonPers{key}", str(persistent))
        reg(f"zeros.{key}.json_err_single", single, f"ZerosJsonSingle{key}", str(single))
    # (b) Turn-cap exhaustion: GLM-5.1 latest-run items with num_turns == 64 and item_score <= 0.001
    rows = cur.execute("""
        WITH latest AS (
            SELECT i.problem, i.variant, i.num_turns, i.item_score, i.status,
                   ROW_NUMBER() OVER (PARTITION BY i.problem, i.variant ORDER BY r.timestamp DESC) AS rn
            FROM items i JOIN runs r ON i.run_id = r.run_id
            WHERE r.config_name = 'glm51-python'
        )
        SELECT problem FROM latest
        WHERE rn = 1 AND num_turns >= 64 AND item_score <= 0.001
        GROUP BY problem
    """).fetchall()
    glm_tcap = sorted(r[0] for r in rows)
    reg("zeros.glm_turncap_count", len(glm_tcap), "ZerosGLMTurnCapCount", str(len(glm_tcap)))
    reg("zeros.glm_turncap_list", [p.split("-", 2)[2] if "-" in p else p for p in glm_tcap])
    con.close()


# ---------------------------------------------------------------------------
# Per-family bootstrap CI widths (per-(family, model) resample)
# ---------------------------------------------------------------------------
def section_family_ci_widths(per_model_probs, fam_of):
    main_py = [(k, d) for k, d, cond, *_ in MAIN_MODELS if cond == "llm-with-python"]
    problems = sorted(per_model_probs[(main_py[0][1], "llm-with-python")].keys())
    pid_to_fam = {pid: fam_of.get(pid.split("-")[2]) for pid in problems}
    fam_n = {}
    for fam in FAM_ORDER:
        probs = [p for p in problems if pid_to_fam[p] == fam]
        fam_n[fam] = len(probs)
        widths = []
        for key, display in main_py:
            vs = [per_model_probs[(display, "llm-with-python")][p] for p in probs]
            lo, hi = bootstrap_ci(vs, n_iter=5000, seed=RNG_SEED + hash(fam + key) % 997)
            widths.append(hi - lo)
        reg(f"family_ci.{fam}.n", len(probs), f"FamN{fam}", str(len(probs)))
        reg(f"family_ci.{fam}.width_lo", min(widths), f"FamWidthLo{fam}", fmt(min(widths), 2))
        reg(f"family_ci.{fam}.width_hi", max(widths), f"FamWidthHi{fam}", fmt(max(widths), 2))


# ---------------------------------------------------------------------------
# CP-output coupling (per-config Pearson + decoupled counts)
# ---------------------------------------------------------------------------
def section_cp_output_coupling(items: list[dict]):
    for key, display, cond, cfg, _ in MAIN_MODELS:
        rows = [r for r in items if r["model"] == display and r["include_in_main"]]
        if len(rows) < 5:
            continue
        cp = [r["checkpoint_score"] for r in rows]
        ou = [r["output_score"] for r in rows]
        pr = pearson(cp, ou)
        low_cp_high_out = sum(1 for r in rows if r["checkpoint_score"] < 0.1 and r["output_score"] > 0.5)
        high_cp_low_out = sum(1 for r in rows if r["checkpoint_score"] > 0.5 and r["output_score"] < 0.1)
        both_high = sum(1 for r in rows if r["checkpoint_score"] > 0.5 and r["output_score"] > 0.5)
        reg(f"coupling.{key}.pearson", pr, f"Coup{key}R", fmt(pr, 2))
        reg(f"coupling.{key}.low_cp_high_out", low_cp_high_out, f"Coup{key}LowCP", str(low_cp_high_out))
        reg(f"coupling.{key}.high_cp_low_out", high_cp_low_out, f"Coup{key}HighCP", str(high_cp_low_out))
        reg(f"coupling.{key}.both_high", both_high, f"Coup{key}Both", str(both_high))


# ---------------------------------------------------------------------------
# Sparse ground-truth problem list (all-zeros baseline > 0.19)
# ---------------------------------------------------------------------------
def section_sparse_gt_list():
    """Compute per-problem fraction-of-zero-ground-truth across checkpoints + outputs.

    Problems where zero is the "correct" answer for a large share of scoring units inflate
    an all-zeros baseline. We flag problems whose zero-fraction > 0.19 as sparse-GT.
    """
    problems_dir = ROOT / "problems"
    zero_frac: dict[str, float] = {}
    for prob_dir in sorted(problems_dir.glob("SASS-BENCH-*")):
        total = 0
        zeros = 0
        for variant_dir in prob_dir.iterdir():
            if not variant_dir.is_dir():
                continue
            full = variant_dir / "full.json"
            if not full.exists():
                continue
            try:
                d = json.loads(full.read_text())
            except Exception:
                continue
            for cp in d.get("checkpoints", []):
                for reg_name, lanes in cp.get("expected", {}).items():
                    for v in lanes:
                        if v == "INACTIVE":
                            continue
                        total += 1
                        if v == 0:
                            zeros += 1
            for oname, ospec in d.get("expected_outputs", {}).get("arrays", {}).items():
                data = ospec.get("data", []) if isinstance(ospec, dict) else []
                for v in data:
                    total += 1
                    if v == 0:
                        zeros += 1
        if total:
            zero_frac[prob_dir.name] = zeros / total
    sparse = sorted([p for p, f in zero_frac.items() if f > 0.19],
                    key=lambda p: -zero_frac[p])
    short_names = [p.split("-", 2)[2] if p.count("-") >= 2 else p for p in sparse]
    reg("sparse_gt.problems", short_names)
    reg("sparse_gt.zero_fraction", zero_frac)
    MACROS.append(("SparseGTList", ", ".join(short_names)))


# ---------------------------------------------------------------------------
# Auto-generated appendix tables
# ---------------------------------------------------------------------------
def emit_tables_appendix():
    # Alpha-sweep table
    alphas = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]
    lines = [" & " + " & ".join(f"$\\alpha={a}$" for a in alphas) + " \\\\", "\\midrule"]
    for key, display, cond, *_ in MAIN_MODELS:
        row = NUMBERS.get(f"alpha.{key}.row")
        if row is None:
            continue
        cells = " & ".join(fmt(v, 3) for v in row)
        lines.append(f"{display} & {cells} \\\\")
    lines.append("\\bottomrule")
    (TABLES_DIR / "alpha_sweep_table.tex").write_text("\n".join(lines) + "%\n")

    # Aggregation policy table
    lines = [" & A (latest-valid) & B (first-valid) & C (first-run-only) \\\\", "\\midrule"]
    for key, display, cond, *_ in MAIN_MODELS:
        A = NUMBERS[f"agg.{key}.A"]
        B = NUMBERS[f"agg.{key}.B"]
        C = NUMBERS[f"agg.{key}.C"]
        lines.append(f"{display} & {fmt(A, 3)} & {fmt(B, 3)} & {fmt(C, 3)} \\\\")
    lines.append("\\bottomrule")
    (TABLES_DIR / "agg_policy_table.tex").write_text("\n".join(lines) + "%\n")

    # Within-problem range table
    lines = [" & Median & p75 & \\#$>0.5$ \\\\", "\\midrule"]
    for key, display, cond, *_ in MAIN_MODELS:
        med = NUMBERS.get(f"range.{key}.median")
        p75 = NUMBERS.get(f"range.{key}.p75")
        n_above = NUMBERS.get(f"range.{key}.above_half")
        if med is None:
            continue
        lines.append(f"{display} & {fmt(med, 3)} & {fmt(p75, 3)} & {n_above} \\\\")
    lines.append("\\bottomrule")
    (TABLES_DIR / "variant_range_table.tex").write_text("\n".join(lines) + "%\n")

    # Corpus-composition bootstrap table
    lines = [" & Score & 95\\% CI \\\\", "\\midrule"]
    for key, display, cond, *_ in MAIN_MODELS:
        sc = NUMBERS[f"table_main.{key}.score"]
        lo = NUMBERS[f"bootstrap.{key}.ci_lo"]
        hi = NUMBERS[f"bootstrap.{key}.ci_hi"]
        lines.append(f"{display} & {fmt(sc, 3)} & [{fmt(lo, 3)}, {fmt(hi, 3)}] \\\\")
    lines.append("\\bottomrule")
    (TABLES_DIR / "corpus_bootstrap_table.tex").write_text("\n".join(lines) + "%\n")

    # CP-output coupling table
    lines = [" & $r$(CP,out) & CP$<0.1 \\cap$ out$>0.5$ & CP$>0.5 \\cap$ out$<0.1$ & Both$>0.5$ \\\\", "\\midrule"]
    for key, display, cond, *_ in MAIN_MODELS:
        pr = NUMBERS.get(f"coupling.{key}.pearson")
        a = NUMBERS.get(f"coupling.{key}.low_cp_high_out")
        b = NUMBERS.get(f"coupling.{key}.high_cp_low_out")
        c = NUMBERS.get(f"coupling.{key}.both_high")
        if pr is None:
            continue
        lines.append(f"{display} & {fmt(pr, 2)} & {a} & {b} & {c} \\\\")
    lines.append("\\bottomrule")
    (TABLES_DIR / "cp_output_table.tex").write_text("\n".join(lines) + "%\n")


def section_coverage():
    """Per-config coverage breakdown macros, sourced from coverage.csv.

    `\\<Key>Coverage` and `\\<Key>ValidItems` are already emitted by
    section_main_table. This function adds the imputable / non-imputable
    breakdown that §6.3 Limitations cites for partial-coverage configs.
    """
    csv_path = DATA_DIR / "coverage.csv"
    if not csv_path.exists():
        return
    cov = {r["macro_key"]: r for r in csv.DictReader(open(csv_path)) if r["macro_key"]}
    for key in (k for k, *_ in MAIN_MODELS):
        c = cov.get(key)
        if not c:
            continue
        reg(f"coverage.{key}.imputable", int(c["imputable_missing"]),
            f"{key}ImputableMissing", c["imputable_missing"])
        reg(f"coverage.{key}.non_imputable", int(c["non_imputable"]),
            f"{key}NonImputable", c["non_imputable"])
        reg(f"coverage.{key}.pct", float(c["coverage_pct"]),
            f"{key}CoveragePct", f"{float(c['coverage_pct']):.1f}")


def section_rasch():
    """Emit Rasch-imputed score macros as a sensitivity supplement to the
    composite_w0 primary score.

    Calls `scripts/score_rasch.py --mode beta --json` to fit a 1PL fractional
    logit GLM on the (config, item, gate) panel, then evaluates a per-config
    composite score where parse_error / server_error / cheating items are
    replaced with the model's predicted (cp_hat, out_hat). Full-coverage
    configs predict ≈ primary; partial-coverage configs (GLM, K2.6, DSv4-M1)
    get the imputation lift.

    On any failure (missing script, statsmodels not installed, fit divergent),
    we fall back to primary score so main_v2.tex still compiles.
    """
    import subprocess
    import tempfile

    rasch_data: dict[str, dict] = {}
    try:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            tmp_path = tmp.name
        cmd = [
            "python", str(ROOT / "scripts" / "score_rasch.py"),
            "--db", str(DB_PATH),
            "--mode", "beta",
            "--gate-weight", "parse=1,cp=1,out=1",
            "--json", tmp_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if result.returncode != 0:
            print(f"  [warn] score_rasch.py failed: {result.stderr.strip()[:200]}")
            raise RuntimeError("rasch fit failed")
        with open(tmp_path) as fh:
            payload = json.load(fh)
        rasch_data = payload.get("configs", {})
    except Exception as e:
        print(f"  [warn] Rasch fit unavailable ({e}); falling back to primary score.")

    for key, _disp, _cond, config_name, *_ in MAIN_MODELS:
        primary = NUMBERS.get(f"table_main.{key}.score")
        if primary is None:
            continue
        entry = rasch_data.get(config_name)
        if entry is None or entry.get("predicted_score") is None:
            score = primary
            ci_lo = primary
            ci_hi = primary
            n_imp = 0
        else:
            score = float(entry["predicted_score"])
            ci_lo = float(entry["predicted_score_ci_lo"])
            ci_hi = float(entry["predicted_score_ci_hi"])
            n_imp = int(entry.get("n_imputed_items", 0))
        reg(f"rasch.{key}.score", score, f"{key}RaschScore", fmt(score, 3))
        reg(f"rasch.{key}.ci_lo", ci_lo, f"{key}RaschCIlo", fmt(ci_lo, 3))
        reg(f"rasch.{key}.ci_hi", ci_hi, f"{key}RaschCIhi", fmt(ci_hi, 3))
        reg(f"rasch.{key}.n_imputed", n_imp, f"{key}RaschNImputed", str(n_imp))
        reg(f"rasch.{key}.delta", score - primary,
            f"{key}RaschDelta", fmt(score - primary, 3))

    # Auto-generate the appendix Rasch table.
    rows = []
    for key, display, _cond, _cfg, _cite in MAIN_MODELS:
        primary = NUMBERS.get(f"table_main.{key}.score")
        rasch = NUMBERS.get(f"rasch.{key}.score")
        if primary is None or rasch is None:
            continue
        ci_lo = NUMBERS.get(f"rasch.{key}.ci_lo", rasch)
        ci_hi = NUMBERS.get(f"rasch.{key}.ci_hi", rasch)
        n_imp = NUMBERS.get(f"rasch.{key}.n_imputed", 0)
        delta = rasch - primary
        rows.append(
            f"{display:<26} & {fmt(primary,3)} & {fmt(rasch,3)} "
            f"& [{fmt(ci_lo,3)}, {fmt(ci_hi,3)}] & {n_imp:>3} & {fmt(delta,3):>6} \\\\"
        )
    rows.append("\\bottomrule")
    (TABLES_DIR / "rasch_table_body.tex").write_text("\n".join(rows) + "%\n")


def _problem_pid_tag(problem_id: str) -> str:
    """Convert a corpus problem ID (e.g., 'SASS-BENCH-016-bf16-dot') into a
    LaTeX-macro-safe suffix (e.g., 'Sixteen'). Macro names cannot contain
    digits, so we spell out the 3-digit problem number.
    """
    digit_words = {
        "0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four",
        "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine",
    }
    # Extract the 3-digit number (e.g., "016") from the ID
    parts = problem_id.split("-")
    num: str | None = None
    for p in parts:
        if p.isdigit() and len(p) == 3:
            num = p
            break
    if num is None:
        return "Unknown"
    return "".join(digit_words[d] for d in num)


def section_primer_ablation():
    """Emit knowledge-injection ablation macros from primer_ablation.csv.

    Per-(model, problem) Δ macros: `\\Primer<ModelKey>Delta<ProblemTag>`.
    Per-pair mean lift: `\\Primer<ModelKey>Lift`.
    Plus `\\PrimerSubsetN` for the subset size.

    Also emits `manuscript/tables/primer_ablation_table.tex` with rows = problems
    and columns = (baseline, +primer, Δ) per model in the pair set.
    """
    csv_path = DATA_DIR / "primer_ablation.csv"
    if not csv_path.exists():
        print("  (primer_ablation.csv not found, skipping)")
        return
    rows = list(csv.DictReader(open(csv_path)))
    if not rows:
        return

    by_model: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_model[r["model_key"]].append({
            "problem_id": r["problem_id"],
            "baseline": float(r["baseline_score"]),
            "primer": float(r["primer_score"]),
            "delta": float(r["delta"]),
        })
    # Subset size (problems any pair attempted)
    all_problems = sorted({r["problem_id"] for r in rows})
    reg("primer.subset_n", len(all_problems), "PrimerSubsetN", str(len(all_problems)))

    # Per-pair mean lift
    for key, entries in by_model.items():
        deltas = [e["delta"] for e in entries]
        mean_d = sum(deltas) / len(deltas) if deltas else 0.0
        reg(f"primer.{key}.lift", mean_d, f"Primer{key}Lift",
            ("+" if mean_d >= 0 else "") + fmt(mean_d, 3))
        reg(f"primer.{key}.n", len(deltas), f"Primer{key}N", str(len(deltas)))
        # Per-(model, problem) deltas
        for entry in entries:
            tag = _problem_pid_tag(entry["problem_id"])
            macro = f"Primer{key}Delta{tag}"
            text = ("+" if entry["delta"] >= 0 else "") + fmt(entry["delta"], 2)
            reg(f"primer.{key}.{entry['problem_id']}.delta", entry["delta"], macro, text)

    # Generate primer_ablation_table.tex (rows=problems, columns per pair)
    pair_keys = list(by_model.keys())
    pair_displays = [
        next((d for k, d in {(k_, dn) for k_, dn, *_ in MAIN_MODELS}
              if k == pk), pk)
        for pk in pair_keys
    ]
    by_problem: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for r in rows:
        by_problem[r["problem_id"]][r["model_key"]] = {
            "baseline": float(r["baseline_score"]),
            "primer": float(r["primer_score"]),
            "delta": float(r["delta"]),
        }
    # Body-only file (no \begin{tabular}); main_v2.tex Table~\ref{tab:primer}
    # supplies the tabular wrapper. Header rows (multi-column model labels +
    # base/primer/Δ subheader) are part of the body so the visual structure
    # stays in one place.
    header_cells = " & ".join(
        f"\\multicolumn{{3}}{{c}}{{{disp}}}"
        for disp in pair_displays
    )
    sub_cells = " & ".join("base & +primer & $\\Delta$" for _ in pair_keys)
    # Don't include \toprule — main_v2.tex tabular wrapper supplies it,
    # mirroring main_table_body.tex / corpus_table_body.tex convention.
    lines = [
        f"Problem & {header_cells} \\\\",
        f" & {sub_cells} \\\\",
        "\\midrule",
    ]
    for pid in all_problems:
        # Strip the "SASS-BENCH-" prefix for compactness
        short = pid.replace("SASS-BENCH-", "").replace("-", "{-}")
        cells = []
        for pk in pair_keys:
            entry = by_problem[pid].get(pk)
            if entry is None:
                cells.extend(["---", "---", "---"])
            else:
                d_text = ("+" if entry["delta"] >= 0 else "") + fmt(entry["delta"], 2)
                cells.append(fmt(entry["baseline"], 2))
                cells.append(fmt(entry["primer"], 2))
                cells.append(d_text)
        lines.append(f"{short} & " + " & ".join(cells) + " \\\\")
    lines.append("\\bottomrule")
    (TABLES_DIR / "primer_ablation_table_body.tex").write_text("\n".join(lines) + "%\n")


# ---------------------------------------------------------------------------
def write_outputs():
    # JSON
    def ser(o):
        if isinstance(o, (int, float, str, bool)) or o is None: return o
        if isinstance(o, dict): return {k: ser(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [ser(x) for x in o]
        return str(o)
    (DATA_DIR / "paper_numbers.json").write_text(
        json.dumps(ser(NUMBERS), indent=2, sort_keys=True) + "\n"
    )
    # LaTeX macros (one \newcommand per macro)
    lines = [
        "% AUTO-GENERATED by manuscript/data/compute_paper_numbers.py",
        "% Every inline number in main_v2.tex should reference one of these macros.",
        "% Regenerate via: just paper-repro",
        "",
    ]
    seen = set()
    for name, value in MACROS:
        if name in seen:
            continue
        seen.add(name)
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")
    (DATA_DIR / "paper_numbers.tex").write_text("\n".join(lines) + "\n")


def main():
    consolidated = load_consolidated()
    items = load_items()
    tool_impact = load_tool_impact()
    catalog = load_catalog()
    fam_of = load_catalog_fam()

    # Per-(model, cond) -> {problem: score}
    per_model_probs = defaultdict(dict)
    for r in consolidated:
        per_model_probs[(r["model"], r["condition"])][r["problem_id"]] = r["problem_score"]

    section_main_table(consolidated, items)
    section_corpus_table(catalog, fam_of)
    section_headline(per_model_probs, tool_impact)
    section_leaderboard_and_gaps(per_model_probs)
    section_bootstrap(per_model_probs)
    section_family(per_model_probs, fam_of)
    section_case_studies(per_model_probs)
    section_tool_impact(tool_impact)
    section_trivial_baselines()
    section_zero_mechanisms()
    section_tool_budget(items)
    section_inactive_lanes()
    section_probe_positions()
    section_tool_call_stats()
    section_agg_policy()
    section_variant_range(items)
    section_alpha_sweep(items)
    section_tool_budget_detail()
    section_zero_detail()
    section_family_ci_widths(per_model_probs, fam_of)
    section_cp_output_coupling(items)
    section_sparse_gt_list()
    section_coverage()
    section_rasch()
    section_primer_ablation()
    emit_tables_appendix()
    write_outputs()
    print(f"Wrote {len(NUMBERS)} numbers and {len(MACROS)} macros.")
    print(f"  -> {DATA_DIR / 'paper_numbers.json'}")
    print(f"  -> {DATA_DIR / 'paper_numbers.tex'}")
    print(f"  -> {TABLES_DIR / 'main_table_body.tex'}")
    print(f"  -> {TABLES_DIR / 'corpus_table_body.tex'}")


if __name__ == "__main__":
    main()
