#!/usr/bin/env python
"""1PL (Rasch) ability/difficulty fit on bench.db. Read-only; stdout output.

Per-trial unit: (config, problem-variant, gate) -> [0, 1] outcome.

Three gates per attempted item:
  parse: status == 'valid'                         (binary)
  cp:    cp_score   if valid else 0                (in [0,1] under --mode beta)
  out:   out_score  if valid else 0                (in [0,1] under --mode beta)

Two modes:
  --mode binary   (default)  Bernoulli at threshold (default 0.99). Strict
                              "did the model nail this gate" reading; throws
                              away the gradient between, e.g., 0.10 and 0.85.
  --mode beta                Fractional logit / quasi-binomial GLM. Treats
                              cp_score and out_score as continuous proportions
                              in [0,1] and fits a logit-link Rasch on them via
                              GLM(family=Binomial). Preserves per-item gradient
                              (cp_score = 0.85 contributes ~5x more positive
                              evidence than 0.10 to the model's theta).
                              Standard errors widen vs binary because the
                              effective sample size is the proportion's
                              underlying weight, which we set to 1 by default.
                              Pass --gate-weight cp=N out=M to weight cp/out
                              by an estimated trial count (e.g. 32 lanes
                              x avg #checkpoints) for tighter CIs.

Model (both modes):
  logit P(y = 1 | config c, item-gate ig) = theta_c - beta_ig

Reports:
  * theta_c per config with 95% CI (Wald) — correctness axis (rank-order)
  * raw per-gate pass rates per config — robustness (parse) ⊥ correctness
  * hardest / easiest item-gates by beta — corpus difficulty diagnostics

Side-effect-free: opens bench.db read-only, writes nothing to disk.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

# Latest attempt per (config, problem, variant). We deliberately do NOT filter
# by status here so that parse_error / server_error / cheating_suspect rows
# contribute to the parse gate.
LATEST_PER_CV_SQL = """
WITH ranked AS (
  SELECT
    r.config_name,
    i.problem,
    i.variant,
    i.status,
    i.checkpoint_score,
    i.output_score,
    ROW_NUMBER() OVER (
      PARTITION BY r.config_name, i.problem, i.variant
      ORDER BY r.timestamp DESC
    ) AS rk
  FROM items i
  JOIN runs r USING(run_id)
)
SELECT config_name, problem, variant, status, checkpoint_score, output_score
FROM ranked
WHERE rk = 1
"""


def fetch_panel(
    db_path: str,
    mode: str,
    threshold: float,
    min_items: int,
    gate_weights: dict[str, float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (panel, attempts_df) where panel is the long form for the GLM
    fit and attempts_df is the per-(config, item) latest-attempt table with
    `status` preserved so callers can distinguish valid items from
    parse_error / server_error / etc.
    """
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    df = pd.read_sql_query(LATEST_PER_CV_SQL, conn)
    conn.close()

    counts = df.groupby("config_name").size()
    keep = counts[counts >= min_items].index
    df = df[df.config_name.isin(keep)].copy()

    df["item"] = df.problem.astype(str) + ":" + df.variant.astype(str)
    cp = df.checkpoint_score.fillna(0.0).to_numpy()
    out = df.output_score.fillna(0.0).to_numpy()
    valid = (df.status == "valid").to_numpy()

    long_rows = []
    cfg = df.config_name.to_numpy()
    item = df.item.to_numpy()
    if mode == "binary":
        for i in range(len(df)):
            long_rows.append((cfg[i], item[i], "parse", float(valid[i]),
                              gate_weights["parse"]))
            long_rows.append((cfg[i], item[i], "cp",
                              float(valid[i] and cp[i] >= threshold),
                              gate_weights["cp"]))
            long_rows.append((cfg[i], item[i], "out",
                              float(valid[i] and out[i] >= threshold),
                              gate_weights["out"]))
    elif mode == "beta":
        # Continuous outcome in [0, 1]. parse stays binary; cp/out keep their
        # underlying proportion (lane-level pass rate / output-element pass
        # rate). Non-valid items collapse to 0 on cp/out (no signal).
        for i in range(len(df)):
            long_rows.append((cfg[i], item[i], "parse", float(valid[i]),
                              gate_weights["parse"]))
            long_rows.append((cfg[i], item[i], "cp",
                              float(cp[i]) if valid[i] else 0.0,
                              gate_weights["cp"]))
            long_rows.append((cfg[i], item[i], "out",
                              float(out[i]) if valid[i] else 0.0,
                              gate_weights["out"]))
    else:
        raise ValueError(f"unknown mode {mode!r}")
    panel = pd.DataFrame(long_rows,
                         columns=["config", "item", "gate", "passed", "weight"])
    panel["item_gate"] = panel.item + "/" + panel.gate

    attempts = df[["config_name", "problem", "variant", "item", "status",
                   "checkpoint_score", "output_score"]].rename(
        columns={"config_name": "config"}
    )
    return panel, attempts


def drop_perfect_separation(panel: pd.DataFrame) -> pd.DataFrame:
    """Iteratively drop item-gates and configs whose y is uniformly 0 or 1.

    For binary mode this is the classic separation problem. For beta mode
    the same condition applies — if every config scores exactly 0 (or 1)
    on an item-gate, the coefficient still wants ±∞. Mixed values like
    [0.10, 0.85, 0.30] do NOT trigger separation in beta mode and are
    retained, preserving the per-item gradient.
    """
    cur = panel.copy()
    eps = 1e-9
    while True:
        n_before = len(cur)
        ig_rate = cur.groupby("item_gate")["passed"].mean()
        bad_ig = set(ig_rate[(ig_rate <= eps) | (ig_rate >= 1 - eps)].index)
        if bad_ig:
            cur = cur[~cur.item_gate.isin(bad_ig)]
        cfg_rate = cur.groupby("config")["passed"].mean()
        bad_cfg = set(cfg_rate[(cfg_rate <= eps) | (cfg_rate >= 1 - eps)].index)
        if bad_cfg:
            cur = cur[~cur.config.isin(bad_cfg)]
        if len(cur) == n_before:
            break
    return cur


def fit_rasch(panel: pd.DataFrame, mode: str):
    cleaned = drop_perfect_separation(panel)
    n_drop = len(panel) - len(cleaned)
    n_drop_ig = panel.item_gate.nunique() - cleaned.item_gate.nunique()
    n_drop_cfg = panel.config.nunique() - cleaned.config.nunique()
    print(
        f"Dropped {n_drop} trials for perfect separation: "
        f"-{n_drop_ig} item-gates, -{n_drop_cfg} configs",
        file=sys.stderr,
    )

    if mode == "binary":
        print("Fitting 1PL Rasch (binary logit) ...", file=sys.stderr)
        model = smf.logit(
            "passed ~ C(item_gate) + C(config)", data=cleaned
        ).fit(disp=False, maxiter=500, method="bfgs")
    elif mode == "beta":
        # Fractional logit / quasi-binomial: y in [0,1] is treated as a
        # proportion. var_weights scales the variance per row by the gate's
        # underlying trial count (default 1.0 -> Bernoulli-equivalent).
        print("Fitting 1PL Rasch (beta-link / fractional logit GLM) ...",
              file=sys.stderr)
        model = smf.glm(
            "passed ~ C(item_gate) + C(config)",
            data=cleaned,
            family=sm.families.Binomial(),
            var_weights=cleaned["weight"].to_numpy(),
        ).fit(disp=False, maxiter=500)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return model, cleaned


def _extract_factor_levels(panel: pd.DataFrame, params, factor_col: str, prefix: str):
    """Return (level_name, coef, se, lo, hi) for every level of a categorical factor.

    The reference level (dropped by treatment coding) is filled with zeros.
    """
    bse = params.fittedmodel.bse if hasattr(params, "fittedmodel") else None
    return None  # unused — kept for clarity, real implementation inline below


def report(full_panel: pd.DataFrame, panel: pd.DataFrame, fit, top_items: int) -> None:
    params = fit.params
    bse = fit.bse
    conf = fit.conf_int(alpha=0.05)
    conf.columns = ["lo", "hi"]

    # -------- theta_c per config --------
    config_rows = []
    seen_configs = set()
    for name in params.index:
        if name.startswith("C(config)[T."):
            cname = name[len("C(config)[T."):-1]
            seen_configs.add(cname)
            config_rows.append({
                "config": cname,
                "theta_rel": params[name],
                "se": bse[name],
                "lo": conf.loc[name, "lo"],
                "hi": conf.loc[name, "hi"],
            })
    # The reference config is whichever isn't in seen_configs
    ref_candidates = sorted(set(panel.config.unique()) - seen_configs)
    ref_config = ref_candidates[0] if ref_candidates else "<none>"
    config_rows.append({
        "config": ref_config,
        "theta_rel": 0.0,
        "se": 0.0,
        "lo": 0.0,
        "hi": 0.0,
    })

    cdf = pd.DataFrame(config_rows).sort_values("theta_rel", ascending=False)
    print("\n=== Model ability θ (1PL Rasch, relative to reference) ===")
    print(f"(Reference config = '{ref_config}'; θ_rel > 0 ⇒ better; logit-scale.)\n")
    print(cdf.to_string(index=False, float_format="%.3f"))

    # -------- raw per-gate rates --------
    rates = panel.pivot_table(
        index="config", columns="gate", values="passed", aggfunc="mean"
    )[["parse", "cp", "out"]]
    n_items = panel[panel.gate == "parse"].groupby("config").size()
    rates["n_items"] = n_items
    rates = rates.loc[cdf.config]
    print("\n=== Per-config raw gate pass rates (correctness ⊥ robustness) ===")
    print("(parse = robustness; cp/out = strict accuracy at the chosen threshold)\n")
    print(rates.to_string(float_format="%.3f"))

    # -------- per-gate aggregate on FULL panel (incl. dropped item-gates) -----
    print("\n=== Per-gate aggregate pass rate across all (config, item) cells ===")
    print(full_panel.groupby("gate")["passed"].agg(["mean", "count"]).to_string(
        float_format="%.3f"
    ))

    # -------- hardest / easiest item-gates --------
    ig_rows = []
    for name in params.index:
        if name.startswith("C(item_gate)[T."):
            ig = name[len("C(item_gate)[T."):-1]
            ig_rows.append({
                "item_gate": ig,
                "coef": params[name],
                "se": bse[name],
            })
    igdf = pd.DataFrame(ig_rows).sort_values("coef")
    print(f"\n=== {top_items} HARDEST item-gates (most negative coef vs reference) ===")
    print(igdf.head(top_items).to_string(index=False, float_format="%.3f"))
    print(f"\n=== {top_items} EASIEST item-gates (most positive coef vs reference) ===")
    print(igdf.tail(top_items).iloc[::-1].to_string(index=False, float_format="%.3f"))

    # -------- summary --------
    print("\n=== Fit summary ===")
    print(f"  log-likelihood: {fit.llf:.1f}")
    if hasattr(fit, "llnull") and fit.llnull is not None:
        try:
            print(f"  null LL:        {fit.llnull:.1f}")
        except Exception:
            pass
    if hasattr(fit, "prsquared"):
        try:
            print(f"  pseudo R^2:     {fit.prsquared:.3f}")
        except Exception:
            pass
    if hasattr(fit, "aic"):
        print(f"  AIC:            {fit.aic:.1f}")
    if hasattr(fit, "deviance"):
        print(f"  deviance:       {fit.deviance:.1f}")
    print(f"  n parameters:   {len(params)}")
    print(f"  n trials:       {len(panel)}")


def _logistic(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def compute_imputed_scores(
    fit,
    full_panel: pd.DataFrame,
    cleaned_panel: pd.DataFrame,
    attempts: pd.DataFrame,
    config_names: list[str],
) -> dict[str, dict]:
    """Rasch-imputed composite score per config.

    Imputation policy: an item is "observed" for a config iff its latest
    attempt has status == 'valid'. parse_error / server_error / cheating
    items are treated as MISSING and imputed via the fit, since those are
    coverage gaps, not zeros from a real attempt. Full-coverage configs
    therefore predict ≈ primary; partial-coverage configs (GLM, K2.6,
    DSv4-M1, ...) get the imputation lift.

    item_score_hat = 0.4 * cp_hat + 0.6 * out_hat   (matches compute_item_score)
    problem_score  = mean over variants
    composite_w0   = mean over 50 problems
    """
    params = fit.params
    bse = fit.bse

    # ------------------------------------------------------------------
    # Linear predictor: η_{c,ig} = intercept + θ_c + β_ig
    # statsmodels treatment-coding picks one config and one item_gate as the
    # reference (coef 0); both deviations are encoded as C(...)[T.<level>].
    # ------------------------------------------------------------------
    intercept = float(params.get("Intercept", 0.0))

    theta = {c: 0.0 for c in cleaned_panel["config"].unique()}
    theta_se = {c: 0.0 for c in theta}
    for name, val in params.items():
        if name.startswith("C(config)[T."):
            c = name[len("C(config)[T."):-1]
            theta[c] = float(val)
            theta_se[c] = float(bse[name])

    beta_ig: dict[str, float] = {}
    for ig in cleaned_panel["item_gate"].unique():
        beta_ig[ig] = 0.0
    for name, val in params.items():
        if name.startswith("C(item_gate)[T."):
            ig = name[len("C(item_gate)[T."):-1]
            beta_ig[ig] = float(val)

    # ------------------------------------------------------------------
    # Universe of items = union of (problem, variant) across the *full* panel.
    # `full_panel` is what came in before perfect-separation drops, so we cover
    # every item observed by at least one config.
    # ------------------------------------------------------------------
    all_items = sorted(full_panel["item"].unique())
    by_problem: dict[str, list[str]] = {}
    for it in all_items:
        prob = it.split(":", 1)[0]
        by_problem.setdefault(prob, []).append(it)

    # Valid (config, item) pairs — only these contribute observed gate values.
    valid_keys: set[tuple[str, str]] = set(
        (r.config, r.item)
        for r in attempts.itertuples(index=False)
        if r.status == "valid"
    )

    # Observed gate values per (config, item, gate). Only keep entries where
    # the underlying attempt was valid; non-valid (parse_error, server_error,
    # ...) cells are left out so that the predictor imputes them.
    observed: dict[tuple[str, str, str], float] = {}
    for r in full_panel.itertuples(index=False):
        if (r.config, r.item) in valid_keys:
            observed[(r.config, r.item, r.gate)] = float(r.passed)

    # For dropped item-gates (no β fit) fall back to the observed mean across
    # configs that did attempt them. If still nothing, use 0.0 (worst case).
    fallback_gate: dict[str, float] = {}
    for it in all_items:
        for g in ("cp", "out"):
            ig = f"{it}/{g}"
            if ig in beta_ig:
                continue
            vals = [v for (c2, i2, g2), v in observed.items()
                    if i2 == it and g2 == g]
            fallback_gate[ig] = float(np.mean(vals)) if vals else 0.0

    # ------------------------------------------------------------------
    # Predicted score per config, including theta-CI based score CI.
    # ------------------------------------------------------------------
    out: dict[str, dict] = {}
    for cfg in config_names:
        # If config wasn't in the cleaned panel (dropped — perfect 0 / 1),
        # fall back to its observed mean if available, else 0/1.
        if cfg not in theta:
            cfg_full = full_panel[full_panel["config"] == cfg]
            if cfg_full.empty:
                continue
            mean_score = float(
                cfg_full[cfg_full["gate"].isin(["cp", "out"])]
                .groupby("gate")["passed"].mean()
                .reindex(["cp", "out"]).fillna(0.0)
                .pipe(lambda s: 0.4 * s["cp"] + 0.6 * s["out"])
            )
            out[cfg] = {
                "theta": None, "theta_se": None,
                "theta_ci_lo": None, "theta_ci_hi": None,
                "predicted_score": mean_score,
                "predicted_score_ci_lo": mean_score,
                "predicted_score_ci_hi": mean_score,
                "n_observed_items": cfg_full["item"].nunique(),
                "n_imputed_items": 0,
                "dropped_from_fit": True,
            }
            continue

        th = theta[cfg]
        th_se = theta_se[cfg]
        th_lo = th - 1.96 * th_se
        th_hi = th + 1.96 * th_se

        def score_at(theta_val: float) -> tuple[float, int, int]:
            """Match primary's composite_w0 aggregation:
              - per-problem score = mean over VALID variants only
              - if 0/k valid, backfill from imputed variant mean (this is
                the only place the imputation actually changes the result;
                primary backfills with 0 instead).
              - benchmark_score = mean over 50 problems.
            """
            problem_scores = []
            n_obs = 0
            n_imp = 0
            for prob, its in by_problem.items():
                obs_scores = []
                imp_scores = []
                for it in its:
                    cp_obs = observed.get((cfg, it, "cp"))
                    out_obs = observed.get((cfg, it, "out"))
                    if cp_obs is not None and out_obs is not None:
                        obs_scores.append(0.4 * cp_obs + 0.6 * out_obs)
                        n_obs += 1
                        continue
                    cp_ig = f"{it}/cp"
                    out_ig = f"{it}/out"
                    if cp_ig in beta_ig:
                        cp_hat = float(_logistic(
                            np.array([intercept + theta_val + beta_ig[cp_ig]])
                        )[0])
                    else:
                        cp_hat = fallback_gate.get(cp_ig, 0.0)
                    if out_ig in beta_ig:
                        out_hat = float(_logistic(
                            np.array([intercept + theta_val + beta_ig[out_ig]])
                        )[0])
                    else:
                        out_hat = fallback_gate.get(out_ig, 0.0)
                    imp_scores.append(0.4 * cp_hat + 0.6 * out_hat)
                    n_imp += 1
                if obs_scores:
                    problem_scores.append(float(np.mean(obs_scores)))
                elif imp_scores:
                    problem_scores.append(float(np.mean(imp_scores)))
                else:
                    problem_scores.append(0.0)
            score = float(np.mean(problem_scores)) if problem_scores else 0.0
            return score, n_obs, n_imp

        score, n_obs, n_imp = score_at(th)
        score_lo, _, _ = score_at(th_lo)
        score_hi, _, _ = score_at(th_hi)

        out[cfg] = {
            "theta": th,
            "theta_se": th_se,
            "theta_ci_lo": th_lo,
            "theta_ci_hi": th_hi,
            "predicted_score": score,
            "predicted_score_ci_lo": min(score_lo, score_hi),
            "predicted_score_ci_hi": max(score_lo, score_hi),
            "n_observed_items": n_obs,
            "n_imputed_items": n_imp,
            "dropped_from_fit": False,
        }
    return out


def _parse_gate_weights(spec: str) -> dict[str, float]:
    """Parse a 'parse=1,cp=32,out=8' spec; missing gates default to 1.0."""
    weights = {"parse": 1.0, "cp": 1.0, "out": 1.0}
    if not spec:
        return weights
    for kv in spec.split(","):
        k, _, v = kv.partition("=")
        k = k.strip(); v = v.strip()
        if k not in weights:
            raise ValueError(f"unknown gate {k!r}; expected one of {list(weights)}")
        weights[k] = float(v)
    return weights


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--db", default="results/bench.db")
    ap.add_argument("--mode", choices=["binary", "beta"], default="beta",
                    help="binary: dichotomize cp/out at --threshold (1PL Rasch). "
                         "beta: keep cp/out as continuous proportions and fit "
                         "fractional-logit GLM (default).")
    ap.add_argument("--threshold", type=float, default=0.99,
                    help="(binary mode only) Score threshold for cp/out pass")
    ap.add_argument("--min-items", type=int, default=50,
                    help="Drop configs with fewer attempted items than this")
    ap.add_argument("--gate-weight", default="parse=1,cp=1,out=1",
                    help="Per-gate var_weights as 'parse=N,cp=N,out=N'. "
                         "Default 1,1,1 treats every (config,item,gate) as "
                         "one effective Bernoulli trial. Set cp=32 / out=L to "
                         "weight by underlying lane / element counts when known.")
    ap.add_argument("--top-items", type=int, default=15)
    ap.add_argument("--json", dest="json_path", default=None,
                    help="Write per-config theta + Rasch-imputed composite score "
                         "to this JSON file. Disables the human-readable report "
                         "unless --report is also passed.")
    ap.add_argument("--report", action="store_true",
                    help="Force the human-readable report even when --json is set.")
    args = ap.parse_args()

    gate_weights = _parse_gate_weights(args.gate_weight)
    panel, attempts = fetch_panel(
        args.db, args.mode, args.threshold, args.min_items, gate_weights
    )
    print(
        f"Panel: {len(panel)} trials, "
        f"{panel.config.nunique()} configs, "
        f"{panel.item.nunique()} items × 3 gates, "
        f"mode={args.mode}, gate_weights={gate_weights}"
        + (f", threshold={args.threshold}" if args.mode == "binary" else ""),
        file=sys.stderr,
    )
    fit, cleaned_panel = fit_rasch(panel, args.mode)

    if args.json_path:
        all_configs = sorted(panel["config"].unique())
        imputed = compute_imputed_scores(
            fit, panel, cleaned_panel, attempts, all_configs
        )
        payload = {
            "fit_mode": args.mode,
            "ll": float(fit.llf),
            "n_trials": int(len(panel)),
            "n_trials_used": int(len(cleaned_panel)),
            "n_configs": int(len(all_configs)),
            "configs": imputed,
        }
        with open(args.json_path, "w") as fh:
            json.dump(payload, fh, indent=2, default=float)
        print(f"Wrote {args.json_path} ({len(imputed)} configs)", file=sys.stderr)
        if not args.report:
            return

    # Use cleaned_panel for the per-config rate report so n_items reflects
    # what the fit actually used. Use the full panel for the gate-aggregate
    # block so it surfaces parse_error rates that the cleaning step removed.
    report(panel, cleaned_panel, fit, top_items=args.top_items)


if __name__ == "__main__":
    main()
