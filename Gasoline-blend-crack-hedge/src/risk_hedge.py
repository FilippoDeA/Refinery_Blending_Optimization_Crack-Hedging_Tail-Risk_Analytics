import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def risk_metrics(pnl: pd.Series, alpha: float = 0.99) -> dict:
    """Parametric (Normal) vs. Historical VaR & CVaR on daily margin changes ($/bbl)."""
    x = pnl.dropna().to_numpy(dtype=float)
    if len(x) < 10:
        raise ValueError(f"Insufficient non-null observations ({len(x)}) for risk_metrics.")

    mu = float(x.mean())
    sigma = float(x.std(ddof=1))
    z = float(norm.ppf(alpha))

    param_var = -(mu - z * sigma)
    param_cvar = -mu + sigma * (float(norm.pdf(z)) / (1.0 - alpha))

    cutoff = float(np.quantile(x, 1.0 - alpha))
    hist_var = -cutoff
    hist_cvar = float(-x[x <= cutoff].mean())
    breach_pct = float((x < -param_var).mean() * 100.0)

    return {
        "n_obs": len(x),
        "alpha": alpha,
        "mean_pnl": round(mu, 4),
        "daily_std": round(sigma, 4),
        "param_var": round(param_var, 4),
        "hist_var": round(hist_var, 4),
        "param_cvar": round(param_cvar, 4),
        "hist_cvar": round(hist_cvar, 4),
        "cvar_tail_gap_pct": round((hist_cvar / param_cvar - 1.0) * 100.0, 1) if param_cvar > 0 else np.nan,
        "param_breach_pct": round(breach_pct, 2),
        "excess_kurtosis": round(float(kurtosis(x, fisher=True)), 2),
        "skewness": round(float(skew(x)), 2),
    }


def build_hedge_series(
    backtest_csv: Path,
    fixed_ratio: float = 0.30,
    ols_lookback: int = 60,
    tc_per_bbl: float = 0.02,
) -> pd.DataFrame:
    raw = pd.read_csv(backtest_csv, parse_dates=["trade_date"])
    df = (
        raw[raw["mode"] == "dynamic_lagged"]
        .sort_values("trade_date")
        .set_index("trade_date")
        .copy()
    )

    df["d_margin"] = df["gross_margin_bbl"].diff()
    df["d_wti"] = df["wti_bbl"].diff()
    df["d_rbob"] = df["rbob_bbl"].diff()
    df["d_bench"] = df["crack_1_1_bbl"].diff()

    # Mask roll days so contract-switch jumps do not contaminate daily P&L diffs
    roll_mask = df["is_roll_day"] == 1
    df.loc[roll_mask, ["d_margin", "d_wti", "d_rbob", "d_bench"]] = np.nan

    # Primary S&T hedge: physical-delta-sized fixed 1:1 WTI-RBOB crack spread
    df["d_hedged_fixed"] = df["d_margin"] - fixed_ratio * df["d_bench"]

    # Diagnostic only: naive 1.00x crack hedge (shows over-hedging risk on RBOB-linked slates)
    df["d_hedged_naive_1x"] = df["d_margin"] - 1.0 * df["d_bench"]

    # Lagged LP-implied 2-leg delta hedge (uses t-1 blend weights; strictly zero look-ahead)
    rbob_cost_mult = 1.08 * df["frac_1_reformate"] + 1.12 * df["frac_2_alkylate"]
    wti_cost_mult = 1.05 * df["frac_0_naphtha"] + 0.60 * df["frac_3_butane"]
    df["lp_rbob_delta_lag"] = (1.0 - rbob_cost_mult).shift(1)
    df["lp_wti_delta_lag"] = wti_cost_mult.shift(1)
    two_leg_turnover = (
        df["lp_rbob_delta_lag"].diff().abs().fillna(0.0)
        + df["lp_wti_delta_lag"].diff().abs().fillna(0.0)
    )
    df["d_hedged_lp_2leg_gross"] = df["d_margin"] - (
        df["lp_rbob_delta_lag"] * df["d_rbob"] - df["lp_wti_delta_lag"] * df["d_wti"]
    )
    df["d_hedged_lp_2leg_net"] = df["d_hedged_lp_2leg_gross"] - tc_per_bbl * two_leg_turnover

    # Optional QA/Strats: rolling OLS beta computed over non-roll observations, strictly lagged (t-1)
    valid = df[["d_margin", "d_bench"]].dropna()
    min_p = max(20, ols_lookback // 2)
    cov = valid["d_margin"].rolling(ols_lookback, min_periods=min_p).cov(valid["d_bench"])
    var = valid["d_bench"].rolling(ols_lookback, min_periods=min_p).var()
    beta_valid = (cov / var).replace([np.inf, -np.inf], np.nan).clip(lower=0.0, upper=2.0)

    df["ols_ratio"] = beta_valid.reindex(df.index).ffill().shift(1)
    ols_turnover = df["ols_ratio"].diff().abs().fillna(0.0)
    df["d_hedged_ols_gross"] = df["d_margin"] - df["ols_ratio"] * df["d_bench"]
    df["d_hedged_ols_net"] = df["d_hedged_ols_gross"] - tc_per_bbl * ols_turnover

    return df


def summarize_strategies(df: pd.DataFrame, strategy_cols: dict[str, str], label: str) -> pd.DataFrame:
    common = df[list(strategy_cols.values())].dropna()
    base_std = float(common[strategy_cols["unhedged"]].std(ddof=1))
    base_cvar99 = risk_metrics(common[strategy_cols["unhedged"]], alpha=0.99)["hist_cvar"]

    rows = []
    for alpha in (0.95, 0.99):
        for strat_name, col in strategy_cols.items():
            m = risk_metrics(common[col], alpha=alpha)
            var_red = (1.0 - (m["daily_std"] ** 2) / (base_std ** 2)) * 100.0
            std_red = (1.0 - m["daily_std"] / base_std) * 100.0
            cvar_red = (1.0 - m["hist_cvar"] / base_cvar99) * 100.0 if alpha == 0.99 else np.nan
            rows.append({
                "sample": label,
                "strategy": strat_name,
                **m,
                "std_reduction_pct": round(std_red, 1),
                "var_r2_pct": round(var_red, 1),
                "cvar99_reduction_pct": round(cvar_red, 1) if pd.notna(cvar_red) else np.nan,
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate benchmark crack hedges, LP delta, OLS, and VaR/CVaR.")
    parser.add_argument("--backtest", default=str(PROJECT_ROOT / "outputs" / "backtest_usgc_real_prices.csv"))
    parser.add_argument("--fixed-ratio", type=float, default=0.30, help="Primary executable 1:1 crack hedge ratio.")
    parser.add_argument("--ols-lookback", type=int, default=60, help="Non-roll observations for lagged rolling OLS.")
    parser.add_argument("--tc-per-bbl", type=float, default=0.02, help="Slippage/commission per bbl turned over.")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "outputs"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    df = build_hedge_series(
        Path(args.backtest),
        fixed_ratio=args.fixed_ratio,
        ols_lookback=args.ols_lookback,
        tc_per_bbl=args.tc_per_bbl,
    )

    # Full non-roll sample (without OLS warm-up)
    full_cols = {
        "unhedged": "d_margin",
        f"fixed_crack_{args.fixed_ratio:.2f}x": "d_hedged_fixed",
        "naive_crack_1.00x_diag": "d_hedged_naive_1x",
        "lp_2leg_net": "d_hedged_lp_2leg_net",
    }
    # Common sample (apples-to-apples including lagged rolling OLS)
    common_cols = {
        **full_cols,
        "ols_60d_gross": "d_hedged_ols_gross",
        "ols_60d_net": "d_hedged_ols_net",
    }

    full_summary = summarize_strategies(df, full_cols, label="full_non_roll")
    common_summary = summarize_strategies(df, common_cols, label="common_with_ols")
    summary_all = pd.concat([full_summary, common_summary], ignore_index=True)

    daily_out = out_dir / "risk_daily_pnl.csv"
    summary_out = out_dir / "risk_summary_table.csv"
    df.to_csv(daily_out)
    summary_all.to_csv(summary_out, index=False)

    # Print diagnostics
    valid_nr = df[df["d_margin"].notna()]
    corr_full = valid_nr["d_margin"].corr(valid_nr["d_bench"])
    print(f"\nSaved daily hedged P&L to {daily_out}")
    print(f"Saved VaR/CVaR summary table to {summary_out}")
    print("\n--- Physical Exposure Diagnostics (Dynamic Lagged, Non-Roll) ---")
    print(f"  Non-roll daily obs (full):      {len(valid_nr)}")
    print(f"  Mean LP-implied RBOB delta:     {df['lp_rbob_delta_lag'].mean():.4f} bbl/bbl")
    print(f"  Mean LP-implied WTI delta:      {df['lp_wti_delta_lag'].mean():.4f} bbl/bbl")
    print(f"  Mean net flat-price delta:      {(df['lp_rbob_delta_lag'] - df['lp_wti_delta_lag']).mean():+.4f} bbl/bbl")
    print(f"  Corr(d_margin, d_crack_1_1):    {corr_full:.4f}")
    print(f"  Mean lagged {args.ols_lookback}d OLS beta:      {df['ols_ratio'].mean():.4f} (min {df['ols_ratio'].min():.4f}, max {df['ols_ratio'].max():.4f})")
    print(f"  Assumed tc_per_bbl:             ${args.tc_per_bbl:.2f}/bbl")

    # Quick structuring quote: 99% Historical CVaR downside reference relative to mean margin
    mean_margin = float(df["gross_margin_bbl"].mean())
    print(f"\n  Mean realized gross margin:     ${mean_margin:.2f}/bbl")

    print("\n--- Common Sample Comparison (alpha = 0.99, incl. Rolling OLS) ---")
    disp = common_summary[common_summary["alpha"] == 0.99][[
        "strategy", "n_obs", "daily_std", "std_reduction_pct", "var_r2_pct",
        "param_var", "hist_var", "param_cvar", "hist_cvar",
        "cvar99_reduction_pct", "cvar_tail_gap_pct", "param_breach_pct",
        "skewness", "excess_kurtosis",
    ]]
    print(disp.to_string(index=False))

    print("\n--- Full Non-Roll Sample Comparison (alpha = 0.95 & 0.99) ---")
    disp_f = full_summary[[
        "alpha", "strategy", "n_obs", "daily_std", "std_reduction_pct",
        "param_var", "hist_var", "param_cvar", "hist_cvar", "cvar99_reduction_pct",
    ]]
    print(disp_f.to_string(index=False))


if __name__ == "__main__":
    main()