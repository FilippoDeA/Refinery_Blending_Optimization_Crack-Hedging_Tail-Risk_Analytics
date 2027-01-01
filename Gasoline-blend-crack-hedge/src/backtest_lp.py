import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Documented free-data feedstock proxies matching existing python_script.py
def feedstock_prices_bbl(wti_bbl: float, rbob_bbl: float) -> list[float]:
    return [
        wti_bbl * 1.05,   # Straight-run Naphtha (proxy)
        rbob_bbl * 1.08,  # Reformate (proxy)
        rbob_bbl * 1.12,  # Alkylate (proxy)
        wti_bbl * 0.60,   # Butane (proxy)
    ]


# Existing 7 Power BI destinations (wave retained ONLY for optional Power BI visual toggle)
MARKET_DYNAMICS = {
    "PADD1_NY":      {"rbob_mult": 1.044, "wave_speed": 2.0, "offset": 0.0, "volatility": 4.5, "freight": 0.51, "rvp_offset": 0.0},
    "ARA_Rotterdam": {"rbob_mult": 1.024, "wave_speed": 1.8, "offset": 1.5, "volatility": 5.2, "freight": 1.33, "rvp_offset": 0.0},
    "Mexico_Tuxpan": {"rbob_mult": 1.072, "wave_speed": 2.2, "offset": 0.7, "volatility": 3.0, "freight": 0.12, "rvp_offset": 0.0},
    "Brazil_Santos": {"rbob_mult": 1.084, "wave_speed": 1.5, "offset": 2.3, "volatility": 6.0, "freight": 1.23, "rvp_offset": math.pi},
    "WAF_Lagos":     {"rbob_mult": 1.078, "wave_speed": 2.0, "offset": 3.1, "volatility": 4.0, "freight": 1.47, "rvp_offset": 0.0},
    "Singapore":     {"rbob_mult": 1.032, "wave_speed": 2.5, "offset": 4.2, "volatility": 5.5, "freight": 2.81, "rvp_offset": 0.0},
    "AG_Fujairah":   {"rbob_mult": 1.028, "wave_speed": 2.1, "offset": 3.8, "volatility": 5.0, "freight": 2.45, "rvp_offset": 0.0},
}


def seasonal_rvp_cap(date_obj: pd.Timestamp, rvp_offset: float = 0.0, mode: str = "cosine") -> float:
    if mode == "seasonal_step":
        # Stylized USGC EPA-like summer/winter step (May-Sep summer, Oct-Apr winter; flip for Southern Hemisphere)
        is_summer = date_obj.month in (5, 6, 7, 8, 9)
        if abs(rvp_offset - math.pi) < 1e-6:
            is_summer = not is_summer
        return 7.8 if is_summer else 13.5
    days_in_year = 366.0 if date_obj.is_leap_year else 365.0
    angle = (2.0 * math.pi * date_obj.day_of_year) / days_in_year + rvp_offset
    return 10.8 + 3.0 * math.cos(angle)


def solve_blend_lp(
    prices: list[float],
    ron_specs: list[float],
    rvp_indices: list[float],
    inventories: list[float],
    batch_size: float,
    target_ron: float,
    target_rvp_max: float,
) -> dict:
    target_rvp_idx = math.pow(target_rvp_max, 1.25)
    n = len(prices)
    bounds = [(0.0, min(1.0, inv / batch_size)) for inv in inventories]

    res = linprog(
        c=np.asarray(prices, dtype=float),
        A_ub=np.asarray([[-r for r in ron_specs], rvp_indices], dtype=float),
        b_ub=np.asarray([-target_ron, target_rvp_idx], dtype=float),
        A_eq=np.ones((1, n), dtype=float),
        b_eq=np.array([1.0], dtype=float),
        bounds=bounds,
        method="highs",
    )

    if not res.success:
        return {
            "is_feasible": False,
            "status": int(res.status),
            "message": str(res.message),
            "x": None,
            "opt_cost_bbl": np.nan,
            "shadow_ron_pt": np.nan,
            "shadow_rvp_idx": np.nan,
            "shadow_rvp_psi": np.nan,
            "shadow_butane_cap_per_pct": np.nan,
        }

    # SciPy HiGHS sign convention for minimization (A_ub x <= b_ub): marginals <= 0
    shadow_ron_pt = np.nan
    shadow_rvp_idx = np.nan
    shadow_rvp_psi = np.nan
    if res.ineqlin is not None and res.ineqlin.marginals is not None:
        m_ron, m_rvp = float(res.ineqlin.marginals[0]), float(res.ineqlin.marginals[1])
        shadow_ron_pt = -m_ron           # +$/bbl cost per +1.0 RON requirement
        shadow_rvp_idx = -m_rvp          # $/bbl saved per +1.0 unit of RVP^1.25 headroom
        # Chain rule: d(RVP^1.25)/d(RVP) = 1.25 * RVP^0.25
        shadow_rvp_psi = shadow_rvp_idx * 1.25 * math.pow(target_rvp_max, 0.25)

    shadow_butane_per_pct = np.nan
    if res.upper is not None and res.upper.marginals is not None:
        # Marginal on x_butane <= u_butane is <= 0; multiply by 0.01 for $/bbl saved per +1% batch cap
        shadow_butane_per_pct = -float(res.upper.marginals[3]) * 0.01

    return {
        "is_feasible": True,
        "status": int(res.status),
        "message": str(res.message),
        "x": res.x.astype(float),
        "opt_cost_bbl": float(res.fun),
        "shadow_ron_pt": shadow_ron_pt,
        "shadow_rvp_idx": shadow_rvp_idx,
        "shadow_rvp_psi": shadow_rvp_psi,
        "shadow_butane_cap_per_pct": shadow_butane_per_pct,
    }


def _row_from_solution(
    date_obj: pd.Timestamp,
    mode: str,
    sol_date_str: str,
    is_roll_day: int,
    wti_t: float,
    rbob_t: float,
    prices_t: list[float],
    target_rvp_max: float,
    target_ron: float,
    ron_specs: list[float],
    rvp_indices: list[float],
    sol: dict,
    components: list[str],
) -> dict:
    x = sol["x"]
    if sol["is_feasible"] and x is not None:
        realized_cost = float(np.dot(x, np.asarray(prices_t, dtype=float)))
        gross_margin = rbob_t - realized_cost
        mass_err = abs(float(np.sum(x)) - 1.0)
        realized_ron = float(np.dot(x, np.asarray(ron_specs, dtype=float)))
        realized_rvp_idx = float(np.dot(x, np.asarray(rvp_indices, dtype=float)))
        frac_cols = {f"frac_{i}_{c.lower().replace(' ', '_').replace('-', '_')}": float(x[i]) for i, c in enumerate(components)}
        butane_pct = float(x[3]) * 100.0
    else:
        realized_cost = np.nan
        gross_margin = np.nan
        mass_err = np.nan
        realized_ron = np.nan
        realized_rvp_idx = np.nan
        frac_cols = {f"frac_{i}_{c.lower().replace(' ', '_').replace('-', '_')}": np.nan for i, c in enumerate(components)}
        butane_pct = np.nan

    return {
        "trade_date": date_obj.strftime("%Y-%m-%d"),
        "decision_price_date": sol_date_str,
        "mode": mode,
        "is_roll_day": int(is_roll_day),
        "is_feasible": int(sol["is_feasible"]),
        "solver_status": sol["status"],
        "wti_bbl": wti_t,
        "rbob_bbl": rbob_t,
        "crack_1_1_bbl": rbob_t - wti_t,
        "target_rvp_max": target_rvp_max,
        "target_rvp_idx": math.pow(target_rvp_max, 1.25),
        "target_ron_min": target_ron,
        "realized_ron": realized_ron,
        "realized_rvp_idx": realized_rvp_idx,
        "mass_balance_err": mass_err,
        "realized_cost_bbl": realized_cost,
        "gross_margin_bbl": gross_margin,
        "butane_blend_pct": butane_pct,
        "shadow_ron_pt": sol["shadow_ron_pt"],
        "shadow_rvp_idx": sol["shadow_rvp_idx"],
        "shadow_rvp_psi": sol["shadow_rvp_psi"],
        "shadow_butane_cap_per_pct": sol["shadow_butane_cap_per_pct"],
        **frac_cols,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Decoupled lagged LP backtest vs static baseline.")
    parser.add_argument("--specs", default=str(PROJECT_ROOT / "config" / "dwsim_specs.json"))
    parser.add_argument("--prices", default=str(PROJECT_ROOT / "data" / "normalized_prices.csv"))
    parser.add_argument("--rvp-mode", choices=["cosine", "seasonal_step"], default="cosine")
    parser.add_argument("--export-7markets", action="store_true", help="Also write 7-market Power BI CSVs (with proxy flags).")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "outputs"))
    args = parser.parse_args()

    specs = json.loads(Path(args.specs).read_text(encoding="utf-8"))
    prices_df = pd.read_csv(args.prices)
    prices_df["trade_date"] = pd.to_datetime(prices_df["trade_date"])
    prices_df = prices_df.sort_values("trade_date").reset_index(drop=True)

    components = specs["components"]
    ron_specs = specs["ron_specs"]
    rvp_indices = specs["rvp_index_1_25"]
    inventories = specs["inventories_bbl"]
    batch_size = float(specs["batch_size_bbl"])
    target_ron = float(specs["target_ron_min"])

    # Static baseline: single year-round feasible slate solved at t=0 prices and tightest RVP cap
    rvp_caps = [seasonal_rvp_cap(d, 0.0, args.rvp_mode) for d in prices_df["trade_date"]]
    min_rvp = min(rvp_caps)
    p0 = feedstock_prices_bbl(float(prices_df.loc[0, "wti_bbl"]), float(prices_df.loc[0, "rbob_bbl"]))
    static_sol = solve_blend_lp(p0, ron_specs, rvp_indices, inventories, batch_size, target_ron, min_rvp)
    if not static_sol["is_feasible"]:
        raise RuntimeError(
            f"Static year-round baseline infeasible at tightest RVP={min_rvp:.2f} PSI: {static_sol['message']}. "
            "Check extracted DWSIM RVP/RON values in config/dwsim_specs.json."
        )

    rows = []
    # Start dynamic_lagged at index 1 so day t always uses day t-1 prices
    for i in range(1, len(prices_df)):
        row_t = prices_df.iloc[i]
        row_tm1 = prices_df.iloc[i - 1]
        date_t = row_t["trade_date"]
        wti_t, rbob_t = float(row_t["wti_bbl"]), float(row_t["rbob_bbl"])
        p_t = feedstock_prices_bbl(wti_t, rbob_t)
        p_tm1 = feedstock_prices_bbl(float(row_tm1["wti_bbl"]), float(row_tm1["rbob_bbl"]))
        rvp_t = rvp_caps[i]
        is_roll = int(row_t["is_roll_day"])

        # Mode A: Dynamic LP (lagged t-1 prices, known day t spec)
        sol_dyn = solve_blend_lp(p_tm1, ron_specs, rvp_indices, inventories, batch_size, target_ron, rvp_t)
        rows.append(_row_from_solution(
            date_t, "dynamic_lagged", row_tm1["trade_date"].strftime("%Y-%m-%d"),
            is_roll, wti_t, rbob_t, p_t, rvp_t, target_ron, ron_specs, rvp_indices, sol_dyn, components
        ))

        # Mode B: Static Baseline (constant feasible mix solved at t=0 & min_rvp)
        rows.append(_row_from_solution(
            date_t, "static_baseline", prices_df.loc[0, "trade_date"].strftime("%Y-%m-%d"),
            is_roll, wti_t, rbob_t, p_t, rvp_t, target_ron, ron_specs, rvp_indices, static_sol, components
        ))

        # Mode C: Perfect Foresight (diagnostic upper bound only — NOT an achievable return)
        sol_pf = solve_blend_lp(p_t, ron_specs, rvp_indices, inventories, batch_size, target_ron, rvp_t)
        rows.append(_row_from_solution(
            date_t, "foresight", date_t.strftime("%Y-%m-%d"),
            is_roll, wti_t, rbob_t, p_t, rvp_t, target_ron, ron_specs, rvp_indices, sol_pf, components
        ))

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    res_df = pd.DataFrame(rows)
    out_csv = out_dir / "backtest_usgc_real_prices.csv"
    res_df.to_csv(out_csv, index=False)

    # Print verified console summary
    piv = res_df.pivot(index="trade_date", columns="mode", values="gross_margin_bbl")
    dyn_df = res_df[res_df["mode"] == "dynamic_lagged"]
    infeas = int((res_df["is_feasible"] == 0).sum())
    max_mb = float(res_df["mass_balance_err"].max())
    uplift = piv["dynamic_lagged"] - piv["static_baseline"]
    lag_cost = piv["foresight"] - piv["dynamic_lagged"]

    print(f"\nSaved USGC real-price backtest ({len(piv)} trading days) to {out_csv}")
    print(f"  RVP schedule mode:          {args.rvp_mode} (min={min_rvp:.2f}, max={max(rvp_caps):.2f} PSI)")
    print(f"  Static slate fractions:     {[round(v, 4) for v in static_sol['x']]}")
    print(f"  Infeasible LP rows (all):   {infeas}")
    print(f"  Max mass-balance residual:  {max_mb:.2e}")
    print(f"  Mean gross margin ($/bbl):")
    print(f"    dynamic_lagged:           {piv['dynamic_lagged'].mean():.4f}")
    print(f"    static_baseline:          {piv['static_baseline'].mean():.4f}")
    print(f"    foresight (diag. only):   {piv['foresight'].mean():.4f}")
    print(f"  Dynamic vs Static uplift:   {uplift.mean():+.4f} $/bbl  (hit rate: {(uplift > 0).mean() * 100:.1f}%)")
    print(f"  1-day dispatch lag cost:    {lag_cost.mean():+.4f} $/bbl")
    print(f"  Mean butane blend %:        {dyn_df['butane_blend_pct'].mean():.2f}%  (min {dyn_df['butane_blend_pct'].min():.2f}%, max {dyn_df['butane_blend_pct'].max():.2f}%)")
    print(f"  Mean shadow_rvp ($/bbl/PSI):{dyn_df['shadow_rvp_psi'].mean():.4f}  (max {dyn_df['shadow_rvp_psi'].max():.4f})")
    print(f"  Mean shadow_butane ($/bbl/+1%): {dyn_df['shadow_butane_cap_per_pct'].mean():.4f}")

    if args.export_7markets:
        trade_rows, tank_rows = [], []
        for i in range(1, len(prices_df)):
            row_t = prices_df.iloc[i]
            row_tm1 = prices_df.iloc[i - 1]
            date_t = row_t["trade_date"]
            d_str = date_t.strftime("%Y-%m-%d")
            wti_t, rbob_t = float(row_t["wti_bbl"]), float(row_t["rbob_bbl"])
            p_t = feedstock_prices_bbl(wti_t, rbob_t)
            p_tm1 = feedstock_prices_bbl(float(row_tm1["wti_bbl"]), float(row_tm1["rbob_bbl"]))

            for dest, cfg in MARKET_DYNAMICS.items():
                rvp_t = seasonal_rvp_cap(date_t, cfg["rvp_offset"], args.rvp_mode)
                sol = solve_blend_lp(p_tm1, ron_specs, rvp_indices, inventories, batch_size, target_ron, rvp_t)
                realized_cost = float(np.dot(sol["x"], np.asarray(p_t))) if sol["is_feasible"] else np.nan
                base_price = rbob_t * cfg["rbob_mult"]
                wave_bbl = math.sin((i * cfg["wave_speed"]) / 58.0 + cfg["offset"]) * cfg["volatility"]
                trade_rows.append({
                    "Date": d_str,
                    "Destination": dest,
                    "Base_Spot_Price_bbl": base_price,
                    "Synthetic_Basis_Wave_bbl": wave_bbl,
                    "Market_Spot_Price_bbl": base_price + wave_bbl,
                    "Freight_Cost_bbl": cfg["freight"],
                    "Optimized_Blend_Cost_bbl": realized_cost,
                    "Target_RVP_Limit": rvp_t,
                    "Shadow_RVP_PSI": sol["shadow_rvp_psi"],
                    "Is_Feasible": int(sol["is_feasible"]),
                    "Is_Synthetic_Basis_Proxy": 1,
                })
                if sol["is_feasible"] and sol["x"] is not None:
                    for comp, frac, cap, comp_p in zip(components, sol["x"], inventories, p_t):
                        used = float(frac) * batch_size
                        util = used / cap
                        tank_rows.append({
                            "Date": d_str,
                            "Destination": dest,
                            "Component": comp,
                            "Component_Spot_Price_bbl": comp_p,
                            "Used_Volume_bbl": used,
                            "Tank_Capacity_bbl": cap,
                            "Volume_Fraction": float(frac),
                            "Capacity_Utilization_Pct": util,
                            "Is_Bottleneck": int(util >= 0.99),
                        })

        pbi_trades = out_dir / "trades_7markets_pbi.csv"
        pbi_tanks = out_dir / "tanks_7markets_pbi.csv"
        pd.DataFrame(trade_rows).to_csv(pbi_trades, index=False)
        pd.DataFrame(tank_rows).to_csv(pbi_tanks, index=False)
        print(f"Saved Power BI 7-market proxy tables to {pbi_trades} & {pbi_tanks}")


if __name__ == "__main__":
    main()