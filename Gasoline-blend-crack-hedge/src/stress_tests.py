import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_lp import feedstock_prices_bbl, solve_blend_lp

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _eval_scenario(
    name: str,
    shock_desc: str,
    base_margin: float,
    base_wti: float,
    base_rbob: float,
    shock_wti: float,
    shock_rbob: float,
    shock_margin: float,
    fixed_ratio: float,
    butane_before_pct: float,
    butane_after_pct: float,
    shadow_rvp_before: float,
    shadow_rvp_after: float,
    driver_note: str,
) -> dict:
    unhedged_dm = shock_margin - base_margin
    d_crack = (shock_rbob - shock_wti) - (base_rbob - base_wti)
    hedged_fixed_dm = unhedged_dm - fixed_ratio * d_crack
    hedged_naive_dm = unhedged_dm - 1.0 * d_crack
    return {
        "scenario": name,
        "shock_applied": shock_desc,
        "unhedged_dmargin_bbl": round(unhedged_dm, 4),
        f"hedged_{fixed_ratio:.2f}x_dmargin_bbl": round(hedged_fixed_dm, 4),
        "naive_1.00x_dmargin_bbl": round(hedged_naive_dm, 4),
        "butane_pct_before": round(butane_before_pct, 2),
        "butane_pct_after": round(butane_after_pct, 2),
        "shadow_rvp_before": round(shadow_rvp_before, 4),
        "shadow_rvp_after": round(shadow_rvp_after, 4),
        "key_driver": driver_note,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5 trader stress scenarios + seasonal switchover.")
    parser.add_argument("--specs", default=str(PROJECT_ROOT / "config" / "dwsim_specs.json"))
    parser.add_argument("--backtest", default=str(PROJECT_ROOT / "outputs" / "backtest_usgc_real_prices.csv"))
    parser.add_argument("--fixed-ratio", type=float, default=0.30)
    parser.add_argument("--basis-shock", type=float, default=4.0, help="Adverse regional basis move ($/bbl).")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "outputs" / "stress_scenarios.csv"))
    args = parser.parse_args()

    specs = json.loads(Path(args.specs).read_text(encoding="utf-8"))
    bt = pd.read_csv(args.backtest)
    dyn = bt[bt["mode"] == "dynamic_lagged"].copy()

    # Anchor market prices = sample mean WTI & RBOB (transparent, avoids single-day noise)
    base_wti = float(dyn["wti_bbl"].mean())
    base_rbob = float(dyn["rbob_bbl"].mean())
    summer_rvp = float(dyn["target_rvp_max"].min())   # ~7.80 PSI
    winter_rvp = float(dyn["target_rvp_max"].max())   # ~13.80 PSI

    ron_specs = specs["ron_specs"]
    rvp_idx = specs["rvp_index_1_25"]
    inv = specs["inventories_bbl"]
    batch = float(specs["batch_size_bbl"])
    target_ron = float(specs["target_ron_min"])

    p_base = feedstock_prices_bbl(base_wti, base_rbob)
    sol_sum = solve_blend_lp(p_base, ron_specs, rvp_idx, inv, batch, target_ron, summer_rvp)
    sol_win = solve_blend_lp(p_base, ron_specs, rvp_idx, inv, batch, target_ron, winter_rvp)
    if not (sol_sum["is_feasible"] and sol_win["is_feasible"]):
        raise RuntimeError("Baseline summer or winter anchor LP infeasible.")

    m_sum_base = base_rbob - float(np.dot(sol_sum["x"], p_base))
    m_win_base = base_rbob - float(np.dot(sol_win["x"], p_base))
    but_sum = float(sol_sum["x"][3]) * 100.0
    but_win = float(sol_win["x"][3]) * 100.0

    rows = []

    # 1. Crude Sell-Off: WTI -$15, RBOB -$15 (crack steady) — evaluated on summer anchor
    w1, r1 = base_wti - 15.0, base_rbob - 15.0
    m1 = r1 - float(np.dot(sol_sum["x"], feedstock_prices_bbl(w1, r1)))
    rows.append(_eval_scenario(
        "Crude Sell-Off (Summer)",
        "WTI -$15/bbl; RBOB -$15/bbl (crack steady)",
        m_sum_base, base_wti, base_rbob, w1, r1, m1, args.fixed_ratio,
        but_sum, but_sum, sol_sum["shadow_rvp_psi"], sol_sum["shadow_rvp_psi"],
        "Slight net-short flat-price exposure from RBOB-indexed feedstocks; crack hedge = $0 offset",
    ))

    # 2. Crack Compression: RBOB -$8, WTI flat (crack -$8) — both summer & winter shown
    w2, r2 = base_wti, base_rbob - 8.0
    m2_sum = r2 - float(np.dot(sol_sum["x"], feedstock_prices_bbl(w2, r2)))
    rows.append(_eval_scenario(
        "Crack Compression (Summer)",
        "RBOB -$8/bbl; WTI flat (crack -$8/bbl)",
        m_sum_base, base_wti, base_rbob, w2, r2, m2_sum, args.fixed_ratio,
        but_sum, but_sum, sol_sum["shadow_rvp_psi"], sol_sum["shadow_rvp_psi"],
        "Core margin compression; 0.30x hedge slightly over-offsets summer (~0.23x RBOB delta)",
    ))
    m2_win = r2 - float(np.dot(sol_win["x"], feedstock_prices_bbl(w2, r2)))
    rows.append(_eval_scenario(
        "Crack Compression (Winter)",
        "RBOB -$8/bbl; WTI flat (crack -$8/bbl)",
        m_win_base, base_wti, base_rbob, w2, r2, m2_win, args.fixed_ratio,
        but_win, but_win, sol_win["shadow_rvp_psi"], sol_win["shadow_rvp_psi"],
        "Higher winter crack delta (~0.35x); 0.30x hedge covers most downside",
    ))

    # 3. RVP Spec Switchover: Winter -> Summer RVP cap at unchanged flat prices
    rows.append(_eval_scenario(
        "RVP Spec Switchover",
        f"RVP cap {winter_rvp:.2f} -> {summer_rvp:.2f} PSI (flat prices)",
        m_win_base, base_wti, base_rbob, base_wti, base_rbob, m_sum_base, args.fixed_ratio,
        but_win, but_sum, sol_win["shadow_rvp_psi"], sol_sum["shadow_rvp_psi"],
        "Butane blend cut + Alkylate/Naphtha shift; paper crack hedge gives $0 protection",
    ))

    # 4. USGC Outage / Adverse Regional Basis Spike: unhedged -$4/bbl basis squeeze
    m4 = m_sum_base - args.basis_shock
    rows.append(_eval_scenario(
        "USGC Outage / Basis Squeeze",
        f"Adverse local basis -${args.basis_shock:.2f}/bbl vs NYMEX RB=F",
        m_sum_base, base_wti, base_rbob, base_wti, base_rbob, m4, args.fixed_ratio,
        but_sum, but_sum, sol_sum["shadow_rvp_psi"], sol_sum["shadow_rvp_psi"],
        "Pure physical location/blendstock basis bleed surviving NYMEX paper hedge",
    ))

    # 5. Butane Squeeze: Butane spikes from 0.60*WTI to 0.95*RBOB (re-solve LP)
    p_but_sq = p_base.copy()
    p_but_sq[3] = 0.95 * base_rbob
    sol_sq_sum = solve_blend_lp(p_but_sq, ron_specs, rvp_idx, inv, batch, target_ron, summer_rvp)
    m5_sum = base_rbob - float(np.dot(sol_sq_sum["x"], p_but_sq))
    rows.append(_eval_scenario(
        "Butane Squeeze (Summer)",
        f"Butane ${p_base[3]:.2f} -> ${p_but_sq[3]:.2f}/bbl (0.95x RBOB)",
        m_sum_base, base_wti, base_rbob, base_wti, base_rbob, m5_sum, args.fixed_ratio,
        but_sum, float(sol_sq_sum["x"][3]) * 100.0,
        sol_sum["shadow_rvp_psi"], sol_sq_sum["shadow_rvp_psi"],
        "Blending economics compressed; LP re-optimizes",
    ))
    sol_sq_win = solve_blend_lp(p_but_sq, ron_specs, rvp_idx, inv, batch, target_ron, winter_rvp)
    m5_win = base_rbob - float(np.dot(sol_sq_win["x"], p_but_sq))
    rows.append(_eval_scenario(
        "Butane Squeeze (Winter)",
        f"Butane ${p_base[3]:.2f} -> ${p_but_sq[3]:.2f}/bbl (0.95x RBOB)",
        m_win_base, base_wti, base_rbob, base_wti, base_rbob, m5_win, args.fixed_ratio,
        but_win, float(sol_sq_win["x"][3]) * 100.0,
        sol_win["shadow_rvp_psi"], sol_sq_win["shadow_rvp_psi"],
        "Winter butane exposure larger; paper crack hedge does not hedge NGL tightness",
    ))

    out_df = pd.DataFrame(rows)
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    print(f"\nAnchor Prices (sample mean): WTI = ${base_wti:.2f}/bbl | RBOB = ${base_rbob:.2f}/bbl | 1:1 Crack = ${base_rbob - base_wti:.2f}/bbl")
    print(f"Baseline Margins: Summer ({summer_rvp:.2f} PSI) = ${m_sum_base:.2f}/bbl (butane {but_sum:.2f}%) | Winter ({winter_rvp:.2f} PSI) = ${m_win_base:.2f}/bbl (butane {but_win:.2f}%)")
    print(f"Saved stress scenarios to {out_path}\n")
    print(out_df[[
        "scenario", "unhedged_dmargin_bbl", f"hedged_{args.fixed_ratio:.2f}x_dmargin_bbl",
        "naive_1.00x_dmargin_bbl", "butane_pct_before", "butane_pct_after",
        "shadow_rvp_before", "shadow_rvp_after",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()