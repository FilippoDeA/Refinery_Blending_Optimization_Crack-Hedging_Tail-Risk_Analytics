import json
from pathlib import Path
import numpy as np
import pandas as pd
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from backtest_lp import feedstock_prices_bbl, solve_blend_lp  # noqa: E402


def test_backtest_invariants():
    specs = json.loads((PROJECT_ROOT / "config" / "dwsim_specs.json").read_text(encoding="utf-8"))
    df = pd.read_csv(PROJECT_ROOT / "outputs" / "backtest_usgc_real_prices.csv")

    assert (df["is_feasible"] == 1).all(), "Found infeasible LP rows!"
    assert (df["mass_balance_err"] < 1e-6).all(), "Mass balance residual >= 1e-6!"

    frac_cols = [f"frac_{i}_{c.lower().replace(' ', '_').replace('-', '_')}" for i, c in enumerate(specs["components"])]
    X = df[frac_cols].to_numpy(dtype=float)

    # Non-negativity and tank bounds
    assert (X >= -1e-7).all(), "Negative blend fraction detected!"
    caps = np.array([inv / specs["batch_size_bbl"] for inv in specs["inventories_bbl"]], dtype=float)
    assert (X <= caps + 1e-6).all(), "Tank capacity bound violated!"

    # Quality specs
    assert (df["realized_ron"] >= df["target_ron_min"] - 1e-5).all(), "RON spec violated!"
    assert (df["realized_rvp_idx"] <= df["target_rvp_idx"] + 1e-4).all(), "RVP^1.25 spec violated!"

    # Zero-look-ahead check on static constancy
    static_X = df[df["mode"] == "static_baseline"][frac_cols].to_numpy(dtype=float)
    assert np.allclose(static_X, static_X[0], atol=1e-9), "static_baseline is not constant!"

    # Zero-look-ahead check: dynamic_lagged uses t-1 prices, NOT t prices
    prices_df = pd.read_csv(PROJECT_ROOT / "data" / "normalized_prices.csv").set_index("trade_date")
    sample = df[df["mode"] == "dynamic_lagged"].iloc[min(10, len(df[df["mode"] == "dynamic_lagged"]) - 1)]
    p_lag = feedstock_prices_bbl(
        float(prices_df.loc[sample["decision_price_date"], "wti_bbl"]),
        float(prices_df.loc[sample["decision_price_date"], "rbob_bbl"]),
    )
    recheck = solve_blend_lp(
        p_lag, specs["ron_specs"], specs["rvp_index_1_25"], specs["inventories_bbl"],
        float(specs["batch_size_bbl"]), float(sample["target_ron_min"]), float(sample["target_rvp_max"]),
    )
    assert np.allclose(sample[frac_cols].to_numpy(dtype=float), recheck["x"], atol=1e-6), "Look-ahead check failed!"