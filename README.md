# Refinery Blending Optimization, Crack Hedging & Tail-Risk Analytics

An end-to-end physical-to-paper commodity analytics project bridging **chemical process simulation (DWSIM)**, **daily linear programming (`scipy` HiGHS)**, **futures crack-spread hedging & VaR/CVaR risk modeling**, an **interactive Excel swap/hedge blotter**, and a **3-page Power BI executive dashboard**.

> **Data Transparency Note:** All market inputs rely on free public NYMEX front-month futures (`CL=F`, `RB=F`) and documented formulaic blendstock proxies rather than paid physical assessments (Platts/Argus/OPIS). DWSIM properties use ideal Raoult's-law RVP and piecewise PIONA RON proxies. The 7-market explorer adds an illustrative synthetic sine-wave basis overlay flagged explicitly (`Is_Synthetic_Basis_Proxy = 1`) and is isolated from the USGC risk/hedge engine.

---

## Key Highlights

- **Zero-Look-Ahead Blending Backtest:** Solves a daily least-cost gasoline blending LP across 4 components (`Naphtha`, `Reformate`, `Alkylate`, `Butane`) under tank-capacity, minimum-RON (`87.0`), and seasonal `RVP^1.25` constraints—strictly lagged so day-*t* dispatch uses day-*(t−1)* prices.
- **Shadow-Price Economics:** Extracts HiGHS dual variables for minimum RON, RVP headroom (`$/bbl/PSI` via chain rule on `RVP^1.25`), and the butane tank cap.
- **Right-Sized Crack Hedging:** Demonstrates why a naive `1.00x` 1:1 WTI–RBOB crack hedge **more than doubles** daily margin volatility on an RBOB-linked feedstock slate, whereas a delta-sized **`0.30x` fixed crack hedge** cuts daily volatility by **~72%** and 95% Historical CVaR by **~69%**—nearly matching rolling 60-day OLS (`71.0%`) net of `$0.02/bbl` turnover drag.
- **Physical Stress Testing:** Evaluates 5 trading/physical shocks (7 summer/winter rows), including regional basis squeeze, winter-to-summer RVP spec switchover, crude sell-off, crack compression, and butane squeeze with LP re-optimization.
- **Trader-Ready Tooling:** Includes an editable Excel hedge blotter (`refinery_hedge_blotter.xlsx`) with live formulas, indicative swap quotes, and fixed-vertex LP delta diagnostics, plus a 3-page Power BI report.

---

## Key Results (USGC Proxy Book — Latest Snapshot)

> *Update `n`, sample dates, and anchor prices after locking `--start 2024-01-01` or refreshing all Power BI visuals on the same 2025–2026 run.*

### 1. Hedge & Tail-Risk Benchmark (`α = 0.95`, Common Non-Roll Sample)

| Strategy | Daily σ ($/bbl) | σ Cut (%) | Norm VaR | Hist. CVaR | CVaR Cut (%) | Breach (%) | Excess Kurtosis |
|---|---:|---:|---:|---:|---:|---:|---:|
| Naive `1.00x` Crack (Diag.) | 1.1788 | −145.9% | 2.08 | 3.05 | −178.3% | 6.32% | 3.43 |
| Unhedged | 0.4793 | 0.0% | 0.74 | 1.09 | 0.0% | 3.68% | 4.66 |
| 60d Rolling OLS (Net)* | 0.1390 | 71.0% | 0.23 | 0.34 | 68.7% | 6.58% | 1.34 |
| Fixed `0.30x` Crack | 0.1355 | 71.7% | 0.23 | 0.34 | 68.8% | 6.58% | 1.23 |
| LP 2-Leg Delta (Net)* | 0.0794 | 83.4% | 0.13 | 0.20 | 82.0% | 5.00% | 2.44 |

*\*Net of `$0.02/bbl` slippage/commission on turnover. Exposure diagnostics: mean LP-implied RBOB delta `0.285`, WTI delta `0.315`, net flat-price delta `−0.030`, mean lagged 60d OLS beta `0.290`, `0.30x` variance R² `92.0%`.*

**Headline LP & `α = 0.99` Risk KPIs:**
- **RVP-Relaxation Uplift (Dynamic vs. Static):** `$3.19/bbl` <!-- verify sample window -->
- **Mean Shadow RVP:** `$1.21/bbl/PSI` <!-- verify sample window -->
- **Fixed `0.30x` at 99% Tail:** `71.9%` σ cut | `75.3%` Hist. CVaR cut <!-- verify n after rerun -->

### 2. Trader Stress Scenario Matrix (ΔMargin, $/bbl)

| Scenario | Shock Applied | Unhedged | `0.30x` Hedged | Naive `1.00x` | λ_RVP Pre → Post |
|---|---|---:|---:|---:|---:|
| USGC Outage / Basis Squeeze | Local basis `−$4.00/bbl` vs. RB=F | −$4.00 | −$4.00 | −$4.00 | 1.13 → 1.13 |
| RVP Spec Switchover | Cap `13.80 → 7.80 PSI` (flat prices) | −$7.31 | −$7.31 | −$7.31 | 1.30 → 1.13 |
| Crude Sell-Off (Summer) | WTI `−$15`, RBOB `−$15` (crack flat) | +$0.82 | +$0.82 | +$0.82 | 1.13 → 1.13 |
| Crack Compression (Winter) | RBOB `−$8`, WTI flat | −$2.78 | −$0.38 | +$5.22 | 1.30 → 1.30 |
| Crack Compression (Summer) | RBOB `−$8`, WTI flat | −$1.82 | +$0.58 | +$6.18 | 1.13 → 1.13 |
| Butane Squeeze (Winter) | Butane `$44.89 → $98.35` (`0.95× RBOB`) | −$8.61 | −$8.61 | −$8.61 | 1.30 → 0.37 |
| Butane Squeeze (Summer) | Butane `$44.89 → $98.35` (`0.95× RBOB`) | −$3.37 | −$3.37 | −$3.37 | 1.13 → 0.32 |

*(Re-run `stress_tests.py` after locking your date window so the displayed anchor WTI/RBOB prices and Butane shock match identically.)*

---

## Architecture & Pipeline

```text
Blending_Model.dwxmz (DWSIM, offline Windows run)
        │
        ▼  src/export_dwsim_specs.py
config/dwsim_specs.json
        │
        ├──────────────────────────────┐
        │   yfinance (CL=F, RB=F×42)   │
        │         │                    │
        │         ▼  src/ingest_prices.py
        │   data/normalized_prices.csv (+ optional SQLite db)
        │         │                    │
        ▼         ▼                    │
  src/backtest_lp.py ──────────────────┼──► outputs/backtest_usgc_real_prices.csv
        │                              │    outputs/{trades,tanks}_7markets_pbi.csv (--export-7markets)
        ├────────────────┐             │
        ▼                ▼             │
  src/risk_hedge.py   src/stress_tests.py
        │                │
        ▼                ▼
  risk_daily_pnl.csv   stress_scenarios.csv
  risk_summary_table.csv
        │                │
        └───────┬────────┘
                ▼  src/build_blotter.py
  outputs/excel_blotter/refinery_hedge_blotter.xlsx
  outputs/powerbi_export/{powerbi_rolling_var,powerbi_pnl_hist}.csv
                │
                ▼
  Refinery_Logistics_Dashboard.pbix (3-page Power BI report)
```

### Repository Layout

```text
├── config/
│   └── dwsim_specs.json               # Exported stream RVP, RVP^1.25, RON, tank caps
├── data/
│   └── normalized_prices.csv          # Aligned $/bbl futures + heuristic roll flags
├── outputs/
│   ├── backtest_usgc_real_prices.csv  # Daily dynamic_lagged, static_baseline & foresight
│   ├── risk_daily_pnl.csv             # Roll-masked daily unhedged & hedged ΔMargin
│   ├── risk_summary_table.csv         # α = 0.95 & 0.99 VaR/CVaR metrics (full & common)
│   ├── stress_scenarios.csv           # 5 stress tests (7 summer/winter rows)
│   ├── excel_blotter/
│   │   └── refinery_hedge_blotter.xlsx
│   └── powerbi_export/
│       ├── powerbi_rolling_var.csv    # Lagged 60-obs rolling 99% VaR (min_periods=30)
│       └── powerbi_pnl_hist.csv       # $0.10/bbl histogram bins
├── src/
│   ├── export_dwsim_specs.py          # Headless DWSIM property extractor (Windows/Python.NET)
│   ├── ingest_prices.py               # yfinance ingestion, unit conversion, roll flags, SQLite
│   ├── backtest_lp.py                 # HiGHS LP solver, dual extraction, 7-market proxy export
│   ├── risk_hedge.py                  # Crack hedges, LP 2-leg delta, OLS beta, VaR/CVaR
│   ├── stress_tests.py                # Physical/basis/RVP/butane shock engine
│   └── build_blotter.py               # Excel blotter builder + Power BI helper CSVs
├── tests/
│   └── test_lp_invariants.py          # Feasibility, mass balance, bounds, specs & lag checks
└── Refinery_Logistics_Dashboard.pbix  # (Add file / screenshots if published)
```

---

## Methodology & Key Assumptions

| Dimension | Implementation |
|---|---|
| **Futures Inputs** | `CL=F` (`$/bbl`) and `RB=F × 42` (`$/gal → $/bbl`); inner-joined on valid trading days. Optional `HO=F × 42` (`--include-ulsd`) for 3:2:1 crack checks. |
| **Roll-Day Hygiene** | Calendar heuristic masks `CL=F` (~3rd–4th bday before the 25th) and `RB=F`/`HO=F` (month-start & month-end) contract rolls on `ΔMargin` diffs; flags `> 4σ` non-roll jumps for manual inspection (never auto-masked). Override with `--roll-dates-csv` when using CME/Bloomberg data. |
| **Feedstock Cost Proxies** | Naphtha `1.05 × WTI`, Reformate `1.08 × RBOB`, Alkylate `1.12 × RBOB`, Butane `0.60 × WTI`. |
| **LP Constraints** | Batch `100,000 bbl`; tank caps `[80k, 40k, 70k, 20k] bbl`; `RON ≥ 87.0`; `RVP^1.25 ≤ target_rvp^1.25` (cosine `7.80–13.80 PSI` by default, or EPA-style step via `--rvp-mode seasonal_step`). |
| **Modes** | `dynamic_lagged` (dispatch at *t−1* prices, realized at *t*), `static_baseline` (constant feasible mix at `t=0` & min RVP), and `foresight` (diagnostic upper bound only). |
| **Rolling VaR Estimator** | Strictly lagged (`.shift(1)`) `window = 60`, `min_periods = 30` observations over non-roll days for both Gaussian and Historical 99% VaR. |
| **7-Market Explorer** | Adds synthetic sine-wave basis overlays across 7 hubs (`PADD1_NY`, `ARA_Rotterdam`, `Mexico_Tuxpan`, `Brazil_Santos` [Southern-Hemisphere phase shift `π`], `WAF_Lagos`, `Singapore`, `AG_Fujairah`). |

---

## Dashboard Pages (`Refinery_Logistics_Dashboard.pbix`)

1. **Backtest & Tail Risk:** RVP-relaxation uplift, mean shadow RVP, `0.30x` σ/CVaR cuts, cumulative margin (`dynamic_lagged` vs. `static_baseline`), `$0.10/bbl` daily ΔMargin histogram, and lagged 60-obs rolling 99% VaR backtest.
2. **Hedge & Stress:** `α = 0.95 / 0.99` confidence slicer, LP-implied RBOB/WTI/flat-price deltas vs. 60d OLS beta, strategy risk benchmark table & chart (`Naive 1.00x`, `Unhedged`, `60d OLS Net`, `Fixed 0.30x`, `LP 2-Leg Net`), and trader stress scenario matrix with pre/post `λ_RVP`.
3. **7-Market Proxy Explorer:** Simulated freight-adjusted netbacks, binding tank constraint (`REFORMATE`), optimal blend slate donut (`Reformate 40.0%`, `Alkylate 25.2%`, `Naphtha 23.7%`, `Butane 11.1%`), destination summary table, and map visual (explicitly tagged as synthetic proxy).

*(Add screenshots from `/assets` here if you include them in the repo.)*

---

## Quickstart

### Requirements
Python 3.10+ with `numpy`, `pandas`, `scipy`, `yfinance`, `openpyxl`, and `pytest`. *(Optional offline step: Windows + DWSIM + `pythonnet` for `export_dwsim_specs.py`.)*

```bash
# 0. (Optional, Windows + DWSIM only) Export stream specs from flowsheet
python src/export_dwsim_specs.py --dwsim-dir "<PATH_TO_DWSIM>" --flowsheet Blending_Model.dwxmz

# 1. Fetch & align NYMEX futures (use --start to lock a reproducible window)
python src/ingest_prices.py --start 2024-01-01 --sqlite db/market_data.db

# 2. Run decoupled LP backtest (+ optional 7-market proxy CSVs for Power BI)
python src/backtest_lp.py --rvp-mode cosine --export-7markets

# 3. Evaluate hedges, tail risk (VaR/CVaR), and stress tests
python src/risk_hedge.py --fixed-ratio 0.30 --ols-lookback 60 --tc-per-bbl 0.02
python src/stress_tests.py --fixed-ratio 0.30 --basis-shock 4.0

# 4. Build interactive Excel blotter & Power BI helper CSVs
python src/build_blotter.py --fixed-ratio 0.30

# 5. Verify LP & zero-look-ahead invariants
pytest -q
```

---

## Testing & Verification

`tests/test_lp_invariants.py` asserts across all backtest rows:
- 100% LP solver feasibility and mass-balance residual `< 1e-6`
- Non-negativity and tank-capacity upper bounds
- Minimum RON (`87.0`) and `RVP^1.25` spec compliance
- `static_baseline` constancy over time
- **Zero-look-ahead check:** independently re-solves a `dynamic_lagged` row using `decision_price_date` (*t−1*) prices and confirms exact solution match (`atol = 1e-6`)

---

## Limitations & Next Steps

- Replace formulaic feedstock multipliers and synthetic hub basis curves with physical spot assessments (e.g., Platts/OPIS USGC naphtha, reformate, alkylate, Mont Belvieu butane) and exact CME contract roll calendars.
- Incorporate unit-level nonlinearities (e.g., alkylation/reformer capacity turns, Reid Vapor Pressure non-ideal mixing interaction terms, octane giveaway penalties) and explicit swap/options hedges for butane and RVP-switch exposure.
