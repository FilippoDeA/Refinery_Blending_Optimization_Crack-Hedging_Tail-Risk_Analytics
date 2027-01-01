import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from scipy.stats import norm

from backtest_lp import feedstock_prices_bbl, solve_blend_lp

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _write_df_sheet(ws, df: pd.DataFrame, header_fill: PatternFill, header_font: Font) -> None:
    cols = list(df.columns)
    ws.append(cols)
    for col_idx in range(1, len(cols) + 1):
        c = ws.cell(row=1, column=col_idx)
        c.fill = header_fill
        c.font = header_font
        c.alignment = Alignment(horizontal="center", vertical="center")

    for row in df.itertuples(index=False, name=None):
        clean_row = [None if pd.isna(v) else v for v in row]
        ws.append(clean_row)

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(cols))}{len(df) + 1}"

    for col_idx, col_name in enumerate(cols, start=1):
        letter = get_column_letter(col_idx)
        max_len = max(
            len(str(col_name)),
            *(len(str(x)) for x in df.iloc[:100, col_idx - 1].dropna().head(50).tolist()),
        ) if len(df) > 0 else len(str(col_name))
        ws.column_dimensions[letter].width = min(max(max_len + 3, 12), 40)


def build_powerbi_exports(daily_df: pd.DataFrame, out_dir: Path, window: int = 60) -> None:
    pbi_dir = out_dir / "powerbi_export"
    pbi_dir.mkdir(parents=True, exist_ok=True)

    valid = daily_df[daily_df["d_margin"].notna()].sort_values("trade_date").copy()
    z99 = float(norm.ppf(0.99))

    # Strictly lagged rolling 60-obs 99% VaR (zero look-ahead)
    mu = valid["d_margin"].rolling(window, min_periods=30).mean().shift(1)
    sigma = valid["d_margin"].rolling(window, min_periods=30).std(ddof=1).shift(1)
    valid["roll60_param_var99_neg"] = mu - z99 * sigma
    valid["roll60_hist_var99_neg"] = valid["d_margin"].rolling(window, min_periods=30).quantile(0.01).shift(1)
    valid["is_param_breach_99"] = (
        valid["roll60_param_var99_neg"].notna() & (valid["d_margin"] < valid["roll60_param_var99_neg"])
    ).astype(int)
    valid["is_hist_breach_99"] = (
        valid["roll60_hist_var99_neg"].notna() & (valid["d_margin"] < valid["roll60_hist_var99_neg"])
    ).astype(int)

    roll_cols = [
        "trade_date", "gross_margin_bbl", "d_margin", "d_hedged_fixed",
        "roll60_param_var99_neg", "roll60_hist_var99_neg",
        "is_param_breach_99", "is_hist_breach_99", "ols_ratio",
    ]
    roll_out = valid[roll_cols].copy()
    roll_out["trade_date"] = pd.to_datetime(roll_out["trade_date"]).dt.strftime("%Y-%m-%d")
    roll_out.to_csv(pbi_dir / "powerbi_rolling_var.csv", index=False)

    # Tidy $0.10/bbl histogram bins comparing Unhedged vs Fixed Benchmark Hedge
    bin_width = 0.10
    hist_parts = []
    for label, col in [("Unhedged", "d_margin"), ("Fixed_Crack_Hedge", "d_hedged_fixed")]:
        vals = valid[col].dropna()
        bins = (np.floor(vals / bin_width) * bin_width).round(2)
        vc = bins.value_counts().sort_index().reset_index()
        vc.columns = ["pnl_bin_bbl", "day_count"]
        vc["series"] = label
        hist_parts.append(vc[["series", "pnl_bin_bbl", "day_count"]])
    pd.concat(hist_parts, ignore_index=True).to_csv(pbi_dir / "powerbi_pnl_hist.csv", index=False)

    print(f"Saved Power BI helper CSVs to {pbi_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build interactive Excel hedge blotter & Power BI helper CSVs.")
    parser.add_argument("--specs", default=str(PROJECT_ROOT / "config" / "dwsim_specs.json"))
    parser.add_argument("--backtest", default=str(PROJECT_ROOT / "outputs" / "backtest_usgc_real_prices.csv"))
    parser.add_argument("--daily-pnl", default=str(PROJECT_ROOT / "outputs" / "risk_daily_pnl.csv"))
    parser.add_argument("--risk-summary", default=str(PROJECT_ROOT / "outputs" / "risk_summary_table.csv"))
    parser.add_argument("--stress", default=str(PROJECT_ROOT / "outputs" / "stress_scenarios.csv"))
    parser.add_argument("--fixed-ratio", type=float, default=0.30)
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "outputs"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    blotter_dir = out_dir / "excel_blotter"
    blotter_dir.mkdir(parents=True, exist_ok=True)

    specs = json.loads(Path(args.specs).read_text(encoding="utf-8"))
    bt = pd.read_csv(args.backtest)
    dyn = bt[bt["mode"] == "dynamic_lagged"].copy()
    daily_df = pd.read_csv(args.daily_pnl, parse_dates=["trade_date"])
    risk_df = pd.read_csv(args.risk_summary)
    stress_df = pd.read_csv(args.stress)

    # Export Power BI rolling VaR & histogram CSVs
    build_powerbi_exports(daily_df, out_dir, window=60)

    # Recompute exact mean anchor + Summer/Winter LP vertices to match stress_tests.py
    base_wti = float(dyn["wti_bbl"].mean())
    base_rbob = float(dyn["rbob_bbl"].mean())
    summer_rvp = float(dyn["target_rvp_max"].min())
    winter_rvp = float(dyn["target_rvp_max"].max())
    p_base = feedstock_prices_bbl(base_wti, base_rbob)

    sol_sum = solve_blend_lp(
        p_base, specs["ron_specs"], specs["rvp_index_1_25"], specs["inventories_bbl"],
        float(specs["batch_size_bbl"]), float(specs["target_ron_min"]), summer_rvp,
    )
    sol_win = solve_blend_lp(
        p_base, specs["ron_specs"], specs["rvp_index_1_25"], specs["inventories_bbl"],
        float(specs["batch_size_bbl"]), float(specs["target_ron_min"]), winter_rvp,
    )
    if not (sol_sum["is_feasible"] and sol_win["is_feasible"]):
        raise RuntimeError("Summer or winter anchor LP infeasible.")

    # Pull hedged 99% historical CVaR (full_non_roll) as default illustrative risk charge
    fixed_name = f"fixed_crack_{args.fixed_ratio:.2f}x"
    match = risk_df[
        (risk_df["sample"] == "full_non_roll")
        & (risk_df["alpha"] == 0.99)
        & (risk_df["strategy"] == fixed_name)
    ]
    default_risk_charge = float(match["hist_cvar"].iloc[0]) if not match.empty else 0.41

    # Styling palette
    navy_fill = PatternFill("solid", fgColor="1B365D")
    sub_fill = PatternFill("solid", fgColor="E9EFF7")
    input_fill = PatternFill("solid", fgColor="FFF8DC")
    total_fill = PatternFill("solid", fgColor="F2F4F8")
    white_bold = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    title_font = Font(name="Calibri", size=14, bold=True, color="FFFFFF")
    sec_font = Font(name="Calibri", size=11, bold=True, color="1B365D")
    blue_input = Font(name="Calibri", size=11, bold=True, color="0000FF")
    body_font = Font(name="Calibri", size=11, color="111111")
    note_font = Font(name="Calibri", size=10, italic=True, color="444444")
    thin = Side(style="thin", color="CBD5E1")
    box_border = Border(left=thin, right=thin, top=thin, bottom=thin)

    wb = Workbook()
    ws = wb.active
    ws.title = "Hedge_Blotter"
    ws.views.sheetView[0].showGridLines = True

    # Title banner
    ws.merge_cells("A1:G1")
    ws["A1"] = "Refinery Blending & Crack Hedge Blotter (Track 1A — USGC Proxy Book)"
    ws["A1"].fill = navy_fill
    ws["A1"].font = title_font
    ws["A1"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[1].height = 28

    ws.merge_cells("A2:G2")
    ws["A2"] = (
        "Blue cells = editable trader inputs | Black = live Excel formulas | "
        "All prices in $/bbl (yfinance futures & formulaic blendstock proxies)"
    )
    ws["A2"].fill = sub_fill
    ws["A2"].font = note_font
    ws["A2"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[2].height = 20

    # Section 1: Inputs (A4:C14)
    ws.merge_cells("A4:C4")
    ws["A4"] = "1. Market & Trade Inputs"
    ws["A4"].fill = sub_fill
    ws["A4"].font = sec_font
    for col, txt in [("A", "Parameter"), ("B", "Value"), ("C", "Notes / Units")]:
        c = ws[f"{col}5"]
        c.value, c.fill, c.font, c.border = txt, navy_fill, white_bold, box_border

    inputs = [
        ("Base WTI Crude (CL=F)", round(base_wti, 4), "$/bbl (sample mean anchor)", "$#,##0.00"),
        ("Base RBOB Gasoline (RB=F)", round(base_rbob, 4), "$/bbl (RB=F * 42)", "$#,##0.00"),
        ("Hedge Ratio (1:1 Crack)", args.fixed_ratio, "Dropdown or custom ratio (0–2)", "0.00\"x\""),
        ("WTI Shock", 0.0, "$/bbl (e.g. -15 crude sell-off)", "+$#,##0.00;-$#,##0.00;$0.00"),
        ("RBOB Shock", 0.0, "$/bbl (e.g. -8 crack crunch)", "+$#,##0.00;-$#,##0.00;$0.00"),
        ("Adverse USGC Basis Shock", 0.0, "$/bbl (negative = adverse local)", "+$#,##0.00;-$#,##0.00;$0.00"),
        ("Butane Price Shock", 0.0, "$/bbl added to 0.60*WTI proxy", "+$#,##0.00;-$#,##0.00;$0.00"),
        ("Margin Risk Charge (99% CVaR)", round(default_risk_charge, 4), "$/bbl (default: hedged 1-day CVaR)", "$#,##0.00"),
        ("Illustrative Swap Fee", 0.10, "$/bbl structuring charge", "$#,##0.00"),
    ]
    for offset, (label, val, note, fmt) in enumerate(inputs, start=6):
        ws[f"A{offset}"] = label
        ws[f"A{offset}"].font, ws[f"A{offset}"].border = body_font, box_border
        ws[f"B{offset}"] = val
        ws[f"B{offset}"].font, ws[f"B{offset}"].fill, ws[f"B{offset}"].border = blue_input, input_fill, box_border
        ws[f"B{offset}"].number_format = fmt
        ws[f"C{offset}"] = note
        ws[f"C{offset}"].font, ws[f"C{offset}"].border = note_font, box_border

    dv = DataValidation(
        type="list",
        formula1='"0.00,0.20,0.25,0.30,0.35,0.50,1.00"',
        allow_blank=False,
        errorStyle="information",
    )
    dv.promptTitle = "Hedge Ratio"
    dv.prompt = "Pick a preset 1:1 crack ratio or type any custom value."
    ws.add_data_validation(dv)
    dv.add(ws["B8"])

    # Section 2: Live Outputs (E4:G14)
    ws.merge_cells("E4:G4")
    ws["E4"] = "2. Live Margin & Hedge P&L ($/bbl)"
    ws["E4"].fill = sub_fill
    ws["E4"].font = sec_font
    for col, txt in [("E", "Metric"), ("F", f"Summer ({summer_rvp:.2f} PSI)"), ("G", f"Winter ({winter_rvp:.2f} PSI)")]:
        c = ws[f"{col}5"]
        c.value, c.fill, c.font, c.border = txt, navy_fill, white_bold, box_border

    live_rows = [
        ("Base 1:1 Crack", "=B7-B6", "=B7-B6", "$#,##0.00"),
        ("Shocked 1:1 Crack", "=(B7+B10)-(B6+B9)", "=(B7+B10)-(B6+B9)", "$#,##0.00"),
        ("Crack Move (dCrack)", "=F7-F6", "=G7-G6", "+$#,##0.00;-$#,##0.00;$0.00"),
        ("Base Gross Margin", "=B7-SUMPRODUCT($C$18:$C$21,D18:D21)", "=B7-SUMPRODUCT($C$18:$C$21,E18:E21)", "$#,##0.00"),
        ("Shocked Gross Margin", "=(B7+B10+B11)-SUMPRODUCT($F$18:$F$21,D18:D21)", "=(B7+B10+B11)-SUMPRODUCT($F$18:$F$21,E18:E21)", "$#,##0.00"),
        ("Unhedged dMargin", "=F10-F9", "=G10-G9", "+$#,##0.00;-$#,##0.00;$0.00"),
        ("Paper Crack Hedge P&L", "=-$B$8*F8", "=-$B$8*G8", "+$#,##0.00;-$#,##0.00;$0.00"),
        ("Hedged Net dMargin", "=F11+F12", "=G11+G12", "+$#,##0.00;-$#,##0.00;$0.00"),
        ("Indicative Min Swap Quote", "=F9-$B$13-$B$14", "=G9-$B$13-$B$14", "$#,##0.00"),
    ]
    for offset, (lbl, f_sum, f_win, fmt) in enumerate(live_rows, start=6):
        is_key = lbl in ("Unhedged dMargin", "Hedged Net dMargin", "Indicative Min Swap Quote")
        ws[f"E{offset}"] = lbl
        ws[f"E{offset}"].font = Font(name="Calibri", size=11, bold=is_key, color="111111")
        ws[f"E{offset}"].border = box_border
        if is_key:
            ws[f"E{offset}"].fill = total_fill
        for col, formula in [("F", f_sum), ("G", f_win)]:
            cell = ws[f"{col}{offset}"]
            cell.value = formula
            cell.number_format = fmt
            cell.border = box_border
            cell.font = Font(name="Calibri", size=11, bold=is_key, color="111111")
            if is_key:
                cell.fill = total_fill

    # Section 3: Fixed-Vertex Feedstock Proxy & LP Slate (A16:G22)
    ws.merge_cells("A16:G16")
    ws["A16"] = "3. Fixed-Vertex Feedstock Proxy & LP Slate (Small-Shock Sensitivity)"
    ws["A16"].fill = sub_fill
    ws["A16"].font = sec_font
    feed_headers = [
        "Component", "Proxy Formula", "Base $/bbl",
        "Summer Frac", "Winter Frac", "Shocked $/bbl", "Summer Cost Impact",
    ]
    for idx, txt in enumerate(feed_headers, start=1):
        c = ws.cell(row=17, column=idx, value=txt)
        c.fill, c.font, c.border = navy_fill, white_bold, box_border
        c.alignment = Alignment(horizontal="center")

    formulas_meta = [
        ("Straight-run Naphtha", "1.05 * WTI", "=B6*1.05", "=(B6+B9)*1.05"),
        ("Reformate", "1.08 * RBOB", "=B7*1.08", "=(B7+B10)*1.08"),
        ("Alkylate", "1.12 * RBOB", "=B7*1.12", "=(B7+B10)*1.12"),
        ("Butane", "0.60 * WTI + shock", "=B6*0.60", "=(B6+B9)*0.60+B12"),
    ]
    for i, (comp, desc, f_base, f_shock) in enumerate(formulas_meta):
        r = 18 + i
        ws[f"A{r}"] = comp
        ws[f"B{r}"] = desc
        ws[f"C{r}"] = f_base
        ws[f"D{r}"] = float(sol_sum["x"][i])
        ws[f"E{r}"] = float(sol_win["x"][i])
        ws[f"F{r}"] = f_shock
        ws[f"G{r}"] = f"=-D{r}*(F{r}-C{r})"
        for col, fmt in [("C", "$#,##0.00"), ("D", "0.00%"), ("E", "0.00%"), ("F", "$#,##0.00"), ("G", "+$#,##0.00;-$#,##0.00;$0.00")]:
            ws[f"{col}{r}"].number_format = fmt
        for col_i in range(1, 8):
            c = ws.cell(row=r, column=col_i)
            c.border = box_border
            c.font = note_font if col_i == 2 else body_font

    ws["A22"] = "Total / Mass Balance"
    ws["B22"] = "Weighted pool cost"
    ws["C22"] = "=SUMPRODUCT(C18:C21,D18:D21)"
    ws["D22"] = "=SUM(D18:D21)"
    ws["E22"] = "=SUM(E18:E21)"
    ws["F22"] = "=SUMPRODUCT(F18:F21,D18:D21)"
    ws["G22"] = "=SUM(G18:G21)"
    for col, fmt in [("C", "$#,##0.00"), ("D", "0.00%"), ("E", "0.00%"), ("F", "$#,##0.00"), ("G", "+$#,##0.00;-$#,##0.00;$0.00")]:
        ws[f"{col}22"].number_format = fmt
    for col_i in range(1, 8):
        c = ws.cell(row=22, column=col_i)
        c.fill, c.border = total_fill, box_border
        c.font = Font(name="Calibri", size=11, bold=True, color="111111")

    # Section 4: LP-Implied Exposure Check (A24:G29)
    ws.merge_cells("A24:G24")
    ws["A24"] = "4. LP-Implied Exposure Check (Why 1.00x Over-Hedges)"
    ws["A24"].fill = sub_fill
    ws["A24"].font = sec_font
    for idx, txt in enumerate(["Metric", "Summer", "Winter", "Desk Interpretation"], start=1):
        c = ws.cell(row=25, column=idx, value=txt)
        c.fill, c.font, c.border = navy_fill, white_bold, box_border
    ws.merge_cells("D25:G25")

    delta_rows = [
        ("Effective RBOB Delta", "=1-(1.08*D19+1.12*D20)", "=1-(1.08*E19+1.12*E20)", "Net RBOB sensitivity per bbl pool (offset by RBOB-linked feeds)"),
        ("Effective WTI Delta", "=1.05*D18+0.60*D21", "=1.05*E18+0.60*E21", "Short WTI sensitivity from Naphtha + Butane"),
        ("Net Flat-Price Residual (RBOB - WTI)", "=B26-B27", "=C26-C27", "Negative = slight gain when crude & RBOB drop together"),
    ]
    for offset, (lbl, f_s, f_w, note) in enumerate(delta_rows, start=26):
        ws[f"A{offset}"], ws[f"B{offset}"], ws[f"C{offset}"], ws[f"D{offset}"] = lbl, f_s, f_w, note
        ws.merge_cells(f"D{offset}:G{offset}")
        ws[f"B{offset}"].number_format = "+0.000;-0.000;0.000"
        ws[f"C{offset}"].number_format = "+0.000;-0.000;0.000"
        ws[f"A{offset}"].font, ws[f"B{offset}"].font, ws[f"C{offset}"].font, ws[f"D{offset}"].font = body_font, body_font, body_font, note_font
        for col_i in range(1, 8):
            ws.cell(row=offset, column=col_i).border = box_border

    ws.merge_cells("A29:G29")
    ws["A29"] = "Note: Fixed-vertex sensitivities hold for small shocks; extreme RVP/butane shocks may shift the LP optimum (see Stress_Scenarios tab)."
    ws["A29"].font = note_font

    # Compact chart data table (A31:C33) + Clustered Bar Chart
    ws["A31"], ws["B31"], ws["C31"] = "Season", "Unhedged dMargin", "Hedged Net dMargin"
    for col in ("A", "B", "C"):
        ws[f"{col}31"].fill, ws[f"{col}31"].font, ws[f"{col}31"].border = navy_fill, white_bold, box_border
    ws["A32"], ws["B32"], ws["C32"] = "Summer", "=F11", "=F13"
    ws["A33"], ws["B33"], ws["C33"] = "Winter", "=G11", "=G13"
    for r in (32, 33):
        ws[f"B{r}"].number_format = "+$#,##0.00;-$#,##0.00;$0.00"
        ws[f"C{r}"].number_format = "+$#,##0.00;-$#,##0.00;$0.00"
        for col in ("A", "B", "C"):
            ws[f"{col}{r}"].border = box_border

    chart = BarChart()
    chart.type = "col"
    chart.title = "Live Shock P&L: Unhedged vs. Hedged ($/bbl)"
    chart.y_axis.title = "Δ Margin ($/bbl)"
    data_ref = Reference(ws, min_col=2, max_col=3, min_row=31, max_row=33)
    cats_ref = Reference(ws, min_col=1, min_row=32, max_row=33)
    chart.add_data(data_ref, titles_from_data=True)
    chart.set_categories(cats_ref)
    chart.width = 16
    chart.height = 8
    ws.add_chart(chart, "D31")

    widths = {"A": 34, "B": 18, "C": 30, "D": 15, "E": 28, "F": 19, "G": 20}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w

    # Supporting data tabs
    ws_risk = wb.create_sheet("Risk_Summary")
    _write_df_sheet(ws_risk, risk_df, navy_fill, white_bold)

    ws_stress = wb.create_sheet("Stress_Scenarios")
    _write_df_sheet(ws_stress, stress_df, navy_fill, white_bold)

    ws_daily = wb.create_sheet("Daily_PnL_Data")
    daily_export = daily_df.copy()
    daily_export["trade_date"] = pd.to_datetime(daily_export["trade_date"]).dt.strftime("%Y-%m-%d")
    _write_df_sheet(ws_daily, daily_export, navy_fill, white_bold)

    blotter_path = blotter_dir / "refinery_hedge_blotter.xlsx"
    wb.save(blotter_path)
    print(f"Saved interactive Excel hedge blotter to {blotter_path}")


if __name__ == "__main__":
    main()