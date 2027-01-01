import argparse
import datetime as dt
import sqlite3
from pathlib import Path

import pandas as pd
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _fetch_close(ticker: str, start_date: str) -> pd.Series:
    hist = yf.Ticker(ticker).history(start=start_date, auto_adjust=False)
    if hist.empty:
        raise RuntimeError(f"No data returned by yfinance for {ticker} from {start_date}")
    s = pd.to_numeric(hist["Close"], errors="coerce").dropna()
    idx = pd.to_datetime(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    s.index = idx.normalize()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def _heuristic_roll_flags(dates: pd.DatetimeIndex, include_ulsd: bool) -> tuple[pd.Series, pd.Series]:
    """
    Calendar proxy for NYMEX front-month roll windows when exact contract-switch dates
    are unavailable from yfinance. Override with --roll-dates-csv when using Bloomberg/CME.
    - CL=F: typically terminates ~3 business days prior to the 25th; flag 3rd-4th bday prior to 25th.
    - RB=F / HO=F: typically terminates last business day of prior month; flag last business day.
    """
    ym_pairs = sorted({(d.year, d.month) for d in dates})
    date_set = set(dates)
    roll_map: dict[pd.Timestamp, list[str]] = {}

    for yr, mo in ym_pairs:
        # Approximate CL=F front-month roll day (4th bday ending on/before 25th, stepped back for weekends)
        d25 = pd.Timestamp(year=yr, month=mo, day=25)
        if d25.weekday() >= 5:
            d25 = d25 - pd.tseries.offsets.BDay(1)
        cl_candidates = pd.bdate_range(end=d25, periods=5)
        for ts in [cl_candidates[0], cl_candidates[1]]:
            if ts in date_set:
                roll_map.setdefault(ts, []).append("CL_heuristic")

        # Approximate RB=F (and HO=F) roll: yfinance often switches on the 1st trading day
        # of the new month (after last-bday expiry); flag month-start (and optionally month-end).
        month_dates = [d for d in dates if d.year == yr and d.month == mo]
        if month_dates:
            rb_label = "RB_HO_heuristic" if include_ulsd else "RB_heuristic"
            roll_map.setdefault(month_dates[0], []).append(f"{rb_label}_mstart")
            roll_map.setdefault(month_dates[-1], []).append(f"{rb_label}_mend")  # drop if Step 1 shows month-end is clean

    flags = pd.Series([1 if d in roll_map else 0 for d in dates], index=dates, dtype=int)
    reasons = pd.Series([";".join(roll_map.get(d, [])) for d in dates], index=dates, dtype=str)
    return flags, reasons


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch and normalize energy futures prices to $/bbl.")
    parser.add_argument("--years", type=int, default=2, help="Calendar years back (Jan 1 anchor).")
    parser.add_argument("--start", default=None, help="Explicit YYYY-MM-DD override.")
    parser.add_argument("--include-ulsd", action="store_true", help="Also pull HO=F (*42) for optional 3:2:1.")
    parser.add_argument("--roll-dates-csv", default=None, help="Optional CSV with column 'trade_date' of exact rolls.")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "data" / "normalized_prices.csv"))
    parser.add_argument("--sqlite", default=None, help="Optional path to SQLite db (e.g. db/market_data.db).")
    args = parser.parse_args()
    
    start_date = args.start if args.start else (f"{dt.date.today().year - args.years}-01-01" if args.years else f"{dt.date.today().year - 2}-01-01")
    print(f"Fetching CL=F and RB=F{' and HO=F' if args.include_ulsd else ''} from {start_date}...")

    series = {
        "wti_bbl": _fetch_close("CL=F", start_date),
        "rbob_bbl": _fetch_close("RB=F", start_date) * 42.0,  # $/gal -> $/bbl
    }
    if args.include_ulsd:
        series["ulsd_bbl"] = _fetch_close("HO=F", start_date) * 42.0  # $/gal -> $/bbl

    raw_union = pd.DataFrame(series).sort_index()
    n_union = len(raw_union)
    df = raw_union.dropna().copy()  # Inner join on valid aligned trading days (no fake zero returns)
    n_dropped = n_union - len(df)

    # Derived spread checks
    df["crack_1_1_bbl"] = df["rbob_bbl"] - df["wti_bbl"]
    if args.include_ulsd:
        df["crack_3_2_1_bbl"] = (2.0 * df["rbob_bbl"] + df["ulsd_bbl"] - 3.0 * df["wti_bbl"]) / 3.0
    else:
        df["ulsd_bbl"] = pd.NA
        df["crack_3_2_1_bbl"] = pd.NA

    if args.roll_dates_csv:
        exact_rolls = set(pd.to_datetime(pd.read_csv(args.roll_dates_csv)["trade_date"]).dt.normalize())
        df["is_roll_day"] = df.index.isin(exact_rolls).astype(int)
        df["roll_reason"] = ["exact_csv" if x == 1 else "" for x in df["is_roll_day"]]
        roll_source = "exact_csv"
    else:
        flags, reasons = _heuristic_roll_flags(df.index, include_ulsd=args.include_ulsd)
        df["is_roll_day"] = flags
        df["roll_reason"] = reasons
        roll_source = "heuristic_calendar"

    df["roll_flag_source"] = roll_source

    # Diagnostic only (never auto-masked): highlight extreme 1-day crack moves for manual roll inspection
    d_crack = df["crack_1_1_bbl"].diff()
    non_roll_std = d_crack[df["is_roll_day"] == 0].std(ddof=1)
    jump_warn = df[(d_crack.abs() > 4.0 * non_roll_std) & (df["is_roll_day"] == 0)]

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_out = df.reset_index().rename(columns={"index": "trade_date", "Date": "trade_date"})
    df_out["trade_date"] = pd.to_datetime(df_out["trade_date"]).dt.strftime("%Y-%m-%d")
    df_out.to_csv(out_path, index=False)

    print(f"Saved {len(df_out)} aligned trading days to {out_path}")
    print(f"  Date range: {df_out['trade_date'].iloc[0]} -> {df_out['trade_date'].iloc[-1]}")
    print(f"  Dropped misaligned holiday/NaN rows: {n_dropped}")
    print(f"  Flagged roll days ({roll_source}): {int(df_out['is_roll_day'].sum())}")
    if not jump_warn.empty:
        print(f"  [REVIEW] {len(jump_warn)} non-roll days had |d_crack| > 4 sigma ({4 * non_roll_std:.2f} $/bbl):")
        for dt_idx, val in d_crack.loc[jump_warn.index].items():
            print(f"    {dt_idx.strftime('%Y-%m-%d')}: d_crack = {val:+.2f} $/bbl")

    if args.sqlite:
        db_path = Path(args.sqlite).resolve()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS daily_prices (
                    trade_date TEXT PRIMARY KEY,
                    wti_bbl REAL NOT NULL,
                    rbob_bbl REAL NOT NULL,
                    ulsd_bbl REAL,
                    butane_bbl REAL,
                    rbob_basis_bbl REAL DEFAULT 0.0,
                    is_roll_day INTEGER DEFAULT 0
                )
            """)
            to_sql = df_out[["trade_date", "wti_bbl", "rbob_bbl", "ulsd_bbl", "is_roll_day"]].copy()
            to_sql["butane_bbl"] = pd.NA
            to_sql["rbob_basis_bbl"] = 0.0
            to_sql.to_sql("daily_prices", conn, if_exists="replace", index=False)
        print(f"Also wrote daily_prices table to {db_path}")


if __name__ == "__main__":
    main()