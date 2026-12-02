"""Backtest the estimate against past Freddie Mac prints.

Usage:
    py run_backtest.py              (updates data first)
    py run_backtest.py --no-update  (uses data already saved)
"""
import sys

import pandas as pd

import config
from bot.backtest import RUNS, calibration, run_all, summarize
from bot.data_layer import connect, load_series, update_all

pd.set_option("display.width", 160)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")


def show(table: pd.DataFrame) -> str:
    t = table.copy()
    for c in ["within 3bp", "within 5bp", "exact"]:
        t[c] = (t[c] * 100).map(lambda v: f"{v:.0f}%")
    t["weeks"] = t["weeks"].astype(int)
    return t.to_string()


def main():
    with connect() as conn:
        if "--no-update" not in sys.argv:
            print("Updating data from FRED...")
            update_all(conn)
        pmms = load_series(conn, config.PMMS_SERIES)
        daily = load_series(conn, config.DAILY_MORTGAGE_SERIES)
        t10 = load_series(conn, config.TREASURY_10Y_SERIES)

    if pmms.empty or daily.empty or t10.empty:
        print("Missing data. Run: py update_data.py")
        return

    results = run_all(pmms, daily, t10)
    for label, preds in results.items():
        if preds.empty:
            print(f"\n{label}: not enough data")
            continue
        print(f"\n=== {label} ===   weeks {preds.release.min():%Y-%m-%d} to {preds.release.max():%Y-%m-%d}")
        print(show(summarize(preds)))

    # Bias fix and probability check for the trading model, Wednesday run (main trading window).
    wed = results[list(RUNS)[1]]
    one = wed[wed.model == config.MODEL_NAME]
    if one.empty:
        return
    raw, adj, pit = summarize(one).iloc[0], summarize(one, adjusted=True).iloc[0], summarize(one, adjusted="pit").iloc[0]
    b_raw, _ = calibration(one)
    b_adj, _ = calibration(one, adjusted=True)
    b_pit, rel = calibration(one, adjusted="pit")
    b_naive, _ = calibration(wed[wed.model == "naive (last week)"])

    print(f"\n=== Bias fix test: '{config.MODEL_NAME}', Wednesday run ===")
    print(f"                          bias (bp)   RMSE (bp)   Brier")
    print(f"  never use the fix        {raw['bias (bp)']:+6.2f}      {raw['RMSE (bp)']:6.2f}    {b_raw:.4f}")
    print(f"  always use the fix       {adj['bias (bp)']:+6.2f}      {adj['RMSE (bp)']:6.2f}    {b_adj:.4f}")
    print(f"  decide week by week *    {pit['bias (bp)']:+6.2f}      {pit['RMSE (bp)']:6.2f}    {b_pit:.4f}")
    print(f"  (naive model Brier: {b_naive:.4f})")
    print("  * what the bot does: each week it turns the fix on only if the fix scored better")
    print("    in EARLIER weeks. No future results are used. This is the honest number.")
    print(f"  Weeks with the fix on: {int(one.fix_pit.sum())} of {len(one)}")

    print("\n=== Probability check (week-by-week choice, what the bot actually uses) ===")
    print("When the model says X%, how often did 'Above strike' actually happen?")
    print(rel.to_string(float_format=lambda x: f"{x:.2f}"))

    out = pd.concat(results.values(), ignore_index=True)
    path = config.DATA_DIR / "backtest_predictions.csv"
    out.to_csv(path, index=False)
    print(f"\nAll predictions saved to {path}")


if __name__ == "__main__":
    main()
