"""Week-by-week trading backtest on Kalshi's real price history, using the paper bot's own code.

Usage:
    py run_trading_backtest.py --no-update --weeks 8     quick benchmark: the most recent 8 weekly markets
    py run_trading_backtest.py --no-update               full history
Options:
    --weeks N        only the most recent N weekly markets
    --from YYYY-MM-DD  only weekly markets closing on or after this date
    --offline        don't contact Kalshi: use the market list and prices already saved
    --no-update      don't download new FRED data first

Price history already downloaded is reused; only markets not seen before are downloaded.
Each week's result prints as soon as it finishes, and each replay's summary prints right after it.
Results are saved to data\\backtest_*.csv for Excel.
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

import config
from bot import sim
from bot.data_layer import connect, load_series, update_all
from bot.kalshi_client import KalshiClient
from bot.market_compare import download_history, select_for_backtest, settled_weekly_markets
from bot.strategy import fees_from_series

pd.set_option("display.width", 170)
pd.set_option("display.max_rows", 200)


def money(x):
    return f"${x:+.2f}"


def summarize_run(name, conn, markets, candles) -> pd.DataFrame:
    w = sim.weekly_results(conn, markets)
    print(f"\n================ {name} ================")
    if w.empty:
        print("No weeks simulated.")
        return w
    traded = w[w.filled > 0]
    lo, hi = sim.bootstrap_mean(w.profit.to_numpy())
    half = len(w) // 2
    print(f"Weeks in history: {len(w)}   weeks with fills: {len(traded)}   "
          f"up weeks: {(w.profit > 0).sum()}   down weeks: {(w.profit < 0).sum()}")
    print("Week status: " + ", ".join(f"{k}: {v}" for k, v in w.status.value_counts().items()))
    print(f"Total profit: {money(w.profit.sum())} on ${w.cost.sum():.2f} spent   "
          f"ending balance ${config.BANKROLL + w.profit.sum():.2f} (start ${config.BANKROLL:.2f})")
    print(f"Average per week: {money(w.profit.mean())}   90% range (resampling weeks): {money(lo)} to {money(hi)}"
          f"   {'<-- includes zero: edge NOT established' if lo <= 0 <= hi else ''}")
    print(f"Worst week: {money(w.profit.min())}   best week: {money(w.profit.max())}   "
          f"lowest balance: ${w.balance.min():.2f}")
    print(f"First half of weeks: {money(w.profit.iloc[:half].sum())}   second half: {money(w.profit.iloc[half:].sum())}")
    print("If every fill had cost more (slippage/fees worse than modeled):   "
          + "   ".join(f"{x}c worse: {money(w[f'profit_if_{x}c_worse'].sum())}" for x in (1, 2, 3)))
    fb = sim.fill_breakdown(conn)
    if not fb.empty:
        print("\nOrders by type and day placed:")
        print(fb.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    fc = sim.fill_calibration(conn)
    if not fc.empty:
        print("\nFilled trades: model's chance for the side bought vs. how often it won")
        print("(if 'actually_won' is well below 'model_said', the bot is trading where the model is wrong)")
        print(fc.to_string(float_format=lambda x: f"{x:.2f}"))
    cv = sim.coverage(conn, candles)
    if cv.get("strike_checks"):
        print(f"\nPrice coverage: {cv['strike_checks']} strike-checks, {cv['with_prices']} had prices, "
              f"{cv['not_downloaded']} not downloaded (should be 0), "
              f"{cv['downloaded_but_no_recent_quote']} had no quote in the last {config.MAX_QUOTE_AGE_MINUTES} min")
        if cv["not_downloaded"]:
            print("  MISSING history for: " + ", ".join(cv["strikes_not_downloaded"]) + "  <-- results are incomplete")
    oc = sim.outcome_counts(conn)
    print("\nWhat the checks concluded (counts):")
    print(oc.to_string(index=False))
    return w


def save_market_list(conn, raw):
    conn.execute("CREATE TABLE IF NOT EXISTS kalshi_market_list (ticker TEXT PRIMARY KEY, series TEXT, json TEXT)")
    conn.executemany("INSERT OR REPLACE INTO kalshi_market_list VALUES (?, ?, ?)",
                     [(m["ticker"], m.get("_series"), json.dumps(m)) for m in raw])
    conn.commit()


def load_market_list(conn):
    conn.execute("CREATE TABLE IF NOT EXISTS kalshi_market_list (ticker TEXT PRIMARY KEY, series TEXT, json TEXT)")
    return [json.loads(j) for (j,) in conn.execute("SELECT json FROM kalshi_market_list")]


def print_week(info):
    if info["status"].startswith("skipped"):
        print(f"  week {info['n']:>3}/{info['of']}  {info['week']}  skipped: model not eligible yet  [{info['seconds']:.1f}s]")
    else:
        print(f"  week {info['n']:>3}/{info['of']}  {info['week']}  {info['orders']:>3} orders, {info['filled']:>3} filled, "
              f"profit {money(info['profit']):>8}, balance ${info['balance']:.2f}  [{info['seconds']:.1f}s]")


def main():
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--no-update", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--weeks", type=int, default=None)
    ap.add_argument("--from", dest="start", default=None)
    args = ap.parse_args(sys.argv[1:])
    t_start = time.time()
    client = None if args.offline else KalshiClient()

    with connect() as conn:
        if not args.no_update and not args.offline:
            print("Updating data from FRED...")
            update_all(conn)
        pmms = load_series(conn, config.PMMS_SERIES)
        daily = load_series(conn, config.DAILY_MORTGAGE_SERIES)
        t10 = load_series(conn, config.TREASURY_10Y_SERIES)

        raw = []
        if not args.offline:
            for series in config.KALSHI_SERIES:
                try:
                    found = client.all_markets(series)
                    print(f"Kalshi series {series}: {len(found)} markets")
                    raw += found
                except Exception as exc:
                    print(f"Kalshi series {series}: could not load ({exc})")
            if raw:
                save_market_list(conn, raw)
        if not raw:
            raw = load_market_list(conn)
            print(f"Using the saved market list ({len(raw)} markets).")
        markets = select_for_backtest(settled_weekly_markets(raw), pmms)
        if args.start:
            markets = [m for m in markets if m["close_time"] >= pd.Timestamp(args.start, tz="America/New_York")]
        all_weeks = sorted({m["close_time"] for m in markets})
        if args.weeks:
            keep = set(all_weeks[-args.weeks:])
            markets = [m for m in markets if m["close_time"] in keep]
        if not markets:
            print("No settled weekly markets found. Send Claude a screenshot of this window.")
            return
        weeks_here = len({m["event_ticker"] for m in markets})
        print(f"Strikes to replay: {len(markets)} in {weeks_here} weekly markets "
              f"(every strike within {config.SIM_CANDLE_BAND * 100:.0f} bp of the prior week's print)"
              + (f"  [benchmark: most recent {args.weeks} of {len(all_weeks)} weeks]" if args.weeks else ""))

        saved = {t for (t,) in conn.execute("SELECT ticker FROM kalshi_candles2_fetched")}
        have = sum(m["ticker"] in saved for m in markets)
        print(f"Price history: {have} markets already saved, {len(markets) - have} to download.")
        t0 = time.time()
        if args.offline:
            from bot.market_compare import get_candles
            markets = [m for m in markets if m["ticker"] in saved]
            candles = {m["ticker"]: get_candles(conn, None, m, 0, 0) for m in markets}
        else:
            candles = download_history(conn, client, markets, progress=(len(markets) - have) > 0)
        print(f"Prices ready in {time.time() - t0:.1f}s.")

    sc = sim.settlement_check(markets, pmms)
    print(f"Settlement check: {sc['agree']} of {sc['total']} past markets settled exactly as Freddie Mac's "
          f"published rate says" + ("" if sc["agree"] == sc["total"] else
                                    f"  <-- MISMATCHES, tell Claude: {', '.join(sc['mismatches'])}"))

    fee_info = {}
    for series in config.KALSHI_SERIES:
        if args.offline:
            break
        try:
            fee_info[series] = client.series(series)
        except Exception as exc:
            print(f"Could not read fee info for {series} ({exc}); using the conservative fallback fees.")
    for series in config.KALSHI_SERIES:
        print(f"Fees for {series}: {fees_from_series(fee_info.get(series)).source}")
    print("(Assumes today's fee type applied for the whole history.)")

    cache: dict = {}
    replays = [
        ("rules", "1) ALL RULES, CONSERVATIVE FILLS: what would have happened to $100", {}),
        ("nopause", "2) NO PAUSE, CONSERVATIVE FILLS: the edge over every week", {"honor_pause": False}),
        ("optimistic", "3) NO PAUSE, OPTIMISTIC FILLS: if quote moves had filled us too",
         {"honor_pause": False, "fill_model": "optimistic"}),
        ("baseline", "4) BASELINE, ONLY PAY THE ASK, NO PAUSE", {"allow_post": False, "honor_pause": False}),
    ]
    results, timings = {}, {}
    for i, (name, title, kw) in enumerate(replays, 1):
        print(f"\nReplay {i} of 4: {title.split(': ', 1)[0][3:].lower()}...")
        t0 = time.time()
        c = sim.run_simulation(markets, candles, pmms, daily, t10, estimate_cache=cache, fee_info=fee_info,
                               on_week=print_week, **kw)
        timings[name] = time.time() - t0
        print(f"  replay {i} took {timings[name]:.1f}s ({timings[name] / weeks_here:.2f}s per week)")
        results[name] = c
        summarize_run(title, c, markets, candles)
        pd.read_sql_query("SELECT * FROM paper_orders", c).to_csv(config.DATA_DIR / f"backtest_{name}_orders.csv", index=False)
        sim.weekly_results(c, markets).to_csv(config.DATA_DIR / f"backtest_{name}_weeks.csv", index=False)
        if name == "nopause":
            pd.read_sql_query("SELECT * FROM decisions", c).to_csv(config.DATA_DIR / "backtest_nopause_decisions.csv",
                                                                   index=False)

    pc = sim.probability_check(results["nopause"], markets)
    if not pc.empty:
        print("\n================ Model vs. market odds (9 AM ET checks) ================")
        print("Brier score: lower is better. days_before_close 0 = the day the market closes.")
        print(pc.to_string(float_format=lambda x: f"{x:.4f}"))

    print("\n================ What this backtest can and can't tell you ================")
    print("Point-in-time: each decision only saw rate data public at that moment (assumed publication")
    print("  times in config.py), quotes from that hour, and markets open at that moment.")
    print("ASSUMED, not verifiable from history: conservative = a posted order fills only if a later full hour")
    print("  had a TRADE strictly through our price; optimistic = a quote move through our price also counts.")
    print(f"  Both assume a full fill and ignore our place in line. Taken orders fill for up to {config.SIM_ASSUMED_DEPTH}")
    print("  contracts at the quote. Today's Kalshi fee type is assumed for all past weeks. Checks happen hourly.")
    print("  FRED values are today's (not first prints).")
    print("Only real orders can show true fills, queue position, and fees.")
    print(f"\nDetails saved to {config.DATA_DIR}\\backtest_*.csv")
    total = time.time() - t_start
    print(f"\nTIMING (measured on this computer): {weeks_here} weeks x 4 replays in {total:.0f}s total. "
          + ", ".join(f"{k} {v:.0f}s" for k, v in timings.items()) + ".")
    if args.weeks:
        print(f"This was a benchmark of the most recent {weeks_here} weeks. The full history has {len(all_weeks)} "
              f"weekly markets; older weeks before the model is eligible are skipped quickly.")


if __name__ == "__main__":
    main()
