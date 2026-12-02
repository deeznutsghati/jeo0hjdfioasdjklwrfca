"""Paper trading results.   Usage:  py paper_report.py
Also saves everything to data\\exports\\*.csv so you can open it in Excel."""
import pandas as pd

import config
from bot.data_layer import connect
from bot.risk import RiskManager

pd.set_option("display.width", 170)
ET = "America/New_York"


def when(ts):
    return pd.to_datetime(ts, unit="s", utc=True).dt.tz_convert(ET).dt.strftime("%a %b %d %I:%M %p")


def main():
    with connect() as conn:
        orders = pd.read_sql_query("SELECT * FROM paper_orders ORDER BY id", conn)
        checks = pd.read_sql_query("SELECT * FROM checks WHERE mode = 'paper' ORDER BY id", conn)
        decisions = pd.read_sql_query("SELECT d.* FROM decisions d JOIN checks c ON c.id = d.check_id "
                                      "WHERE c.mode = 'paper' ORDER BY d.rowid", conn)
        books = pd.read_sql_query("SELECT b.* FROM book_snapshots b JOIN checks c ON c.id = b.check_id "
                                  "WHERE c.mode = 'paper' ORDER BY b.rowid", conn)
        log = pd.read_sql_query("SELECT * FROM bot_log ORDER BY rowid DESC LIMIT 15", conn)
        balance = RiskManager(conn).balance()

    print(f"\nPaper balance: ${balance:.2f}  (started at ${config.BANKROLL:.2f})")
    if not checks.empty:
        last = checks.iloc[-1]
        print(f"Checks run: {len(checks)}   last: {when(pd.Series([last.ts])).iloc[0]} ET -> {last.outcome}")
        print("Check outcomes: " + ", ".join(f"{k} {v}" for k, v in checks.outcome.value_counts().items()))
        if last.get("fee_source"):
            print(f"Fees used: {last.fee_source}")
        print(f"Fill rule: {last.get('fill_model') or config.FILL_MODEL} "
              "(conservative = a trade must print through our price)")
        bad = checks[checks.get("api_failures", 0).fillna(0) > 0] if "api_failures" in checks else checks.iloc[0:0]
        if len(bad):
            print(f"Checks with failed Kalshi/FRED calls: {len(bad)} (latest: {str(bad.iloc[-1].error)[:200]})")

    if orders.empty:
        print("\nNo paper orders yet.")
    else:
        orders["week"] = orders.week_key.fillna(orders.event_ticker)
        filled = orders[orders.status == "filled"].copy()
        filled["cost"] = filled.price * filled.contracts + filled.fee_total.fillna(filled.fee * filled.contracts)
        print("\n=== By week ===")
        for wk, g in orders.groupby("week", sort=False):
            f = filled[filled.week == wk]
            settled = f[f.pnl.notna()]
            print(f"{wk}: {len(g)} orders ({(g.kind == 'post').sum()} posted, {(g.kind == 'take').sum()} taken), "
                  f"{len(f)} filled, ${f.cost.sum():.2f} spent, profit ${settled.pnl.sum():+.2f} "
                  f"({len(settled)} settled, {len(f) - len(settled)} waiting)")
        if not filled.empty:
            print("\n=== Filled trades ===")
            show = filled[["week", "strike", "side", "kind", "contracts", "price", "fee_total", "p_model", "result", "pnl"]]
            print(show.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    if not decisions.empty:
        print("\n=== Why strikes were skipped (all checks) ===")
        sk = decisions[decisions.action == "skip"].reason.value_counts().head(8)
        for r, n in sk.items():
            print(f"  {n:>5}  {r}")

    if not log.empty:
        print("\n=== Last bot messages ===")
        for r in log.iloc[::-1].itertuples():
            print(f"{pd.Timestamp(r.ts).tz_convert(ET):%a %b %d %I:%M %p}  {r.message}")

    out = config.DATA_DIR / "exports"
    out.mkdir(parents=True, exist_ok=True)
    for name, df in (("orders", orders), ("checks", checks), ("decisions", decisions), ("order_books", books)):
        if "ts" in df.columns and len(df):
            df = df.assign(time_et=when(df.ts))
        df.to_csv(out / f"{name}.csv", index=False)
    print(f"\nFull detail saved to {out} (orders, checks, decisions, order_books .csv) for Excel.")


if __name__ == "__main__":
    main()
