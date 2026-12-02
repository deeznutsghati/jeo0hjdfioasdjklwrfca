"""Read-only check of one day's paper checks: which FRED downloads failed, which rate data each
check used, whether every input existed when the check ran, and whether a failed or late 10-year
Treasury (DGS10) download could have changed the estimate. Changes nothing.

Usage (in the bot folder; safe while the bot is running):
    py fred_check.py               today (Eastern time)
    py fred_check.py 2026-12-01    a given day

How it works
  Every rate value in the database carries the clock time the bot (or any script that downloads
  FRED data) first saved it, and later corrections are logged with their time. So the data as it
  stood at any moment can be rebuilt. For each check, the bot's own estimate (bot/estimate.py,
  unchanged) is rerun on rebuilt data and compared with what the check recorded: the estimate, its
  typical miss, the daily-rate date it ran through, last week's print and the release date.

  1. STRICT: only data saved BEFORE the check started. A match proves every input existed before
     the check began, so before any order it placed.
  2. If that doesn't match: data saved from the check's start up to the next check (at most 10
     minutes). A match there means the check used data downloaded while it was running. That is
     allowed: inside a check the bot downloads first, then estimates, then places orders.

What it can't prove (limits)
  - The bot stamps every order, decision and log line with the check's START time; real clock
    times are recorded only when rate data is saved, and the end of a check isn't recorded. So for
    data downloaded during a check, "download, then estimate, then orders" comes from the order of
    the bot's code (bot/runner.py), not from a timestamp. The report shows how many seconds after
    the start each such value was saved and whether that check's own download of that series worked.
  - Other scripts that download FRED data (update_data, run_trading_backtest, run_backtest,
    nowcast) write to the same database. Data they saved during a check can't be told apart from
    the check's own download by time alone; those cases are marked UNCLEAR, not OK.
  - Which DGS10 values a check used isn't recorded by the bot (the daily rate and weekly print
    are). The DGS10 column below is what the database held at the time.
"""
from __future__ import annotations

import sqlite3
import sys
import warnings
from pathlib import Path

import pandas as pd

import config
from bot.estimate import current_estimate

ET = "America/New_York"
SERIES = [config.PMMS_SERIES, config.DAILY_MORTGAGE_SERIES, config.TREASURY_10Y_SERIES]
WINDOW_S = 600            # look at most this far past a check's start
OWN_DOWNLOAD_S = 300      # data saved this soon after the start, by a series this check downloaded


def snapshot(db_path: Path) -> sqlite3.Connection:
    """Read-only, consistent copy in memory (SQLite's online backup; fine while the bot writes)."""
    src = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
    mem = sqlite3.connect(":memory:")
    try:
        src.backup(mem)
    finally:
        src.close()
    return mem


def as_of(obs: pd.DataFrame, revs: pd.DataFrame, series_id: str, before: pd.Timestamp | None) -> pd.Series:
    """One series as it stood just before `before` (None = everything in the database now)."""
    o = obs[obs.series_id == series_id]
    if before is not None:
        o = o[o.first_seen < before].copy()
        r = revs[(revs.series_id == series_id) & (revs.changed_at >= before)].sort_values("changed_at")
        first_change = r.drop_duplicates("obs_date").set_index("obs_date").old_value
        o["value"] = [first_change.get(d, v) for d, v in zip(o.obs_date, o.value)]
    o = o.dropna(subset=["value"]).sort_values("obs_date")
    return pd.Series(o.value.to_numpy(dtype=float), index=pd.to_datetime(o.obs_date), name=series_id)


def _estimate(pm, ob, t10):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return current_estimate(pm, ob, t10)


def _matches(e: dict, r) -> bool:
    """Same estimate, typical miss, daily-rate date, last print and release as the check recorded."""
    return (abs(e["estimate"] - r.estimate) < 1e-9 and abs(e["sigma"] - r.sigma) < 1e-9
            and e["data_through"].date().isoformat() == r.data_through
            and abs(e["last_pmms"] - r.last_pmms) < 1e-9
            and e["release"].date().isoformat() == r.release_date)


def check_one(r, next_ts, obs, revs, full_t10) -> dict:
    start = pd.Timestamp(int(r.ts), unit="s", tz="UTC")
    end = pd.Timestamp(min(int(next_ts) if next_ts is not None else int(r.ts) + WINDOW_S, int(r.ts) + WINDOW_S),
                       unit="s", tz="UTC")
    failed = {p.split(":")[0].replace("FRED ", "").strip() for p in str(r.error or "").split("; ") if p.startswith("FRED")}
    if "update" in failed:                 # the whole download step failed ("FRED update: ...")
        failed = (failed - {"update"}) | set(SERIES)
    new = obs[(obs.first_seen >= start) & (obs.first_seen < end)].sort_values("first_seen")
    new_txt = ", ".join(f"{x.series_id} {x.obs_date[5:]} (+{int((x.first_seen - start).total_seconds())}s)"
                        for x in new.itertuples()) or "-"
    out = {"time (ET)": f"{start.tz_convert(ET):%I:%M:%S %p}", "outcome": r.outcome,
           "FRED failed": ", ".join(sorted(failed)) or "-", "orders": int(r.orders),
           "daily thru": r.data_through or "-", "saved during check": new_txt,
           "result": "", "DGS10 thru": "-", "newest DGS10 changes it": "-"}
    if pd.isna(r.estimate):
        out["result"] = "no estimate recorded"
        return out
    used = None
    try:
        strict = [as_of(obs, revs, s, start) for s in SERIES]
        if _matches(_estimate(*strict), r):
            out["result"], used = "PROVEN: every input saved before the check started", strict
        else:
            win = [as_of(obs, revs, s, end) for s in SERIES]
            if _matches(_estimate(*win), r):
                used = win
                foreign = sorted(set(new.series_id) & failed)
                late = int((new.first_seen - start).dt.total_seconds().max()) if len(new) else 0
                if not foreign and late <= OWN_DOWNLOAD_S:
                    out["result"] = (f"OK: used data this check downloaded itself (saved within {late}s of the start; "
                                     f"the bot downloads before it estimates)")
                else:
                    why = (f"{', '.join(foreign)} failed to download in this check" if foreign
                           else f"saved {late}s after the start")
                    out["result"] = f"UNCLEAR: matches only with data saved during the check that it may not have had ({why})"
            else:
                out["result"] = "MISMATCH: can't rebuild what this check recorded"
    except Exception as exc:              # report, don't hide
        out["result"] = f"rerun failed: {type(exc).__name__}: {exc}"
        return out
    if used is not None:
        t10 = used[2]
        out["DGS10 thru"] = f"{t10.index[-1]:%b %d}" if len(t10) else "-"
        e1, e2 = _estimate(used[0], used[1], t10), _estimate(used[0], used[1], full_t10)
        out["newest DGS10 changes it"] = "no" if (e1["estimate"] == e2["estimate"] and e1["sigma"] == e2["sigma"]) else "YES"
    return out


def main(argv=None) -> dict:
    argv = sys.argv[1:] if argv is None else argv
    db_path = Path(argv[1]) if len(argv) > 1 else config.DB_PATH          # second argument only for tests
    day = pd.Timestamp(argv[0]).date() if argv else pd.Timestamp.now(tz=ET).date()
    conn = snapshot(db_path)
    obs = pd.read_sql_query("SELECT series_id, obs_date, value, first_seen FROM observations", conn)
    obs["first_seen"] = pd.to_datetime(obs.first_seen, utc=True, format="ISO8601")
    revs = pd.read_sql_query("SELECT * FROM revisions", conn)
    revs["changed_at"] = pd.to_datetime(revs.changed_at, utc=True, format="ISO8601")
    checks = pd.read_sql_query("SELECT c.*, (SELECT COUNT(*) FROM paper_orders o WHERE o.check_id = c.id) AS orders "
                               "FROM checks c WHERE mode = 'paper' ORDER BY ts", conn)
    log = pd.read_sql_query("SELECT * FROM bot_log", conn)
    conn.close()

    checks["et"] = pd.to_datetime(checks.ts, unit="s", utc=True).dt.tz_convert(ET)
    all_ts = checks.ts.to_numpy()
    day_checks = checks[checks.et.dt.date == day]
    print(f"FRED CHECK for {day} (read-only; nothing in the bot or its database is changed)\n")
    if day_checks.empty:
        print("No paper checks recorded that day.")
        return {"rows": []}

    print("Newest values in the database now, and when they were first saved (ET):")
    for s in SERIES:
        o = obs[(obs.series_id == s) & obs.value.notna()].sort_values("obs_date").tail(3)
        print(f"  {s:<12} " + ";  ".join(f"{x.obs_date} = {x.value:.3f} (saved {x.first_seen.tz_convert(ET):%a %b %d %I:%M %p})"
                                         for x in o.itertuples()))
    lines = log[log.message.astype(str).str.startswith("Data update failed")]
    lines = lines[pd.to_datetime(lines.ts, utc=True, format="ISO8601").dt.tz_convert(ET).dt.date == day]
    print(f"\nFailed FRED downloads logged that day: {len(lines)}")
    for x in lines.itertuples():
        print(f"  {pd.Timestamp(x.ts).tz_convert(ET):%I:%M %p}  {x.message[:140]}")

    full_t10 = as_of(obs, revs, config.TREASURY_10Y_SERIES, None)
    rows = []
    for r in day_checks.itertuples():
        later = all_ts[all_ts > r.ts]
        rows.append(check_one(r, later[0] if len(later) else None, obs, revs, full_t10))
    df = pd.DataFrame(rows)
    print("\nEach check that day (the time is when the check STARTED; its orders carry that same time):")
    with pd.option_context("display.width", 300, "display.max_columns", 30, "display.max_rows", 300,
                           "display.max_colwidth", 120):
        print(df.to_string(index=False))
    res = df.result
    print(f"\nChecks with an estimate: {int((res != 'no estimate recorded').sum())}.  "
          f"PROVEN: {int(res.str.startswith('PROVEN').sum())}.  OK: {int(res.str.startswith('OK').sum())}.  "
          f"UNCLEAR: {int(res.str.startswith('UNCLEAR').sum())}.  MISMATCH: {int(res.str.startswith('MISMATCH').sum())}.  "
          f"Changed by the newest DGS10: {int((df['newest DGS10 changes it'] == 'YES').sum())}.")
    print("\nLimits: orders and decisions carry the check's start time, not the moment they were placed, and the end of")
    print("a check isn't recorded. PROVEN rows are proven by timestamps alone. OK rows rely on the bot's code order")
    print("(download, then estimate, then orders) for data saved seconds into the check. DGS10 values used per check")
    print("aren't recorded by the bot. See the top of this file for details.")
    return {"rows": rows}


if __name__ == "__main__":
    main()
