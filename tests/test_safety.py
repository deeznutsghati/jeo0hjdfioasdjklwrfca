"""Safeguards in the paper bot: cutoffs, restarts, outages, release-day rule, risk limits,
duplicate protection, bad data, logging, backups. Run all tests:  py -m tests.run_all"""
import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import config
from bot import data_layer
from bot.risk import RiskManager
from bot.runner import Runner, run_forever
from bot.safety import InstanceLock
from tests.fakes import FakeLive, at_et, fake_data, save_series, temp_db

PMMS, OB, T10 = fake_data()
RELEASE = pd.Timestamp("2026-11-19")
ACTUAL = float(PMMS.loc[RELEASE])


def setup(market_off_by=0.05, release=RELEASE, pmms_thru="2026-11-12", daily_thru="2026-11-17", **kw):
    tmp, conn = temp_db()
    save_series(conn, PMMS, OB, T10, pmms_thru, daily_thru)
    actual = float(PMMS.loc[release]) if release in PMMS.index else ACTUAL
    fake = FakeLive(release, actual, market_view=actual + market_off_by, **kw)
    stop = Path(tmp.name) / "STOP"
    runner = Runner(conn, fake, fetch_data=False, quiet=True, stop_file=stop)
    return tmp, conn, fake, runner, stop


def trade_through(side, price, end_ts):
    """An hourly candle where a trade printed 5c through our order's price."""
    if side == "YES":
        return {"end_period_ts": end_ts, "price": {"low_dollars": f"{price - 0.05:.4f}"}}
    return {"end_period_ts": end_ts, "price": {"high_dollars": f"{1 - price + 0.05:.4f}"}}


def quote_through(side, price, end_ts):
    """An hourly candle where only the QUOTE moved 5c through our price (no trade)."""
    if side == "YES":
        return {"end_period_ts": end_ts, "yes_ask": {"low_dollars": f"{price - 0.05:.4f}"}, "price": {}}
    return {"end_period_ts": end_ts, "yes_bid": {"high_dollars": f"{1 - price + 0.05:.4f}"}, "price": {}}


def count(conn, where="1=1"):
    return conn.execute(f"SELECT COUNT(*) FROM paper_orders WHERE {where}").fetchone()[0]


# ---------- 1. cancellation before close ----------

def test_every_order_carries_the_cutoff():
    tmp, conn, fake, r, _ = setup()
    r.check(at_et("2026-11-18 09:00"))
    cutoff = int(fake.close.timestamp()) - config.NO_TRADE_FINAL_MINUTES * 60
    rows = conn.execute("SELECT expires_ts FROM paper_orders").fetchall()
    assert rows and all(e == cutoff for (e,) in rows)


def test_wakes_up_before_cutoff_even_off_the_30_minute_grid():
    tmp, conn, fake, r, _ = setup()
    r.check(at_et("2026-11-19 09:00"))                      # close day; market closes 11:55 ET
    cutoff = int(fake.close.timestamp()) - config.NO_TRADE_FINAL_MINUTES * 60
    target = cutoff - config.CANCEL_BUFFER_MINUTES * 60     # 11:37 ET
    t_1130 = int(at_et("2026-11-19 11:30").timestamp())
    assert r.next_wake(t_1130) == target                    # not 12:00
    r.check(at_et("2026-11-19 11:37"))
    assert count(conn, "status='open'") == 0
    assert count(conn, "status IN ('open','filled') AND placed_ts >= ?" .replace("?", str(target))) == 0


def test_closing_window_blocks_new_orders_and_cancels_old():
    tmp, conn, fake, r, _ = setup()
    r.check(at_et("2026-11-18 09:00"))
    assert count(conn, "status='open'") > 0
    out = r.check(at_et("2026-11-19 11:40"))
    assert out == "closing" and count(conn, "status='open'") == 0


def test_restart_after_crash_expires_overdue_orders_without_network():
    tmp, conn, fake, r, _ = setup()
    r.check(at_et("2026-11-18 09:00"))
    n_open = count(conn, "status='open'")
    assert n_open > 0
    fake.fail = {"candlesticks", "markets", "orderbook", "markets_by_tickers", "series"}   # offline on restart
    r2 = Runner(conn, fake, fetch_data=False, quiet=True)                               # fresh process
    r2.sweep_expired(at_et("2026-11-19 12:30"))                                          # bot was down past close
    assert count(conn, "status='open'") == 0
    notes = [n for (n,) in conn.execute("SELECT status_note FROM paper_orders WHERE status='cancelled'")]
    assert all("expired" in n for n in notes)


def test_fills_only_count_before_the_cutoff():
    tmp, conn, fake, r, _ = setup()
    r.check(at_et("2026-11-18 09:00"))
    o = conn.execute("SELECT id, ticker, side, price, expires_ts, placed_ts FROM paper_orders WHERE status='open' LIMIT 1").fetchone()
    oid, ticker, side, price, exp, placed = o
    # a candle where a TRADE goes through our price, but only AFTER the cutoff
    fake.candles[ticker] = [trade_through(side, price, exp + 3600)]
    Runner(conn, fake, fetch_data=False, quiet=True).sweep_expired(at_et("2026-11-19 13:00"))
    assert conn.execute("SELECT status FROM paper_orders WHERE id=?", (oid,)).fetchone()[0] == "cancelled"
    # same move BEFORE the cutoff (while the bot was down) does count
    tmp2, conn2, fake2, r2, _ = setup()
    r2.check(at_et("2026-11-18 09:00"))
    oid, ticker, side, price, exp, placed = conn2.execute(
        "SELECT id, ticker, side, price, expires_ts, placed_ts FROM paper_orders WHERE status='open' LIMIT 1").fetchone()
    fake2.candles[ticker] = [trade_through(side, price, placed + 7200)]
    Runner(conn2, fake2, fetch_data=False, quiet=True).sweep_expired(at_et("2026-11-19 13:00"))
    assert conn2.execute("SELECT status FROM paper_orders WHERE id=?", (oid,)).fetchone()[0] == "filled"


def test_loop_checks_immediately_after_laptop_sleep():
    """run_forever sleeps in short steps; if the clock jumps (sleep/hibernate), it checks at once."""
    tmp, conn, fake, r, _ = setup()
    clock = [at_et("2026-11-18 09:00")]
    seen = []
    orig = r.check

    def spy(now=None):
        seen.append(now)
        return orig(now)
    r.check = spy

    def sleep(sec):   # first sleep: laptop "sleeps" for 30 hours
        clock[0] = clock[0] + (pd.Timedelta(hours=30) if len(seen) == 1 else pd.Timedelta(seconds=sec))
    run_forever(r, now_fn=lambda: clock[0], sleep_fn=sleep, max_checks=2)
    assert seen[1] >= at_et("2026-11-19 15:00") and count(conn, "status='open'") == 0


# ---------- 2. outages and bad data ----------

def test_outage_counts_errors_then_cancels_everything():
    tmp, conn, fake, r, _ = setup()
    r.check(at_et("2026-11-18 09:00"))
    assert count(conn, "status='open'") > 0
    fake.fail = {"markets"}
    for i in range(config.MAX_CONSECUTIVE_ERRORS):
        assert r.check(at_et("2026-11-18 09:30") + pd.Timedelta(minutes=5 * i)) == "error"
    assert count(conn, "status='open'") == 0
    t = int(at_et("2026-11-18 10:00").timestamp())
    assert r.next_wake(t) <= t + config.ERROR_RETRY_MINUTES * 60       # retries sooner after errors


def test_one_bad_order_book_cancels_only_that_strike():
    tmp, conn, fake, r, _ = setup()
    r.check(at_et("2026-11-18 09:00"))
    ticker = conn.execute("SELECT ticker FROM paper_orders WHERE status='open' LIMIT 1").fetchone()[0]
    others = count(conn, f"status='open' AND ticker != '{ticker}'")
    fake.fail = {f"orderbook:{ticker}"}
    r.check(at_et("2026-11-18 09:30"))
    assert count(conn, f"status='open' AND ticker = '{ticker}'") == 0
    assert count(conn, f"status='open' AND ticker != '{ticker}'") == others
    assert conn.execute("SELECT COUNT(*) FROM decisions WHERE reason LIKE 'order book unavailable%'").fetchone()[0] >= 1


def test_crossed_book_is_skipped():
    tmp, conn, fake, r, _ = setup()
    for t in fake.books:
        fake.set_book(t, 0.60, 0.55)          # bid above ask: broken data
    r.check(at_et("2026-11-18 09:00"))
    assert count(conn) == 0
    assert conn.execute("SELECT COUNT(*) FROM decisions WHERE reason LIKE 'order book looks wrong%'").fetchone()[0] > 0


def test_stale_data_means_no_trading():
    tmp, conn, fake, r, _ = setup(daily_thru="2026-11-12")
    assert r.check(at_et("2026-11-18 09:00")) == "waiting" and count(conn) == 0


def test_estimate_jump_halts_trading():
    tmp, conn, fake, r, _ = setup()
    conn.execute("UPDATE observations SET value = value + 1.0 WHERE series_id = ? AND obs_date >= '2026-11-13'",
                 (config.DAILY_MORTGAGE_SERIES,))
    conn.commit()
    assert r.check(at_et("2026-11-18 09:00")) == "halted-data" and count(conn) == 0


def test_not_enough_data_means_no_trading():
    tmp, conn = temp_db()
    fake = FakeLive(RELEASE, ACTUAL, ACTUAL + 0.05)
    r = Runner(conn, fake, fetch_data=False, quiet=True)
    assert r.check(at_et("2026-11-18 09:00")) == "no-data"


def test_calendar_mismatch_blocks_the_week():
    tmp, conn, fake, r, _ = setup(close_date="2026-11-18")   # Kalshi closes a day before our release date
    assert r.check(at_et("2026-11-17 13:00")) in ("calendar-mismatch", "waiting")
    assert count(conn) == 0


# ---------- 3. release-day rule (follows Kalshi's close time, incl. holidays) ----------

def test_no_limit_orders_on_close_day():
    tmp, conn, fake, r, _ = setup()
    r.check(at_et("2026-11-19 09:00"))
    assert count(conn, "kind='post'") == 0
    assert conn.execute("SELECT COUNT(*) FROM decisions WHERE reason = 'no limit orders on the day the market closes'"
                        ).fetchone()[0] > 0


def test_holiday_week_follows_kalshi_close_day():
    """Thanksgiving 2026: release and close on Wednesday Nov 25. Tuesday allows limit orders; Wednesday doesn't."""
    rel = pd.Timestamp("2026-11-25")
    tmp, conn, fake, r, _ = setup(market_off_by=-0.02, release=rel, pmms_thru="2026-11-19", daily_thru="2026-11-23")
    assert fake.close.tz_convert("America/New_York").day == 25
    r.check(at_et("2026-11-24 09:00"))
    tue_posts = count(conn, "kind='post'")
    save_series(conn, PMMS, OB, T10, "2026-11-19", "2026-11-24")
    r.check(at_et("2026-11-25 09:00"))
    wed_posts = count(conn, f"kind='post' AND placed_ts >= {int(at_et('2026-11-25 00:00').timestamp())}")
    assert tue_posts > 0 and wed_posts == 0


# ---------- 4. risk limits and duplicates ----------

def test_risk_limits_hold_under_random_books():
    rng = np.random.default_rng(5)
    tmp, conn, fake, r, _ = setup(market_off_by=0.06)
    t = at_et("2026-11-17 09:00")
    risk = RiskManager(conn)
    week = fake.close.tz_convert("America/New_York").date().isoformat()
    for i in range(40):
        for tk in fake.books:                      # new random prices every check
            mid = rng.uniform(0.02, 0.98)
            half = rng.choice([0.01, 0.02, 0.04, 0.08])
            fake.set_book(tk, max(0.01, round(mid - half, 2)), min(0.99, round(mid + half, 2)), size=rng.integers(1, 80))
        r.check(t + pd.Timedelta(minutes=30 * i))
        assert risk.committed(week) <= config.MAX_WEEKLY_RISK + 1e-9
        assert risk.violations(week) == []
    assert count(conn) > 0


def test_weekly_cap_is_shared_across_events_in_the_same_week():
    tmp, conn, fake, r, _ = setup()
    week = fake.close.tz_convert("America/New_York").date().isoformat()
    conn.execute("INSERT INTO paper_orders (event_ticker, ticker, side, kind, price, contracts, fee, placed_ts, status, "
                 "week_key, fee_total, client_order_id) VALUES ('OTHER-EVENT', 'OTHER-T1', 'YES', 'take', 0.50, 36, 0, 0, "
                 "'filled', ?, 0, 'x1')", (week,))
    conn.commit()     # $18 already committed this week by another event
    r.check(at_et("2026-11-18 09:00"))
    assert RiskManager(conn).committed(week) <= config.MAX_WEEKLY_RISK + 1e-9


def test_restart_does_not_duplicate_orders():
    tmp, conn, fake, r, _ = setup()
    r.check(at_et("2026-11-18 09:00"))
    before = count(conn)
    r2 = Runner(conn, fake, fetch_data=False, quiet=True)        # restarted process, same prices
    r2.check(at_et("2026-11-18 09:30"))
    assert count(conn, "status='open'") == count(conn, f"status='open' AND placed_ts = {int(at_et('2026-11-18 09:00').timestamp())}")
    assert count(conn, "kind='post'") == conn.execute(
        f"SELECT COUNT(*) FROM paper_orders WHERE kind='post' AND placed_ts = {int(at_et('2026-11-18 09:00').timestamp())}").fetchone()[0]
    assert before > 0


def test_database_refuses_two_open_orders_on_one_strike():
    tmp, conn, fake, r, _ = setup()
    sql = ("INSERT INTO paper_orders (event_ticker, ticker, side, kind, price, contracts, fee, placed_ts, status, "
           "client_order_id) VALUES ('E', 'T', 'YES', 'post', 0.5, 1, 0, 0, 'open', ?)")
    conn.execute(sql, ("a",))
    try:
        conn.execute(sql, ("b",))
        raise AssertionError("second open order was allowed")
    except sqlite3.IntegrityError:
        pass


def test_only_one_bot_can_run():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        a, b = InstanceLock(Path(tmp) / "bot.lock"), InstanceLock(Path(tmp) / "bot.lock")
        assert a.acquire() and not b.acquire()
        a.release()
        assert b.acquire()
        b.release()


def test_kill_switch_cancels_and_blocks():
    tmp, conn, fake, r, stop = setup()
    r.check(at_et("2026-11-18 09:00"))
    stop.write_text("stop")
    assert r.check(at_et("2026-11-18 09:30")) == "stopped" and count(conn, "status='open'") == 0
    stop.unlink()
    assert r.check(at_et("2026-11-18 10:00")) in ("traded", "no-trade")


def test_pause_below_balance():
    tmp, conn, fake, r, _ = setup()
    conn.execute("INSERT INTO paper_orders (event_ticker, ticker, side, kind, price, contracts, fee, placed_ts, status, "
                 "pnl, result, client_order_id) VALUES ('OLD', 'OLD-T', 'YES', 'take', 0.5, 90, 0, 0, 'filled', -45, 'no', 'p')")
    conn.commit()
    assert r.check(at_et("2026-11-18 09:00")) == "paused"


def test_invariant_breach_halts():
    tmp, conn, fake, r, _ = setup()
    week = fake.close.tz_convert("America/New_York").date().isoformat()
    tk = fake.markets_[12]["ticker"]
    conn.execute("INSERT INTO paper_orders (event_ticker, ticker, side, kind, price, contracts, fee, placed_ts, status, "
                 "week_key, fee_total, client_order_id) VALUES (?, ?, 'YES', 'take', 0.5, 50, 0, 0, 'filled', ?, 0, 'big')",
                 (fake.event, tk, week))
    conn.commit()     # $25 on one strike: impossible through the bot, simulates a bug
    assert r.check(at_et("2026-11-18 09:00")) == "halted"
    assert r.check(at_et("2026-11-18 09:30")) == "halted" and count(conn, "status='open'") == 0


# ---------- 5. logging ----------

def test_every_strike_and_decision_is_logged():
    tmp, conn, fake, r, _ = setup()
    r.check(at_et("2026-11-18 09:00"))
    cid, est, sig, outcome, fee_type = conn.execute(
        "SELECT id, estimate, sigma, outcome, fee_type FROM checks ORDER BY id DESC LIMIT 1").fetchone()
    books = conn.execute("SELECT COUNT(*), COUNT(DISTINCT ticker) FROM book_snapshots WHERE check_id=?", (cid,)).fetchone()
    near = sum(1 for m in fake.markets_ if abs(m["floor_strike"] - est) <= config.STRIKE_RANGE + 1e-9)
    assert books == (near, near)
    dec = conn.execute("SELECT COUNT(DISTINCT ticker) FROM decisions WHERE check_id=?", (cid,)).fetchone()[0]
    assert dec == near
    assert est and sig and outcome == "traded" and fee_type == "quadratic"
    placed = conn.execute("SELECT COUNT(*) FROM decisions WHERE check_id=? AND action='place'", (cid,)).fetchone()[0]
    assert placed == count(conn)
    lv = conn.execute("SELECT yes_levels, no_levels FROM book_snapshots WHERE check_id=? LIMIT 1", (cid,)).fetchone()
    assert lv[0].startswith("[[") and lv[1].startswith("[[")


# ---------- 6. database upgrade and backups ----------

def test_old_database_is_upgraded_and_old_open_orders_are_closed():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        path = Path(tmp) / "old.db"
        old = sqlite3.connect(path)
        old.execute("""CREATE TABLE paper_orders (id INTEGER PRIMARY KEY AUTOINCREMENT, event_ticker TEXT NOT NULL,
            ticker TEXT NOT NULL, strike REAL, strike_type TEXT, side TEXT NOT NULL, kind TEXT NOT NULL, price REAL NOT NULL,
            contracts INTEGER NOT NULL, fee REAL NOT NULL, p_model REAL, estimate REAL, sigma REAL, bid REAL, ask REAL,
            placed_ts INTEGER NOT NULL, status TEXT NOT NULL, status_note TEXT, filled_ts INTEGER, result TEXT, pnl REAL)""")
        old.execute("INSERT INTO paper_orders (event_ticker, ticker, side, kind, price, contracts, fee, placed_ts, status) "
                    "VALUES ('E', 'E-T1', 'YES', 'post', 0.4, 5, 0.01, 0, 'open')")
        old.commit()
        old.close()
        saved = data_layer.backup_database(path)
        assert saved and saved.exists()
        conn = data_layer.connect(path)
        cols = {r[1] for r in conn.execute("PRAGMA table_info(paper_orders)")}
        assert {"expires_ts", "week_key", "fee_total", "client_order_id"} <= cols
        Runner(conn, FakeLive(RELEASE, ACTUAL, ACTUAL), fetch_data=False, quiet=True).sweep_expired(at_et("2026-11-18 09:00"))
        assert conn.execute("SELECT status FROM paper_orders").fetchone()[0] == "cancelled"
        conn.close()


def test_backups_keep_the_newest():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        path = Path(tmp) / "bot.db"
        data_layer.connect(path).close()
        import time
        for _ in range(4):
            data_layer.backup_database(path, keep=2)
            time.sleep(1.05)
        assert len(list((Path(tmp) / "backups").glob("bot-*.db"))) == 2


def test_paper_mode_is_required():
    old = config.PAPER_MODE
    config.PAPER_MODE = False
    try:
        tmp, conn = temp_db()
        try:
            Runner(conn, None)
            raise AssertionError("runner started with PAPER_MODE off")
        except RuntimeError:
            pass
    finally:
        config.PAPER_MODE = old
