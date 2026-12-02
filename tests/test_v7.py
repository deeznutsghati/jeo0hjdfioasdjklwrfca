"""Tests for the v7 changes (Dec 1, 2026): $500 pretend bankroll with $250 a week, trading hours
8 AM-8 PM Central with every order expiring at 8 PM, safety state kept between separate
scheduled runs, posted-order fills capped at Kalshi's hourly traded volume, and the one-check
script for scheduled runs. The prediction model and the edge thresholds are unchanged.
Run all tests:  py -m tests.run_all
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import tempfile
from pathlib import Path

import pandas as pd

import config
import scheduled_check
import shadow_report as sr
from bot import runner as runner_mod
from bot.runner import Runner, day_end_ts, in_trading_hours, next_open_ts
from tests.fakes import at_et
from tests.test_safety import count, setup, trade_through

CT = "America/Chicago"
HOURS = (8, 20)


def shipped_config():
    """config.py as it is on disk (the tests pin the $100 pilot values in memory)."""
    spec = importlib.util.spec_from_file_location("config_on_disk", config.ROOT / "config.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


V7 = {k: getattr(shipped_config(), k) for k in
      ("BANKROLL", "MAX_WEEKLY_RISK", "MAX_PER_STRIKE", "MAX_CONTRACTS_PER_ORDER", "PAUSE_BELOW_BALANCE",
       "TRADING_HOURS", "FILL_VOLUME_CAP")}


@contextlib.contextmanager
def settings(**kw):
    old = {k: getattr(config, k) for k in kw}
    for k, v in kw.items():
        setattr(config, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(config, k, v)


@contextlib.contextmanager
def fred(result):
    old = runner_mod.update_all
    runner_mod.update_all = lambda c: list(result)
    try:
        yield
    finally:
        runner_mod.update_all = old


def at_ct(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz=CT).tz_convert("UTC")


def ts(t) -> int:
    return int(t.timestamp())


def candle(end_ts, side, price, volume):
    """An hourly candle with a trade 5c through our order's price and `volume` contracts traded."""
    c = trade_through(side, price, end_ts)
    if volume is not None:
        c["volume_fp"] = f"{volume:.2f}"
    return c


# ---------- settings ----------

def test_config_ships_v7_values_and_unchanged_strategy():
    c = shipped_config()
    assert (c.BANKROLL, c.MAX_WEEKLY_RISK, c.MAX_PER_STRIKE, c.MAX_CONTRACTS_PER_ORDER, c.PAUSE_BELOW_BALANCE) == \
        (500.0, 250.0, 62.5, 250, 300.0)
    assert c.TRADING_HOURS == ("08:00", "06:30") and c.TRADING_TIMEZONE == "America/Chicago" and c.FILL_VOLUME_CAP is True
    assert c.CHECK_EVERY_MINUTES == 30 and c.PAPER_MODE is True
    # model and trading rules untouched
    assert (c.MIN_EDGE_CENTS, c.TAKE_EDGE_CENTS, c.MAX_SPREAD_CENTS, c.MAX_EDGE_CENTS, c.STRIKE_RANGE) == (5, 10, 6, 20, 0.10)
    assert c.MODEL_NAME == "daily index ECM" and c.FILL_MODEL == "conservative" and c.POST_ON_CLOSE_DAY is False


def test_v7_money_limits_hold():
    with settings(**{k: V7[k] for k in ("BANKROLL", "MAX_WEEKLY_RISK", "MAX_PER_STRIKE", "MAX_CONTRACTS_PER_ORDER",
                                         "PAUSE_BELOW_BALANCE")}):
        tmp, conn, fake, r, _ = setup()
        r.check(at_et("2026-11-17 09:00"))
        week = conn.execute("SELECT week_key FROM paper_orders LIMIT 1").fetchone()[0]
        committed = r.risk.committed(week)
        assert 20 < committed <= 250 + 1e-9, committed                      # more than the old $20, never over $250
        per = conn.execute("SELECT ticker, SUM(price * contracts + fee_total) FROM paper_orders GROUP BY ticker").fetchall()
        assert all(v <= 62.5 + 1e-9 for _, v in per)
        assert max(n for (n,) in conn.execute("SELECT contracts FROM paper_orders")) <= 250
        assert not r.risk.paused()
        conn.execute("INSERT INTO paper_orders (event_ticker, ticker, side, kind, price, contracts, fee, placed_ts, "
                     "status, pnl, week_key) VALUES ('X', 'X-T1', 'YES', 'take', 0.5, 1, 0, 0, 'filled', -200.01, 'old')")
        assert r.risk.balance() < 300 and r.risk.paused()                    # pauses below $300


# ---------- trading hours ----------

def test_trading_hours_helpers():
    assert not in_trading_hours(at_ct("2026-11-17 07:59"), HOURS) and in_trading_hours(at_ct("2026-11-17 08:00"), HOURS)
    assert in_trading_hours(at_ct("2026-11-17 19:59"), HOURS) and not in_trading_hours(at_ct("2026-11-17 20:00"), HOURS)
    assert day_end_ts(at_ct("2026-11-17 09:00"), HOURS) == ts(at_ct("2026-11-17 20:00"))
    assert next_open_ts(at_ct("2026-11-17 20:00"), HOURS) == ts(at_ct("2026-11-18 08:00"))
    assert next_open_ts(at_ct("2026-11-17 06:00"), HOURS) == ts(at_ct("2026-11-17 08:00"))
    # summer time: still 8 AM / 8 PM on the Central clock
    assert day_end_ts(at_ct("2026-07-14 09:00"), HOURS) == ts(at_ct("2026-07-14 20:00"))


def test_no_trading_outside_hours_but_settlement_and_expiry_still_run():
    tmp, conn, fake, r, _ = setup()
    r.trading_hours = HOURS
    assert r.check(at_ct("2026-11-17 07:30")) == "closed" and count(conn) == 0
    assert conn.execute("SELECT estimate FROM checks ORDER BY id DESC LIMIT 1").fetchone()[0] is None
    assert r.check(at_ct("2026-11-17 09:00")) == "traded" and count(conn) > 0


def test_orders_expire_at_8pm_central_and_late_trades_do_not_fill():
    tmp, conn, fake, r, _ = setup()
    r.trading_hours = HOURS
    r.check(at_ct("2026-11-17 09:00"))
    exp = {e for (e,) in conn.execute("SELECT expires_ts FROM paper_orders")}
    assert exp == {ts(at_ct("2026-11-17 20:00"))}
    posts = conn.execute("SELECT id, ticker, side, price FROM paper_orders WHERE status = 'open'").fetchall()
    assert len(posts) >= 2
    (a_id, a_t, a_side, a_px), (b_id, b_t, b_side, b_px) = posts[:2]
    fake.candles[a_t] = [candle(ts(at_ct("2026-11-17 21:00")), a_side, a_px, None)]    # trade after 8 PM: doesn't count
    fake.candles[b_t] = [candle(ts(at_ct("2026-11-17 19:00")), b_side, b_px, None)]    # trade before 8 PM: counts
    r.check(at_ct("2026-11-18 08:00"))                                               # next morning
    note = dict(conn.execute("SELECT id, status_note FROM paper_orders WHERE id IN (?, ?)", (a_id, b_id)).fetchall())
    status = dict(conn.execute("SELECT id, status FROM paper_orders WHERE id IN (?, ?)", (a_id, b_id)).fetchall())
    assert status[a_id] == "cancelled" and note[a_id] == "expired at end of trading hours (8 AM-8 PM Central)"
    assert status[b_id] == "filled" and "before the cutoff" in note[b_id]
    # on the market's last day, the market's own cutoff comes first
    r.check(at_ct("2026-11-19 08:30"))
    cutoff = ts(fake.close) - config.NO_TRADE_FINAL_MINUTES * 60
    new = conn.execute("SELECT DISTINCT expires_ts FROM paper_orders WHERE placed_ts = ?", (ts(at_ct("2026-11-19 08:30")),)).fetchall()
    assert all(e == cutoff for (e,) in new)


NIGHT = ("08:00", "06:30")     # the shipped window: all hours except 6:30-8 AM Central


def test_overnight_window_helpers():
    from bot.runner import hours_text, just_after_end
    assert in_trading_hours(at_ct("2026-11-17 23:00"), NIGHT) and in_trading_hours(at_ct("2026-11-18 06:29"), NIGHT)
    assert not in_trading_hours(at_ct("2026-11-18 06:30"), NIGHT) and not in_trading_hours(at_ct("2026-11-18 07:59"), NIGHT)
    assert in_trading_hours(at_ct("2026-11-18 08:00"), NIGHT)
    assert day_end_ts(at_ct("2026-11-17 10:00"), NIGHT) == ts(at_ct("2026-11-18 06:30"))
    assert day_end_ts(at_ct("2026-11-18 05:00"), NIGHT) == ts(at_ct("2026-11-18 06:30"))
    assert next_open_ts(at_ct("2026-11-18 06:30"), NIGHT) == ts(at_ct("2026-11-18 08:00"))
    assert just_after_end(at_ct("2026-11-18 06:37"), NIGHT) and not just_after_end(at_ct("2026-11-18 07:07"), NIGHT)
    assert hours_text(NIGHT) == "all hours except 6:30 AM-8 AM Central" and hours_text(HOURS) == "8 AM-8 PM Central"
    assert day_end_ts(at_ct("2026-03-09 10:00"), NIGHT) == ts(at_ct("2026-03-10 06:30"))      # after the clocks change


def test_overnight_orders_expire_at_630_before_the_new_daily_rate():
    tmp, conn, fake, r, _ = setup()
    r.trading_hours = NIGHT
    assert r.check(at_ct("2026-11-17 10:00")) == "traded"
    exp = {e for (e,) in conn.execute("SELECT expires_ts FROM paper_orders")}
    assert exp == {ts(at_ct("2026-11-18 06:30"))}                       # rests overnight, gone before the new rate
    assert r.check(at_ct("2026-11-17 23:00")) != "closed"                 # trades at night
    posts = conn.execute("SELECT id, ticker, side, price FROM paper_orders WHERE status = 'open'").fetchall()
    assert len(posts) >= 2
    (a_id, a_t, a_side, a_px), (b_id, b_t, b_side, b_px) = posts[:2]
    fake.candles[a_t] = [candle(ts(at_ct("2026-11-18 08:00")), a_side, a_px, None)]     # trade after 6:30: doesn't count
    fake.candles[b_t] = [candle(ts(at_ct("2026-11-18 06:00")), b_side, b_px, None)]     # before 6:30: counts
    assert r.check(at_ct("2026-11-18 07:00")) == "closed" and count(conn, "status='open'") == 0
    note = dict(conn.execute("SELECT id, status_note FROM paper_orders WHERE id IN (?, ?)", (a_id, b_id)).fetchall())
    status = dict(conn.execute("SELECT id, status FROM paper_orders WHERE id IN (?, ?)", (a_id, b_id)).fetchall())
    assert status[a_id] == "cancelled" and note[a_id] == "expired at end of trading hours (all hours except 6:30 AM-8 AM Central)"
    assert status[b_id] == "filled"
    n = count(conn)
    assert r.check(at_ct("2026-11-18 07:45")) == "closed" and count(conn) == n          # no new orders before 8 AM
    assert r.check(at_ct("2026-11-18 08:00")) != "closed"
    # the night before the market's last day: orders still expire at 6:30, earlier than the market's cutoff
    r.check(at_ct("2026-11-18 21:00"))
    late = {e for (e,) in conn.execute("SELECT expires_ts FROM paper_orders WHERE placed_ts = ?", (ts(at_ct("2026-11-18 21:00")),))}
    assert late <= {ts(at_ct("2026-11-19 06:30"))}


def test_loop_mode_skips_only_the_morning_pause():
    tmp, conn, fake, r, _ = setup()
    r.trading_hours = NIGHT
    assert r.next_wake(ts(at_ct("2026-11-17 23:10"))) == ts(at_ct("2026-11-17 23:30"))
    assert r.next_wake(ts(at_ct("2026-11-18 06:10"))) == ts(at_ct("2026-11-18 06:30"))   # closing check at 6:30
    assert r.next_wake(ts(at_ct("2026-11-18 06:30"))) == ts(at_ct("2026-11-18 08:00"))


def test_loop_mode_sleeps_overnight():
    tmp, conn, fake, r, _ = setup()
    r.trading_hours = HOURS
    assert r.next_wake(ts(at_ct("2026-11-17 10:00"))) == ts(at_ct("2026-11-17 10:30"))
    assert r.next_wake(ts(at_ct("2026-11-17 19:30"))) == ts(at_ct("2026-11-17 20:00"))   # one end-of-day check
    assert r.next_wake(ts(at_ct("2026-11-17 20:00"))) == ts(at_ct("2026-11-18 08:00"))
    assert r.next_wake(ts(at_ct("2026-11-17 23:10"))) == ts(at_ct("2026-11-18 08:00"))


# ---------- safety state between separate runs ----------

def test_failure_count_carries_over_between_runs_and_resets_after_a_clean_check():
    tmp, conn, fake, r0, _ = setup()
    r0.check(at_et("2026-11-17 09:00"))
    n_open = count(conn, "status='open'")
    assert n_open > 0

    def run(t, fails):
        r = Runner(conn, fake, fetch_data=True, quiet=True)   # a fresh process, like each scheduled run
        r.restore_state()
        with fred(fails):
            r.check(t)
        return r
    bad = ["FRED DGS10: Read timed out. (read timeout=30)"]
    assert run(at_et("2026-11-17 09:30"), bad).consecutive_errors == 1 and count(conn, "status='open'") == n_open
    assert run(at_et("2026-11-17 10:00"), bad).consecutive_errors == 2 and count(conn, "status='open'") == n_open
    r = run(at_et("2026-11-17 10:30"), bad)
    assert r.consecutive_errors == 3 and count(conn, "status='open'") == 0       # third separate run cancels all
    r = run(at_et("2026-11-17 11:00"), [])
    assert r.consecutive_errors == 0 and count(conn, "status='open'") > 0
    assert run(at_et("2026-11-17 11:30"), bad).consecutive_errors == 1          # counting starts over


def test_halt_survives_new_runs_until_resumed():
    tmp, conn, fake, r, _ = setup()
    r.check(at_et("2026-11-17 09:00"))
    with settings(MAX_WEEKLY_RISK=1.0):                                         # force a failed risk check
        assert r.check(at_et("2026-11-17 09:30")) == "halted"
    r2 = Runner(conn, fake, fetch_data=False, quiet=True)
    r2.restore_state()
    assert r2.halted and r2.check(at_et("2026-11-17 10:00")) == "halted" and count(conn, "status='open'") == 0
    r3 = Runner(conn, fake, fetch_data=False, quiet=True)
    r3.restore_state()
    assert r3.halted
    r3.resume(at_et("2026-11-17 10:15"))
    assert r3.check(at_et("2026-11-17 10:30")) in ("traded", "no-trade")
    r4 = Runner(conn, fake, fetch_data=False, quiet=True)
    r4.restore_state()
    assert not r4.halted


# ---------- fills capped at traded volume ----------

def _post(conn):
    return dict(zip(["id", "ticker", "side", "price", "placed_ts", "contracts", "fee_total", "week_key"],
                    conn.execute("SELECT id, ticker, side, price, placed_ts, contracts, fee_total, week_key FROM paper_orders "
                                 "WHERE status = 'open' AND kind = 'post' ORDER BY contracts DESC LIMIT 1").fetchone()))


def test_capped_fills_split_orders_without_double_counting():
    tmp, conn, fake, r, _ = setup()
    r.volume_cap = True
    r.check(at_et("2026-11-17 09:00"))
    o = _post(conn)
    n = o["contracts"]
    assert n >= 4, n
    v1, v2 = max(1, n // 4), max(1, n // 4)
    committed_before = r.risk.committed(o["week_key"])
    fake.candles[o["ticker"]] = [candle(o["placed_ts"] + 3600, o["side"], o["price"], v1),
                                 candle(o["placed_ts"] + 7200, o["side"], o["price"], v2)]
    r.update_fills(at_et("2026-11-17 11:30"), None)
    parts = conn.execute("SELECT contracts, status, filled_ts FROM paper_orders WHERE parent_id = ? ORDER BY id", (o["id"],)).fetchall()
    assert [p[0] for p in parts] == [v1, v2] and all(p[1] == "filled" for p in parts)
    left = conn.execute("SELECT contracts, status FROM paper_orders WHERE id = ?", (o["id"],)).fetchone()
    assert left == (n - v1 - v2, "open")
    assert abs(r.risk.committed(o["week_key"]) - committed_before) < 1e-9      # money and fees conserved
    r.update_fills(at_et("2026-11-17 11:45"), None)                            # same hours again: nothing new
    assert conn.execute("SELECT COUNT(*) FROM paper_orders WHERE parent_id = ?", (o["id"],)).fetchone()[0] == 2
    fake.candles[o["ticker"]].append(candle(o["placed_ts"] + 3 * 3600, o["side"], o["price"], 10 * n))
    r.update_fills(at_et("2026-11-17 13:30"), None)
    final = conn.execute("SELECT contracts, status FROM paper_orders WHERE id = ?", (o["id"],)).fetchone()
    assert final == (n - v1 - v2, "filled")
    total = conn.execute("SELECT SUM(contracts) FROM paper_orders WHERE id = ? OR parent_id = ?", (o["id"], o["id"])).fetchone()[0]
    assert total == n


def test_unfilled_part_expires_and_parts_settle():
    tmp, conn, fake, r, _ = setup()
    r.volume_cap = True
    r.check(at_et("2026-11-17 09:00"))
    o = _post(conn)
    fake.candles[o["ticker"]] = [candle(o["placed_ts"] + 3600, o["side"], o["price"], 1)]
    r.sweep_expired(at_et("2026-11-19 13:00"))                                 # past the market's cutoff
    rows = conn.execute("SELECT contracts, status, parent_id FROM paper_orders WHERE id = ? OR parent_id = ? ORDER BY id",
                        (o["id"], o["id"])).fetchall()
    assert rows == [(o["contracts"] - 1, "cancelled", None), (1, "filled", o["id"])]
    fake.settled = True
    r.settle(at_et("2026-11-19 13:00"), None)
    pnl = conn.execute("SELECT pnl FROM paper_orders WHERE parent_id = ?", (o["id"],)).fetchone()[0]
    assert pnl is not None


def test_no_volume_reported_means_no_fill_and_cap_off_keeps_old_rule():
    for cap, expect in ((True, "open"), (False, "filled")):
        tmp, conn, fake, r, _ = setup()
        r.volume_cap = cap
        r.check(at_et("2026-11-17 09:00"))
        o = _post(conn)
        fake.candles[o["ticker"]] = [candle(o["placed_ts"] + 3600, o["side"], o["price"], None)]
        r.update_fills(at_et("2026-11-17 11:30"), None)
        assert conn.execute("SELECT status FROM paper_orders WHERE id = ?", (o["id"],)).fetchone()[0] == expect, cap


# ---------- the scheduled one-check script ----------

def test_scheduled_check_with_the_overnight_window():
    tmp, conn, fake, r, _ = setup()
    db = str(Path(tmp.name) / "t.db")
    with settings(TRADING_HOURS=NIGHT), fred([]), contextlib.redirect_stdout(io.StringIO()):
        assert scheduled_check.main(["--db", db], now=at_ct("2026-11-17 23:07"), client=fake) in ("traded", "no-trade")
        assert scheduled_check.main(["--db", db], now=at_ct("2026-11-18 06:37"), client=fake) == "closed"
        assert count(conn, "status='open'") == 0
        assert scheduled_check.main(["--db", db], now=at_ct("2026-11-18 07:07"), client=fake) == "skipped"
        assert scheduled_check.main(["--db", db], now=at_ct("2026-11-18 08:07"), client=fake) in ("traded", "no-trade")


def test_scheduled_check_runs_only_in_hours_and_restores_state():
    tmp, conn, fake, r, _ = setup()
    db = str(Path(tmp.name) / "t.db")
    summary = Path(tmp.name) / "summary.md"
    old_env = os.environ.get("GITHUB_STEP_SUMMARY")
    os.environ["GITHUB_STEP_SUMMARY"] = str(summary)
    try:
        with settings(TRADING_HOURS=HOURS), fred([]), contextlib.redirect_stdout(io.StringIO()):
            assert scheduled_check.main(["--db", db], now=at_ct("2026-11-17 06:37"), client=fake) == "skipped"
            assert conn.execute("SELECT COUNT(*) FROM checks").fetchone()[0] == 0
            assert scheduled_check.main(["--db", db], now=at_ct("2026-11-17 08:07"), client=fake) == "traded"
            assert scheduled_check.main(["--db", db], now=at_ct("2026-11-17 20:07"), client=fake) == "closed"
            assert count(conn, "status='open'") == 0                     # end-of-day check closed the 8 PM orders
            assert scheduled_check.main(["--db", db], now=at_ct("2026-11-17 21:07"), client=fake) == "skipped"
            assert scheduled_check.main(["--db", db, "--force"], now=at_ct("2026-11-17 21:07"), client=fake) == "closed"
        assert "Paper check" in summary.read_text() and "Balance" in summary.read_text()
    finally:
        if old_env is None:
            os.environ.pop("GITHUB_STEP_SUMMARY", None)
        else:
            os.environ["GITHUB_STEP_SUMMARY"] = old_env


def test_scheduled_check_resume_clears_a_halt():
    tmp, conn, fake, r, _ = setup()
    db = str(Path(tmp.name) / "t.db")
    r.check(at_et("2026-11-17 09:00"))
    with settings(MAX_WEEKLY_RISK=1.0):
        assert r.check(at_et("2026-11-17 09:30")) == "halted"
    with fred([]), contextlib.redirect_stdout(io.StringIO()):
        assert scheduled_check.main(["--db", db], now=at_et("2026-11-17 10:00"), client=fake) == "halted"
        assert scheduled_check.main(["--db", db, "--resume"], now=at_et("2026-11-17 10:30"), client=fake) in ("traded", "no-trade")
        assert scheduled_check.main(["--db", db], now=at_et("2026-11-17 11:00"), client=fake) != "halted"


# ---------- the shadow replay still reproduces a v7 paper run ----------

def test_shadow_reproduces_a_v7_paper_run():
    from tests import test_shadow as ts_
    with settings(**V7):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            db, markets, candles, _ = ts_.recorded_paper_run(Path(tmp))
            c = __import__("sqlite3").connect(db)
            parts = c.execute("SELECT COUNT(*) FROM paper_orders WHERE parent_id IS NOT NULL").fetchone()[0]
            closed = c.execute("SELECT COUNT(*) FROM checks WHERE outcome = 'closed'").fetchone()[0]
            eod = c.execute("SELECT COUNT(*) FROM paper_orders WHERE status_note LIKE 'expired at end of trading hours%'").fetchone()[0]
            c.close()
            assert parts > 0 and closed > 0 and eod > 0          # partial fills, closed hours and 8 PM expiries all happened
            res, _ = ts_._shadow(db, markets, candles, Path(tmp) / "out")
            assert res["reproduction"]["match"], res["reproduction"]


def test_connection_test_is_read_only_and_reports_failures():
    import connection_test
    import pandas as pd_
    from tests.test_safety import RELEASE, ACTUAL
    from tests.fakes import FakeLive
    fake = FakeLive(RELEASE, ACTUAL, ACTUAL)

    def fetch(s):
        if s == config.TREASURY_10Y_SERIES:
            raise TimeoutError("read timed out")
        return pd_.DataFrame({"obs_date": ["2026-11-30"], "value": [7.16]})
    with contextlib.redirect_stdout(io.StringIO()):
        res = connection_test.main(fetch=fetch, client=fake)
    assert res[config.PMMS_SERIES].startswith("OK") and res[config.TREASURY_10Y_SERIES].startswith("FAIL")
    assert all(res[k].startswith("OK") for k in ("Kalshi market list", "Kalshi order book", "Kalshi trade data"))
    fake.fail = {"markets"}
    with contextlib.redirect_stdout(io.StringIO()):
        assert connection_test.main(fetch=fetch, client=fake)["Kalshi"].startswith("FAIL")
    src = Path(connection_test.__file__).read_text()
    for bad in ("connect(", "INSERT", "create_order", ".post(", "/portfolio"):
        assert bad not in src, bad                    # no database, no orders
