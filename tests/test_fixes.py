"""Targeted tests for the four review fixes (Nov 23): fill evidence, backtest coverage,
fees on the actual order size and the series fee type, and consistent failure counting.
Run all tests:  py -m tests.run_all"""
import pandas as pd

import config
from bot import runner as runner_mod
from bot import sim
from bot.kalshi_client import parse_candles
from bot.market_compare import select_for_backtest, settled_weekly_markets
from bot.runner import Runner
from bot.strategy import FALLBACK_FEES, decide_with_reason, fees_from_series
from tests.fakes import FakeKalshi, at_et, fake_data
from tests.test_safety import count, quote_through, setup, trade_through

PMMS, OB, T10 = fake_data()
QUAD = fees_from_series({"fee_type": "quadratic", "fee_multiplier": 1})


def open_post(conn):
    return conn.execute("SELECT id, ticker, side, price, placed_ts, expires_ts FROM paper_orders "
                        "WHERE status='open' AND kind='post' LIMIT 1").fetchone()


# ---------- 1. fill evidence: trades vs quotes ----------

def test_quote_move_fills_only_in_optimistic_mode():
    for model, expect in (("conservative", "open"), ("optimistic", "filled")):
        tmp, conn, fake, r, _ = setup()
        r.fill_model = model
        r.check(at_et("2026-11-17 09:00"))
        oid, ticker, side, price, placed, exp = open_post(conn)
        fake.candles[ticker] = [quote_through(side, price, placed + 7200)]
        r.update_fills(at_et("2026-11-17 12:00"), None)
        assert conn.execute("SELECT status FROM paper_orders WHERE id=?", (oid,)).fetchone()[0] == expect, model


def test_trade_through_fills_in_both_modes_and_says_so():
    for model in ("conservative", "optimistic"):
        tmp, conn, fake, r, _ = setup()
        r.fill_model = model
        r.check(at_et("2026-11-17 09:00"))
        oid, ticker, side, price, placed, exp = open_post(conn)
        fake.candles[ticker] = [trade_through(side, price, placed + 7200)]
        r.update_fills(at_et("2026-11-17 12:00"), None)
        status, note = conn.execute("SELECT status, status_note FROM paper_orders WHERE id=?", (oid,)).fetchone()
        assert status == "filled" and "trade printed" in note


def test_crossed_book_is_a_fill_only_in_optimistic_mode():
    for model, expect in (("conservative", "open"), ("optimistic", "filled")):
        tmp, conn, fake, r, _ = setup()
        r.fill_model = model
        r.check(at_et("2026-11-17 09:00"))
        oid, ticker, side, price, placed, exp = open_post(conn)
        if side == "YES":
            fake.set_book(ticker, round(price - 0.10, 2), round(price - 0.01, 2))     # ask now below our bid
        else:
            fake.set_book(ticker, round(1 - price + 0.01, 2), round(1 - price + 0.10, 2))
        r.check(at_et("2026-11-17 09:30"))
        status = conn.execute("SELECT status FROM paper_orders WHERE id=?", (oid,)).fetchone()[0]
        if model == "optimistic":
            assert status == "filled"
        else:   # not filled; logged as a note (the order may then be repriced, which cancels it)
            assert status in ("open", "cancelled")
            assert conn.execute("SELECT COUNT(*) FROM decisions WHERE action='note' AND order_id=?", (oid,)).fetchone()[0] == 1


def test_backtest_conservative_fills_need_trades():
    fk = FakeKalshi(PMMS, n_weeks=4)
    mk = select_for_backtest(settled_weekly_markets(fk.all_markets("KX30YMORTW")), PMMS)
    candles = {m["ticker"]: parse_candles(fk.candles[m["ticker"]]) for m in mk}
    out = {}
    for model in ("conservative", "optimistic"):
        conn = sim.run_simulation(mk, candles, PMMS, OB, T10, honor_pause=False, fill_model=model)
        o = pd.read_sql_query("SELECT kind, status, status_note FROM paper_orders WHERE kind='post'", conn)
        out[model] = o
    cons, opt = out["conservative"], out["optimistic"]
    assert (cons.status == "filled").sum() > 0
    assert cons[cons.status == "filled"].status_note.str.contains("trade printed").all()
    assert (opt.status_note.str.contains("quote", na=False)).any()


# ---------- 2. backtest covers every strike the bot could pick ----------

def test_download_band_covers_every_possible_pick():
    assert config.SIM_CANDLE_BAND >= config.MAX_ESTIMATE_JUMP + config.STRIKE_RANGE
    prior = float(PMMS.loc["2026-11-12"])
    close = pd.Timestamp("2026-11-19 11:55", tz="America/New_York").tz_convert("UTC")
    ms = [{"ticker": f"T{k}", "event_ticker": "E", "series": "KX30YMORTW", "historical": False,
           "strike": round(prior + k / 100, 2), "strike_type": "greater", "open_time": close - pd.Timedelta(days=6),
           "close_time": close, "result": "no"} for k in range(-80, 81)]
    picked = {m["strike"] for m in select_for_backtest(ms, PMMS)}
    worst = prior + config.MAX_ESTIMATE_JUMP          # highest estimate the bot would still trade on
    for k in range(-10, 11):                            # every strike the bot could look at around it
        assert round(worst + k / 100, 2) in picked
        assert round(prior - config.MAX_ESTIMATE_JUMP + k / 100, 2) in picked


def test_coverage_report_flags_missing_history():
    fk = FakeKalshi(PMMS, n_weeks=3)
    mk = select_for_backtest(settled_weekly_markets(fk.all_markets("KX30YMORTW")), PMMS)
    candles = {m["ticker"]: parse_candles(fk.candles[m["ticker"]]) for m in mk}
    full = sim.run_simulation(mk, candles, PMMS, OB, T10, honor_pause=False)
    assert sim.coverage(full, candles)["not_downloaded"] == 0
    d = pd.read_sql_query("SELECT ticker FROM decisions WHERE action IN ('place','keep','skip')", full)
    drop = d.ticker.value_counts().index[0]           # a strike the bot actually looked at
    partial = {t: c for t, c in candles.items() if t != drop}
    gap = sim.run_simulation(mk, partial, PMMS, OB, T10, honor_pause=False)
    cv = sim.coverage(gap, partial)
    assert cv["not_downloaded"] > 0 and drop in cv["strikes_not_downloaded"]


# ---------- 3. fees: actual order size, real fee type ----------

def test_fee_schedule_from_kalshi_series_info():
    assert QUAD.maker_rate == 0 and QUAD.taker_rate == 0.07
    m = fees_from_series({"fee_type": "quadratic_with_maker_fees", "fee_multiplier": 1})
    assert m.maker_rate == 0.0175
    c = fees_from_series({"fee_type": "quadratic_with_combo_maker_fees", "fee_multiplier": 2})
    assert abs(c.maker_rate - 0.07) < 1e-12 and abs(c.taker_rate - 0.14) < 1e-12
    assert fees_from_series({}) == FALLBACK_FEES
    assert fees_from_series({"fee_type": "flat", "fee_multiplier": 1}).maker_rate == FALLBACK_FEES.maker_rate


def test_order_size_changes_the_decision():
    # At $0.50 the taker fee is 1.8c/contract for 10 contracts but 2c for 1 (rounded up per order).
    o10, _ = decide_with_reason(0.619, 0.47, 0.50, 10, QUAD)
    o1, _ = decide_with_reason(0.619, 0.47, 0.50, 1, QUAD)
    assert o10.kind == "take" and o1.kind == "post"


def test_runner_rechecks_with_the_actual_size():
    tmp, conn, fake, r, _ = setup()
    week = fake.close.tz_convert("America/New_York").date().isoformat()
    conn.execute("INSERT INTO paper_orders (event_ticker, ticker, side, kind, price, contracts, fee, placed_ts, status, "
                 "week_key, fee_total, client_order_id) VALUES ('X', 'X-T', 'YES', 'take', 0.50, 38, 0, 0, 'filled', ?, "
                 "0.48, 'pre')", (week,))
    conn.commit()     # $19.48 committed: only 1 more contract at $0.50 fits under $20
    want, _ = decide_with_reason(0.619, 0.47, 0.50, 10, QUAD)
    book = {"bid": 0.47, "ask": 0.50, "bid_size": 100.0, "ask_size": 100.0}
    order, n, reason = r._size(want, "", 0.619, book, QUAD, week, "NEW-T", False, None)
    assert n == 1 and order.kind == "post"                       # the 1-contract take no longer clears 10c
    assert 0.619 - order.price - order.fee >= config.MIN_EDGE_CENTS / 100 - 1e-9


def test_placed_orders_use_the_series_fee_type():
    tmp, conn, fake, r, _ = setup()
    r.check(at_et("2026-11-17 09:00"))
    posts = pd.read_sql_query("SELECT fee_total FROM paper_orders WHERE kind='post'", conn)
    takes = pd.read_sql_query("SELECT price, contracts, fee_total FROM paper_orders WHERE kind='take'", conn)
    assert len(posts) and (posts.fee_total == 0).all()           # quadratic series: no maker fee
    for t in takes.itertuples():
        assert abs(t.fee_total - QUAD.total(t.price, t.contracts, "take")) < 1e-9
    src = conn.execute("SELECT fee_source FROM checks ORDER BY id DESC LIMIT 1").fetchone()[0]
    assert "quadratic" in src


def test_series_info_failure_uses_fallback_and_counts():
    tmp, conn, fake, r, _ = setup()
    fake.fail = {"series"}
    r.check(at_et("2026-11-17 09:00"))
    src, fails = conn.execute("SELECT fee_source, api_failures FROM checks ORDER BY id DESC LIMIT 1").fetchone()
    assert src.startswith("fallback") and fails >= 1 and r.consecutive_errors == 1


# ---------- 4. every failed call counts toward the three-strikes rule ----------

def test_one_failing_strike_three_checks_in_a_row_cancels_everything():
    tmp, conn, fake, r, _ = setup()
    r.check(at_et("2026-11-17 09:00"))
    assert count(conn, "status='open'") > 1
    ticker = conn.execute("SELECT ticker FROM paper_orders WHERE status='open' LIMIT 1").fetchone()[0]
    fake.fail = {f"orderbook:{ticker}"}
    for i in range(config.MAX_CONSECUTIVE_ERRORS):
        r.check(at_et("2026-11-17 09:30") + pd.Timedelta(minutes=5 * i))
    assert r.consecutive_errors == config.MAX_CONSECUTIVE_ERRORS
    assert count(conn, "status='open'") == 0
    assert conn.execute("SELECT MIN(api_failures) FROM checks WHERE id > 1").fetchone()[0] >= 1


def test_a_clean_check_resets_the_count():
    tmp, conn, fake, r, _ = setup()
    r.check(at_et("2026-11-17 09:00"))
    fake.fail = {"candlesticks"}                       # fill checks fail (they start once an order is 1 hour old)
    r.check(at_et("2026-11-17 10:00"))
    r.check(at_et("2026-11-17 10:30"))
    assert r.consecutive_errors == 2 and count(conn, "status='open'") > 0
    fake.fail = set()
    r.check(at_et("2026-11-17 11:00"))
    assert r.consecutive_errors == 0


def test_settlement_and_market_list_failures_count():
    tmp, conn, fake, r, _ = setup()
    r.check(at_et("2026-11-17 09:00"))
    fake.fail = {"markets_by_tickers"}
    r.check(at_et("2026-11-17 09:30"))
    assert r.consecutive_errors == 1
    fake.fail = {"markets"}
    assert r.check(at_et("2026-11-17 10:00")) == "error" and r.consecutive_errors == 2


def test_fred_failure_counts():
    tmp, conn, fake, r, _ = setup()
    r.fetch_data = True
    old = runner_mod.update_all
    runner_mod.update_all = lambda conn: ["FRED OBMMIC30YF: simulated outage"]
    try:
        r.check(at_et("2026-11-17 09:00"))
    finally:
        runner_mod.update_all = old
    assert r.consecutive_errors == 1
    assert "FRED" in conn.execute("SELECT error FROM checks ORDER BY id DESC LIMIT 1").fetchone()[0]
