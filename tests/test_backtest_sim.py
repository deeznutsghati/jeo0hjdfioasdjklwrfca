"""Week-by-week backtest: no lookahead, correct accounting, same rules as the paper bot.
Run all tests:  py -m tests.run_all"""
import numpy as np
import pandas as pd

import config
from bot import sim
from bot.availability import PointInTimeData
from bot.kalshi_client import parse_candles
from bot.market_compare import select_for_backtest, settled_weekly_markets
from bot.risk import RiskManager
from tests.fakes import FakeKalshi, at_et, fake_data

PMMS, OB, T10 = fake_data()


def fake_history(n_weeks=5, seed=1):
    fk = FakeKalshi(PMMS, n_weeks=n_weeks, seed=seed)
    mk = select_for_backtest(settled_weekly_markets(fk.all_markets("KX30YMORTW")), PMMS)
    return mk, {m["ticker"]: parse_candles(fk.candles[m["ticker"]]) for m in mk}


def test_data_is_only_visible_after_publication():
    pit = PointInTimeData(PMMS, OB, T10)

    def thru(when):
        p, d, t = pit.as_of(int(at_et(when).timestamp()))
        return p.index[-1].date().isoformat(), d.index[-1].date().isoformat(), t.index[-1].date().isoformat()
    assert thru("2026-09-29 08:59") == ("2026-09-24", "2026-09-25", "2026-09-25")   # Mon data not out yet
    assert thru("2026-09-29 09:00") == ("2026-09-24", "2026-09-28", "2026-09-25")   # Mon daily rate out at 9 AM Tue
    assert thru("2026-09-29 18:00")[2] == "2026-09-28"                               # Mon Treasury out 6 PM Tue
    assert thru("2026-10-01 11:59")[0] == "2026-09-24"                               # PMMS not before noon
    assert thru("2026-10-01 12:00")[0] == "2026-10-01"
    assert thru("2026-11-26 10:00")[0] == "2026-11-25"                               # Thanksgiving: Wed release
    assert thru("2026-11-27 10:00")[1] == "2026-11-25"                               # Thu holiday: no new data Fri


def test_historical_exchange_never_shows_the_future():
    mk, candles = fake_history(2)
    ex = sim.HistoricalExchange(mk, candles)
    m = mk[0]
    close = m["close_time"]
    ex.set_time(close - pd.Timedelta(days=1))
    assert all(x["result"] == "" for x in ex.markets_by_tickers([m["ticker"]]))
    assert all(c["end_period_ts"] <= ex.now_ts for c in ex.candlesticks("KX30YMORTW", m["ticker"], 0, 2**40))
    assert any(x["ticker"] == m["ticker"] for x in ex.markets("KX30YMORTW"))
    ex.set_time(close + pd.Timedelta(minutes=1))
    assert not any(x["ticker"] == m["ticker"] for x in ex.markets("KX30YMORTW"))       # closed
    assert all(x["result"] == "" for x in ex.markets_by_tickers([m["ticker"]]))        # not settled yet
    ex.set_time(close + pd.Timedelta(hours=config.SIM_SETTLE_DELAY_HOURS))
    assert ex.markets_by_tickers([m["ticker"]])[0]["result"] in ("yes", "no")
    ex.set_time(close - pd.Timedelta(days=10))                                          # stale quotes are ignored
    assert ex.orderbook(m["ticker"])["orderbook_fp"] == {"yes_dollars": [], "no_dollars": []}


def test_changing_the_future_does_not_change_past_decisions():
    """Run the backtest, then rewrite every piece of data published after moment X
    (rates, prices, market results) and run it again. Every decision before X must be identical."""
    mk, candles = fake_history(5)
    closes = sorted({m["close_time"] for m in mk})
    X = int((closes[2] - pd.Timedelta(days=1)).timestamp())        # Wednesday of week 3

    a = sim.run_simulation(mk, candles, PMMS, OB, T10)

    pit = PointInTimeData(PMMS, OB, T10)
    pm, d, t = PMMS.copy(), OB.copy(), T10.copy()
    pm[pit.known["pmms"] > X] += 0.30
    d[pit.known["daily"] > X] -= 0.30
    t[pit.known["t10"] > X] += 0.30
    candles_b = {}
    for tk, c in candles.items():
        c = c.copy()
        late = c.end_ts > X
        for col in ("yes_bid", "yes_ask", "bid_high", "ask_low"):
            c.loc[late, col] = (1 - c.loc[late, col]).clip(0.01, 0.99)
        candles_b[tk] = c
    mk_b = []
    for m in mk:
        m = dict(m)
        if int(m["close_time"].timestamp()) + config.SIM_SETTLE_DELAY_HOURS * 3600 > X:
            m["result"] = "no" if m["result"] == "yes" else "yes"
        mk_b.append(m)
    b = sim.run_simulation(mk_b, candles_b, pm, d, t)

    def before(conn, sql):
        return pd.read_sql_query(sql, conn, params=(X,))
    dec = "SELECT ts, ticker, p_model, bid, ask, action, reason, side, kind, price, contracts FROM decisions WHERE ts < ? ORDER BY rowid"
    chk = "SELECT ts, outcome, estimate, sigma, bias_fix, event_ticker FROM checks WHERE ts < ? ORDER BY id"
    ords = ("SELECT ticker, side, kind, price, contracts, fee_total, placed_ts, p_model FROM paper_orders "
            "WHERE placed_ts < ? ORDER BY id")
    da, db = before(a, dec), before(b, dec)
    assert len(da) > 50
    pd.testing.assert_frame_equal(da, db)
    pd.testing.assert_frame_equal(before(a, chk), before(b, chk))
    pd.testing.assert_frame_equal(before(a, ords), before(b, ords))
    after = "SELECT COUNT(*) AS n FROM decisions WHERE ts >= ?"
    assert before(a, after).n[0] > 0 and not before(a, "SELECT p_model FROM decisions WHERE ts >= ? AND p_model IS NOT NULL"
                                                     ).equals(before(b, "SELECT p_model FROM decisions WHERE ts >= ? AND p_model IS NOT NULL"))


def test_backtest_obeys_the_same_rules_as_the_paper_bot():
    mk, candles = fake_history(5)
    conn = sim.run_simulation(mk, candles, PMMS, OB, T10, honor_pause=False)
    o = pd.read_sql_query("SELECT * FROM paper_orders", conn)
    assert len(o) > 0
    f = o[o.status == "filled"]
    # accounting: profit = payout - price - fee, on every fill
    win = np.where((f.side == "YES") == (f.result == "yes"), 1.0, 0.0)
    assert np.allclose((win - f.price) * f.contracts - f.fee_total, f.pnl)
    # no fill after its cutoff; no order placed inside the closing window
    assert (f.filled_ts <= f.expires_ts).all()
    assert (o.placed_ts < o.expires_ts - config.CANCEL_BUFFER_MINUTES * 60 + 1).all()
    # no limit orders on the day the market closes
    placed_day = pd.to_datetime(o.placed_ts, unit="s", utc=True).dt.tz_convert("America/New_York").dt.date.astype(str)
    assert not ((o.kind == "post") & (placed_day == o.week_key)).any()
    # weekly and per-strike caps
    risk = RiskManager(conn)
    for wk in o.week_key.unique():
        assert risk.violations(wk) == []
    # nothing left open at the end
    assert (o.status != "open").all()
    # weekly table balances
    w = sim.weekly_results(conn, mk)
    assert abs(w.profit.sum() - f.pnl.sum()) < 1e-9 and len(w) == 5


def test_taker_only_baseline_never_posts():
    mk, candles = fake_history(3)
    conn = sim.run_simulation(mk, candles, PMMS, OB, T10, allow_post=False, honor_pause=False)
    assert pd.read_sql_query("SELECT COUNT(*) n FROM paper_orders WHERE kind='post'", conn).n[0] == 0


def test_bootstrap_interval():
    lo, hi = sim.bootstrap_mean(np.array([1.0, -1.0, 2.0, -2.0, 0.5]))
    assert lo < 0.1 < hi
    lo, hi = sim.bootstrap_mean(np.array([1.0, 1.2, 0.8, 1.1, 0.9] * 4))
    assert 0.8 < lo < hi < 1.2
