"""The faster backtest must give exactly the same answers as before.
Run all tests:  py -m tests.run_all"""
import sqlite3
import time

import numpy as np
import pandas as pd

import config
from bot import data_layer, sim
from bot.availability import PointInTimeData
from bot.estimate import current_estimate
from bot.fast_estimate import PointInTimeEstimator
from bot.kalshi_client import parse_candles, parse_orderbook
from bot.market_compare import get_candles, select_for_backtest, settled_weekly_markets
from bot.model import build_features, make_row
from tests.fakes import FakeKalshi, long_history_data
from pathlib import Path

GOLDEN = Path(__file__).parent / "golden"
LONG = long_history_data()


def _golden_dataset():
    p, d, t = LONG
    fk = FakeKalshi(p, start="2023-04-27", end="2023-06-29")
    mk = select_for_backtest(settled_weekly_markets(fk.all_markets("KX30YMORTW")), p)
    return mk, {m["ticker"]: parse_candles(fk.candles[m["ticker"]]) for m in mk}


def _original_build_features(pmms, daily, t10, k):
    """build_features as it was before the speed-up (every row since the first print)."""
    pmms = pmms.dropna().sort_index()
    rows = []
    for i in range(1, len(pmms)):
        rel, prev = pmms.index[i], pmms.index[i - 1]
        if (rel - prev).days > 8:
            continue
        rows.append(make_row(rel, prev, pmms.iloc[i], pmms.iloc[i - 1], daily, t10, k))
    df = pd.DataFrame(rows).set_index("release")
    return df[df.index >= pd.Timestamp(config.TRAIN_START) + pd.Timedelta(days=7)]


def _same_frame(a: pd.DataFrame, b: pd.DataFrame, where: str):
    assert list(a.columns) == list(b.columns), where
    assert len(a) == len(b), f"{where}: {len(a)} vs {len(b)} rows"
    for c in a.columns:
        x, y = a[c], b[c]
        xf, yf = pd.to_numeric(x, errors="coerce"), pd.to_numeric(y, errors="coerce")
        if xf.notna().any() or yf.notna().any():
            assert np.allclose(xf.to_numpy(float), yf.to_numpy(float), rtol=0, atol=1e-9, equal_nan=True), f"{where}.{c}"
        else:
            xs = [None if (v is None or (isinstance(v, float) and np.isnan(v))) else v for v in x]
            ys = [None if (v is None or (isinstance(v, float) and np.isnan(v))) else v for v in y]
            assert xs == ys, f"{where}.{c}"


def test_features_unchanged_with_decades_of_history():
    p, d, t = LONG
    for cut in ("2022-06-01", "2023-01-05", "2024-03-14", "2026-11-19"):
        for k in (1, 3, 7):
            a = _original_build_features(p[:cut], d[:cut], t[:cut], k)
            b = build_features(p[:cut], d[:cut], t[:cut], k)
            assert a.shape == b.shape and (a.empty or (a.index.equals(b.index) and
                                                       np.array_equal(a.to_numpy(), b.to_numpy(), equal_nan=True)))


def test_fast_estimator_equals_original_at_every_moment_checked():
    p, d, t = LONG
    pit = PointInTimeData(p, d, t)
    fast = PointInTimeEstimator()
    times = pd.date_range("2023-04-01", "2023-09-01", freq="5h", tz="UTC")
    rng = np.random.default_rng(1)
    check = set(rng.choice(len(times), 60, replace=False))
    compared = failed = 0
    for i, ts in enumerate(times):      # the fast one sees every moment in order, like the backtest
        snap = pit.as_of(int(ts.timestamp()))
        try:
            a, ea = fast(*snap), None
        except Exception as exc:
            a, ea = None, exc
        if i in check:
            try:
                b, eb = current_estimate(*snap), None
            except Exception as exc:
                b, eb = None, exc
            if ea or eb:
                assert type(ea) is type(eb) and str(ea) == str(eb)
                failed += 1
            else:
                assert a == b, (ts, a, b)
                compared += 1
    assert compared > 20 and failed > 5          # covers both before and after the model is eligible


def test_fast_price_lookups_match_the_table_versions():
    mk, candles = _golden_dataset()
    ex = sim.HistoricalExchange(mk, candles)
    rng = np.random.default_rng(2)
    for _ in range(300):
        m = mk[rng.integers(len(mk))]
        c = candles[m["ticker"]].sort_values("end_ts").reset_index(drop=True)
        now = int(c.end_ts.iloc[0] + rng.integers(-7200, int(c.end_ts.iloc[-1] - c.end_ts.iloc[0]) + 7200))
        ex.now_ts = now
        # order book: the old version filtered the table for the last hour ending by now (max 2 hours old)
        w = c[(c.end_ts <= now) & (c.end_ts > now - config.MAX_QUOTE_AGE_MINUTES * 60)]
        yes, no = [], []
        if len(w):
            r = w.iloc[-1]
            if pd.notna(r.yes_bid) and 0 < r.yes_bid < 1:
                yes = [[f"{r.yes_bid:.4f}", None]]
            if pd.notna(r.yes_ask) and 0 < r.yes_ask < 1:
                no = [[f"{1 - r.yes_ask:.4f}", None]]
        assert ex.orderbook(m["ticker"]) == {"orderbook_fp": {"yes_dollars": yes, "no_dollars": no}}
        # candles: the direct table equals the text round trip
        start = now - int(rng.integers(0, 3 * 86400))
        a = parse_candles(ex.candlesticks(m["series"], m["ticker"], start, now + 99999))
        b = ex.candle_frame(m["series"], m["ticker"], start, now + 99999)
        assert len(a) == len(b)
        if len(a):
            _same_frame(a.reset_index(drop=True), b.reset_index(drop=True), "candles")
        assert parse_orderbook(ex.orderbook(m["ticker"]))["bid"] == (float(yes[0][0]) if yes else None)


def test_skipping_ineligible_weeks_changes_nothing():
    mk, candles = _golden_dataset()
    p, d, t = LONG
    a = sim.run_simulation(mk, candles, p, d, t, skip_ineligible=True)
    b = sim.run_simulation(mk, candles, p, d, t, skip_ineligible=False)
    q_dec = ("SELECT ts, ticker, strike, p_model, bid, ask, action, reason, side, kind, price, contracts, edge, "
             "fee_estimate FROM decisions ORDER BY ts, rowid")
    q_ord = ("SELECT ticker, side, kind, price, contracts, fee_total, p_model, placed_ts, status, filled_ts, pnl "
             "FROM paper_orders ORDER BY id")
    for q in (q_dec, q_ord):
        _same_frame(pd.read_sql_query(q, a), pd.read_sql_query(q, b), q[:30])
    skipped = pd.read_sql_query("SELECT * FROM sim_weeks WHERE status LIKE 'skipped%'", a)
    assert len(skipped) >= 2
    # and the skipped weeks really were weeks the old way never traded in
    chk = pd.read_sql_query("SELECT ts, outcome FROM checks", b)
    for r in skipped.itertuples():
        win = chk[(chk.ts >= r.close_ts - 3 * 86400) & (chk.ts <= r.close_ts)]
        assert set(win.outcome) <= {"error", "no-data"}


def test_matches_the_previous_engine_exactly():
    """Reference outputs were produced by the previous (slow) engine on this exact dataset."""
    mk, candles = _golden_dataset()
    p, d, t = LONG
    variants = {"rules": {}, "optimistic": {"honor_pause": False, "fill_model": "optimistic"},
                "baseline": {"allow_post": False, "honor_pause": False}}
    fee = {"KX30YMORTW": {"fee_type": "quadratic", "fee_multiplier": 1}}
    cache = {}
    for name, kw in variants.items():
        conn = sim.run_simulation(mk, candles, p, d, t, estimate_cache=cache, fee_info=fee, **kw)
        dec = pd.read_sql_query("SELECT ts, ticker, strike, p_model, bid, ask, action, reason, side, kind, price, "
                                "contracts, edge, fee_estimate FROM decisions ORDER BY ts, rowid", conn)
        ords = pd.read_sql_query("SELECT event_ticker, ticker, strike, side, kind, price, contracts, fee, fee_total, "
                                 "p_model, estimate, sigma, bid, ask, placed_ts, status, status_note, filled_ts, result, "
                                 "pnl, week_key, expires_ts FROM paper_orders ORDER BY id", conn)
        _same_frame(pd.read_csv(GOLDEN / f"v5_{name}_decisions.csv.gz"), dec, f"{name} decisions")
        _same_frame(pd.read_csv(GOLDEN / f"v5_{name}_orders.csv.gz"), ords, f"{name} orders")


def test_each_week_is_reported_as_it_finishes():
    mk, candles = _golden_dataset()
    p, d, t = LONG
    seen = []
    conn = sim.run_simulation(mk, candles, p, d, t, honor_pause=False, on_week=seen.append)
    weeks = sorted({m["close_time"].tz_convert("America/New_York").date().isoformat() for m in mk})
    assert [s["week"] for s in seen] == weeks and [s["n"] for s in seen] == list(range(1, len(weeks) + 1))
    assert all(s["seconds"] >= 0 for s in seen)
    w = sim.weekly_results(conn, mk)
    assert abs(sum(s["profit"] for s in seen) - w.profit.sum()) < 1e-9
    assert (w.status == "skipped: model not eligible yet").sum() == sum(s["status"].startswith("skipped") for s in seen)


def test_saved_price_history_is_reused_without_downloading():
    mk, candles = _golden_dataset()

    class Counting:
        calls = 0

        def candlesticks(self, *a, **k):
            Counting.calls += 1
            return []
    conn = data_layer.connect(":memory:")
    m = dict(mk[0])
    conn.executemany("INSERT INTO kalshi_candles2 (ticker, end_ts, yes_bid, yes_ask) VALUES (?, ?, ?, ?)",
                     [(m["ticker"], int(r.end_ts), r.yes_bid, r.yes_ask) for r in candles[m["ticker"]].itertuples()])
    conn.execute("INSERT INTO kalshi_candles2_fetched VALUES (?, 'earlier run')", (m["ticker"],))
    got = get_candles(conn, Counting(), m, 0, 2 ** 40)
    assert Counting.calls == 0 and len(got) == len(candles[m["ticker"]])
    assert len(get_candles(conn, None, m, 0, 0)) == len(got)          # --offline: no client at all
