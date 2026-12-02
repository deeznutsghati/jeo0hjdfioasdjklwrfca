"""Tests for shadow_report.py (research only).

They build a realistic recorded paper run by driving the bot's real Runner in paper mode
through several simulated weeks: checks every 30 minutes, live-style order books with sizes and
several price levels, hourly trade data, Kalshi posting results 5 hours after close, three bot
starts (one mid-week after failed checks, one after the computer was off across the cutoff),
a Kalshi fee change, and failed FRED / market list / fee info / order book / trade data calls.
Then they check that the shadow script reproduces every recorded field exactly from those
recordings, never changes the database, never places orders, follows each strategy's rule,
and reports gaps and mismatches as UNVERIFIED instead of passing them or inventing data.
"""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import io
import json
import sqlite3
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import bot.runner as runner_mod
import config
import shadow_report as sr
from bot import data_layer
from bot.availability import PointInTimeData
from bot.fast_estimate import PointInTimeEstimator
from bot.model import actual_release_date, prob_above
from bot.runner import Runner
from bot.sim import HistoricalExchange
from tests.fakes import fake_data, save_series

ET = "America/New_York"
FAR_FUTURE = 2_000_000_000          # "now" for trade downloads in tests: every simulated market has closed
SETTLE_DELAY_H = 5                  # Kalshi posts results 5h after close here (the backtest assumes 2h)
FEES_BEFORE = {"fee_type": "quadratic", "fee_multiplier": 1}
FEES_AFTER = {"fee_type": "quadratic_with_maker_fees", "fee_multiplier": 1}


def _markets_and_candles(pmms, n_weeks=3, seed=7):
    """Weekly KX30YMORTW markets with hourly quotes that move, trades in some hours, and volume."""
    rng = np.random.default_rng(seed)
    markets, candles = [], {}
    for d, actual in pmms.iloc[-n_weeks - 1:-1].items():   # leave the last print as "next week"
        rel = actual_release_date(d)
        close = (rel + pd.Timedelta(hours=11, minutes=59)).tz_localize(ET).tz_convert("UTC")
        open_ = close - pd.Timedelta(days=6)
        hours = pd.date_range(open_.ceil("h"), close, freq="h")
        drift = np.cumsum(rng.normal(0, 0.008, len(hours)))
        view = actual + rng.normal(0, 0.03) + drift - drift[-1] * 0.7
        ev = f"KX30YMORTW-{rel:%y%b%d}".upper()
        for k in range(-10, 11):
            strike = round(round(actual, 2) + k * 0.01, 2)
            t = f"{ev}-T{strike:.2f}"
            p = np.array([prob_above(strike, v, 0.03) for v in view])
            half = rng.choice([0.01, 0.02, 0.03], size=len(hours))
            bid = np.clip(np.round(p - half, 2), 0.01, 0.98)
            ask = np.clip(np.round(p + half, 2), 0.02, 0.99)
            traded = rng.uniform(size=len(hours)) < 0.4
            candles[t] = pd.DataFrame({
                "end_ts": hours.as_unit("s").asi8.astype(np.int64), "yes_bid": bid, "yes_ask": ask,
                "bid_high": np.clip(bid + 0.02, 0.01, 0.99), "ask_low": np.clip(ask - 0.02, 0.01, 0.99),
                "trade_low": np.where(traded, np.clip(bid - 0.02, 0.01, 0.99), np.nan),
                "trade_high": np.where(traded, np.clip(ask + 0.02, 0.01, 0.99), np.nan),
                "volume": np.where(traded, rng.integers(1, 40, len(hours)), 0).astype(float)})
            markets.append({"ticker": t, "event_ticker": ev, "series": "KX30YMORTW", "historical": False,
                            "strike": strike, "strike_type": "greater", "open_time": open_, "close_time": close,
                            "result": "yes" if actual - strike > 0.005 else "no"})
    return markets, candles


class LiveLike:
    """Answers like Kalshi's live API (no candle_frame, so the bot uses its live code path),
    with order books that have sizes and several price levels. Calls named in `fail` raise."""

    def __init__(self, markets, candles):
        self.h = HistoricalExchange(markets, candles)
        self.fee_info = {"KX30YMORTW": dict(FEES_BEFORE)}
        self.fail: set[str] = set()

    def _f(self, label):
        if label in self.fail:
            raise ConnectionError(f"simulated outage ({label})")

    def set_time(self, t):
        self.h.set_time(t)

    def markets(self, series, status=None):
        self._f("markets")
        return self.h.markets(series, status)

    def orderbook(self, ticker):
        self._f(f"orderbook {ticker}")
        raw = self.h.orderbook(ticker)["orderbook_fp"]
        hr = self.h.now_ts // 3600
        size = lambda k: f"{3 + int(hashlib.md5(f'{ticker}|{hr}|{k}'.encode()).hexdigest(), 16) % 37:.2f}"
        yes = [[p, size(0)] for p, _ in raw["yes_dollars"]]
        no = [[p, size(1)] for p, _ in raw["no_dollars"]]
        if yes:
            yes = [[f"{max(0.01, float(yes[0][0]) - 0.01):.4f}", size(2)]] + yes     # a second, lower level
        if no:
            no = [[f"{max(0.01, float(no[0][0]) - 0.01):.4f}", size(3)]] + no
        return {"orderbook_fp": {"yes_dollars": yes, "no_dollars": no}}

    def candlesticks(self, series, ticker, start_ts, end_ts, interval=60, historical=False):
        self._f(f"candles {ticker}")
        out = self.h.candlesticks(series, ticker, start_ts, end_ts, interval, historical)
        for c in out:   # the live API also reports volume
            c["volume_fp"] = "1.00"
        return out

    def markets_by_tickers(self, tickers):
        self._f("settlement")
        out = []
        for t in tickers:
            if t in self.h.by_ticker:
                done = self.h.now_ts >= self.h._close_ts[t] + SETTLE_DELAY_H * 3600
                out.append(dict(self.h._raw_done[t] if done else self.h._raw_open[t]))
        return out

    def series(self, s):
        self._f("series")
        return dict(self.fee_info.get(s, {}))


class TradeSource:
    """What the shadow script downloads afterwards: the same hourly trade data, complete."""

    def __init__(self, markets, candles, empty=False):
        self.h = HistoricalExchange(markets, candles)
        self.h.set_time(pd.Timestamp("2030-01-01", tz="UTC"))
        self.calls = []
        self.empty = empty

    def candlesticks(self, series, ticker, start_ts, end_ts, interval=60, historical=False):
        self.calls.append(ticker)
        if self.empty:
            return []
        out = self.h.candlesticks(series, ticker, start_ts, end_ts, interval, historical)
        for c in out:
            c["volume_fp"] = "1.00"
        return out


def recorded_paper_run(folder: Path, n_weeks=3):
    """Runs the real bot in paper mode over simulated weeks; returns (db path, markets, candles, info)."""
    pmms, ob, t10 = fake_data()
    markets, candles = _markets_and_candles(pmms, n_weeks)
    db = folder / "bot.db"
    backups = folder / "backups"
    backups.mkdir()
    conn = data_layer.connect(db)
    save_series(conn, pmms, ob, t10)
    # Kalshi's market list, saved into the same database by the backtest
    conn.execute("CREATE TABLE IF NOT EXISTS kalshi_market_list (ticker TEXT PRIMARY KEY, series TEXT, json TEXT)")
    h = HistoricalExchange(markets, candles)
    conn.executemany("INSERT INTO kalshi_market_list VALUES (?, ?, ?)",
                     [(m["ticker"], m["series"], json.dumps(h._raw_done[m["ticker"]])) for m in markets])
    conn.commit()
    pit = PointInTimeData(pmms, ob, t10)
    est = PointInTimeEstimator()
    exch = LiveLike(markets, candles)
    fred = {"fail": False}
    info = {"starts": []}

    def start(t, fail=()):
        """What paper_trade.py does: back up (named with the UTC time), new Runner, close overdue orders."""
        (backups / f"bot-{t.tz_convert('UTC'):%Y%m%d-%H%M%S}.db").write_bytes(b"")
        r = Runner(conn, exch, mode="paper", fetch_data=True, quiet=True,
                   series_provider=lambda now: pit.as_of(int(now.timestamp())), estimator=est, honor_stop_file=False)
        exch.set_time(t)
        exch.fail = set(fail)
        try:
            r.sweep_expired(t)
        finally:
            exch.fail = set()
        info["starts"].append(t)
        return r

    def check(r, t, fail=(), fred_fail=False):
        exch.set_time(t)
        exch.fail, fred["fail"] = set(fail), fred_fail
        try:
            r.check(t)
        finally:
            exch.fail, fred["fail"] = set(), False

    orig_update = runner_mod.update_all
    runner_mod.update_all = lambda c: ["FRED OBMMIC30YF: simulated outage"] if fred["fail"] else []
    try:
        closes = sorted({m["close_time"] for m in markets})
        runner, off_done = None, False
        for w, close in enumerate(closes):
            cutoff = close - pd.Timedelta(minutes=config.NO_TRADE_FINAL_MINUTES + config.CANCEL_BUFFER_MINUTES)
            times = sorted(set(pd.date_range((close - pd.Timedelta(days=3, hours=2)).floor("30min"),
                                             close + pd.Timedelta(hours=SETTLE_DELAY_H + 1), freq="30min")) | {cutoff})
            if runner is None:
                runner = start(times[0] - pd.Timedelta(minutes=1))
            # The first week with open orders at 9 PM ET the night before close: the computer is off
            # from then until after close, so those orders are still open past their cutoff at restart.
            off_from = (close.tz_convert(ET).normalize() - pd.Timedelta(hours=3)).tz_convert("UTC")
            back = close + pd.Timedelta(hours=1, minutes=7)
            plan = iter(times)
            outage_done, off_now = w != 1, False
            for t in plan:
                if not off_done and t >= off_from and runner.open_orders():
                    off_done = off_now = True
                if off_now and t < back:
                    continue
                if off_now:
                    off_now = False
                    overdue = [o for o in runner.open_orders() if o["expires_ts"] <= int(back.timestamp())]
                    info["overdue_at_restart"] = len(overdue)
                    runner = start(back, fail={f"candles {overdue[0]['ticker']}"} if overdue else ())
                if not outage_done and t >= close - pd.Timedelta(days=2) and len(runner.open_orders()) >= 2:
                    outage_done = True
                    info["open_at_outage"] = len(runner.open_orders())
                    check(runner, t, fred_fail=True)                     # 1st failed check: FRED update
                    t2 = next(plan)
                    check(runner, t2, fail={"markets"})                  # 2nd: Kalshi market list
                    exch.fee_info["KX30YMORTW"] = dict(FEES_AFTER)        # Kalshi changes its fees
                    runner = start(t2 + pd.Timedelta(minutes=15))        # restart resets "failed in a row"
                    t3 = next(plan)
                    oo = runner.open_orders()
                    old = [o for o in oo if o["placed_ts"] + 3600 <= int(t3.timestamp())]
                    fail = {"series", f"orderbook {oo[0]['ticker']}"} | ({f"candles {old[-1]['ticker']}"} if old else set())
                    info["outage_fail"] = fail
                    check(runner, t3, fail=fail)                         # 3rd: fee info, one book, trade data
                    continue
                check(runner, t)
    finally:
        runner_mod.update_all = orig_update
    conn.close()
    return db, markets, candles, info


_CACHE = {}


def _recorded():
    if "run" not in _CACHE:
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        _CACHE["run"] = (tmp, *recorded_paper_run(Path(tmp.name)))
    return _CACHE["run"][1:4]


def _info():
    _recorded()
    return _CACHE["run"][4]


def _md5(p: Path) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def _shadow(db, markets, candles, out, offline=False, extra=()):
    source = TradeSource(markets, candles)
    orig = sr.load_trades

    def patched(rec, cache_path, client=None):
        return orig(rec, cache_path, None if offline else source, now=FAR_FUTURE)
    sr.load_trades = patched
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return sr.main(["--db", str(db), "--out", str(out)] + (["--offline"] if offline else []) + list(extra)), source
    finally:
        sr.load_trades = orig


def _clean():
    """One full shadow report on the untouched recording, shared by several tests."""
    if "clean" not in _CACHE:
        db, markets, candles = _recorded()
        before = _md5(db)
        files = _bot_files()
        out = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        res, _ = _shadow(db, markets, candles, out.name)
        _CACHE["clean"] = (res, out, before, files)
    return _CACHE["clean"]


def _copy(db, folder: Path, backups=True) -> Path:
    """A copy of the recording (and its startup backups) to tamper with."""
    folder.mkdir(parents=True, exist_ok=True)
    copy = folder / "bot.db"
    copy.write_bytes(Path(db).read_bytes())
    if backups:
        (folder / "backups").mkdir(exist_ok=True)
        for f in (Path(db).parent / "backups").glob("*.db"):
            (folder / "backups" / f.name).write_bytes(b"")
    return copy


def _rec_with(db, *sql) -> sr.Recorded:
    """Recorded data from an in-memory copy with the given SQL changes applied."""
    mem = sr.snapshot_database(db)
    for q in sql:
        mem.execute(q)
    mem.commit()
    rec = sr.Recorded(mem, Path(db).parent / "backups")
    mem.close()
    return rec


def _replay(rec, strategy="baseline", rule="trades"):
    _, markets, candles = _recorded()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        trades, _, cover = sr.load_trades(rec, Path(tmp) / "c.db", TradeSource(markets, candles), now=FAR_FUTURE)
    return sr.replay(rec, strategy, rule, trades, cover)


def _bot_files():
    return {p for p in config.ROOT.rglob("*") if p.is_file() and "__pycache__" not in p.parts}


# ---------------------------------------------------------------------------------------------
def test_recorded_run_is_realistic():
    db, _, _ = _recorded()
    info = _info()
    c = sqlite3.connect(db)
    kinds = dict(c.execute("SELECT kind, COUNT(*) FROM paper_orders GROUP BY kind").fetchall())
    filled = c.execute("SELECT COUNT(*) FROM paper_orders WHERE status='filled' AND kind='post'").fetchone()[0]
    settled = c.execute("SELECT COUNT(*) FROM paper_orders WHERE pnl IS NOT NULL").fetchone()[0]
    levels = c.execute("SELECT yes_levels FROM book_snapshots LIMIT 1").fetchone()[0]
    sources = {r[0] for r in c.execute("SELECT DISTINCT fee_source FROM checks WHERE fee_source IS NOT NULL")}
    startup = c.execute("SELECT reason FROM decisions WHERE check_id IS NULL").fetchall()
    fails = c.execute("SELECT error FROM checks WHERE api_failures > 0").fetchall()
    c.close()
    assert kinds.get("take", 0) > 0 and kinds.get("post", 0) > 0, kinds
    assert filled > 0 and settled > 0
    assert len(json.loads(levels)) >= 2   # several price levels with sizes, like the live API
    assert len(info["starts"]) == 3 and info["open_at_outage"] >= 2 and info["overdue_at_restart"] >= 1
    assert len(sources) == 3, sources     # Kalshi's fees before and after the change, and the fallback
    assert startup and any(r[0].startswith("expired at cutoff; could not check") for r in startup)
    text = " ".join(r[0] for r in fails)
    for label in ("FRED", "market list", "series info", "order book", "candles"):
        assert label in text, label


def test_shadow_reproduces_bot_exactly_and_leaves_database_unchanged():
    db, _, _ = _recorded()
    res, out, before, files = _clean()
    rep = res["reproduction"]
    assert rep["match"], rep
    assert rep["orders"]["bot"] > 10 and rep["decisions"]["bot"] > 100 and rep["checks"]["bot"] > 300
    written = {p.relative_to(out.name).parts[0] for p in Path(out.name).rglob("*") if p.is_file()}
    assert written <= {res["out_dir"].name, "kalshi_trades_cache.db", "frozen_spec.json"}, written
    assert _md5(db) == before, "the bot's database changed"
    assert _bot_files() == files, "files in the bot folder changed"
    assert res["rule_problems"] == {r: [] for r in sr.FILL_RULES}, res["rule_problems"]


def test_any_material_difference_breaks_the_match():
    """Fix 1: every financially significant field is compared, so a single changed value fails."""
    db, _, _ = _recorded()
    res, *_ = _clean()
    base = res["runs"][("baseline", "trades")][0]
    o = "(SELECT MIN(id) FROM paper_orders WHERE status = 'filled' AND kind = 'post' AND pnl IS NOT NULL)"
    take = "(SELECT MIN(id) FROM paper_orders WHERE kind = 'take')"
    skip = "(SELECT MIN(rowid) FROM decisions WHERE action = 'skip' AND p_model IS NOT NULL)"
    place = "(SELECT MIN(rowid) FROM decisions WHERE action = 'place')"
    chk = "(SELECT MAX(id) FROM checks WHERE committed IS NOT NULL)"
    cases = [
        ("orders", "fee_total", f"UPDATE paper_orders SET fee_total = fee_total + 0.01 WHERE id = {take}"),
        ("orders", "fee", f"UPDATE paper_orders SET fee = fee + 0.001 WHERE id = {take}"),
        ("orders", "p_model", f"UPDATE paper_orders SET p_model = p_model + 0.01 WHERE id = {o}"),
        ("orders", "bid", f"UPDATE paper_orders SET bid = bid + 0.01 WHERE id = {o}"),
        ("orders", "ask", f"UPDATE paper_orders SET ask = ask - 0.01 WHERE id = {take}"),
        ("orders", "result", f"UPDATE paper_orders SET result = CASE result WHEN 'yes' THEN 'no' ELSE 'yes' END WHERE id = {o}"),
        ("orders", "pnl", f"UPDATE paper_orders SET pnl = pnl + 0.01 WHERE id = {o}"),
        ("orders", "filled_ts", f"UPDATE paper_orders SET filled_ts = filled_ts + 3600 WHERE id = {o}"),
        ("orders", "strike_type", f"UPDATE paper_orders SET strike_type = 'greater_or_equal' WHERE id = {o}"),
        ("orders", "status_note", f"UPDATE paper_orders SET status_note = 'posted' WHERE id = {o}"),
        ("decisions", "p_model", f"UPDATE decisions SET p_model = p_model + 0.01 WHERE rowid = {skip}"),
        ("decisions", "bid", f"UPDATE decisions SET bid = bid + 0.01 WHERE rowid = {skip}"),
        ("decisions", "edge", f"UPDATE decisions SET edge = edge + 0.01 WHERE rowid = {place}"),
        ("decisions", "fee_estimate", f"UPDATE decisions SET fee_estimate = fee_estimate + 0.01 WHERE rowid = {place}"),
        ("decisions", "reason", f"UPDATE decisions SET reason = 'something else' WHERE rowid = {skip}"),
        ("checks", "balance", f"UPDATE checks SET balance = balance + 0.01 WHERE id = {chk}"),
        ("checks", "committed", f"UPDATE checks SET committed = committed + 0.01 WHERE id = {chk}"),
        ("checks", "fee_multiplier", f"UPDATE checks SET fee_multiplier = 2 WHERE id = {chk}"),
        ("checks", "fee_source", f"UPDATE checks SET fee_source = 'other' WHERE id = {chk}"),
        ("checks", "api_failures", f"UPDATE checks SET api_failures = api_failures + 1 WHERE id = {chk}"),
        ("checks", "estimate", f"UPDATE checks SET estimate = estimate + 0.0001 WHERE id = {chk}"),
        ("checks", "outcome", f"UPDATE checks SET outcome = 'no-trade' WHERE id = (SELECT MIN(id) FROM checks WHERE outcome = 'traded')"),
    ]
    assert sr.reproduction(_rec_with(db), base)["match"]
    for table, field, sql in cases:
        rep = sr.reproduction(_rec_with(db, sql), base)
        assert not rep["match"], (field, sql)
        assert field in rep[table]["fields"], (table, field, rep[table])
    rep = sr.reproduction(_rec_with(db, f"DELETE FROM decisions WHERE rowid = {skip}"), base)
    assert not rep["match"] and rep["decisions"]["bot"] == rep["decisions"]["shadow"] - 1


def test_missing_freddie_mac_print_is_unverified_not_matched():
    """Fix 2: no print in the database means the settlement can't be cross-checked."""
    db, _, _ = _recorded()
    clean = sr.settlement_check(_rec_with(db))
    n = clean["matched"]
    assert n > 0 and clean["MISMATCHED"] == 0 and clean["UNVERIFIED (no Freddie Mac print)"] == 0
    gone = sr.settlement_check(_rec_with(db, f"DELETE FROM observations WHERE series_id = '{config.PMMS_SERIES}' "
                                             f"AND obs_date >= '2026-10-01'"))
    assert gone["matched"] == 0 and gone["UNVERIFIED (no Freddie Mac print)"] == n, gone
    flip = sr.settlement_check(_rec_with(db, "UPDATE paper_orders SET result = CASE result WHEN 'yes' THEN 'no' "
                                             "ELSE 'yes' END WHERE id = (SELECT MIN(id) FROM paper_orders WHERE result IS NOT NULL)"))
    assert flip["MISMATCHED"] == 1 and flip["matched"] == n - 1


def test_settlement_timing_is_what_the_bot_saw():
    """Fix 3: results become available when the bot actually saw them (5h after close here), not at
    an assumed close + 2h. Weeks the bot never saw settle are labeled ASSUMED."""
    db, _, _ = _recorded()
    res, *_ = _clean()
    rec = res["rec"]
    for ev, e in rec.events.items():
        when, how = rec.settle_time(ev)
        assert how == "observed" and when >= e["close_ts"] + SETTLE_DELAY_H * 3600, (ev, when - e["close_ts"])
    assert not res["runs"][("baseline", "trades")][1].assumed_settlement
    rec2 = _rec_with(db, "DELETE FROM bot_log WHERE message LIKE 'Settled %'")
    assert all(rec2.settle_time(ev)[1] == "ASSUMED" for ev in rec2.events)
    conn, exch = _replay(rec2)
    assert exch.assumed_settlement == set(rec2.events)
    assert not sr.reproduction(rec2, conn)["match"]   # settling at close + 2h changes the recorded balances


def test_fees_come_from_each_check_not_the_last_one():
    """Fix 4: the fee schedule changed mid-run (and one check fell back); each check uses its own."""
    db, _, _ = _recorded()
    res, *_ = _clean()
    base = pd.read_sql_query("SELECT * FROM paper_orders WHERE kind = 'post'", res["runs"][("baseline", "trades")][0])
    restart = int(_info()["starts"][1].timestamp())
    assert (base[base.placed_ts < restart].fee_total == 0).all()          # no maker fee before the change
    assert (base[base.placed_ts > restart].fee_total > 0).any()           # maker fee after it
    last = pd.read_sql_query("SELECT fee_type, fee_multiplier, fee_source FROM checks WHERE fee_type IS NOT NULL "
                             "ORDER BY ts DESC LIMIT 1", sqlite3.connect(db)).iloc[0]
    rec_last = _rec_with(db, f"UPDATE checks SET fee_type = '{last.fee_type}', fee_multiplier = {last.fee_multiplier}, "
                             f"fee_source = '{last.fee_source}' WHERE fee_source IS NOT NULL")
    conn, _ = _replay(rec_last)                     # the old way: one fee schedule for the whole series
    assert not sr.reproduction(_rec_with(db), conn)["match"]


def test_restarts_and_failed_calls_are_replayed():
    """Fix 5: restarts reset the bot's in-memory state and run its startup cleanup; recorded
    failures repeat. Without the backup files the missing restart is reported."""
    db, _, _ = _recorded()
    res, *_ = _clean()
    rec = res["rec"]
    assert len(rec.startups) == 3 and "complete" in rec.restart_note, (rec.startups, rec.restart_note)
    assert rec.startup_fails
    assert sr.parse_failures("order book KX-1: TimeoutError: x; FRED DGS10: y; candles KX-2: E: z", 3) == \
        (["order book KX-1", "candles KX-2"], 1)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        copy = _copy(db, Path(tmp), backups=False)
        rec2 = _rec_with(copy)
        assert "NOT AVAILABLE" in rec2.restart_note
        assert len(rec2.startups) == 1                      # only the restart that left cleanup records
        conn, _ = _replay(rec2)
        assert not sr.reproduction(rec2, conn)["match"]     # the missed restart changes what happens


def test_trade_cache_never_marks_empty_or_partial_downloads_complete():
    """Fix 6."""
    _, markets, candles = _recorded()
    t = markets[0]["ticker"]
    ev = markets[0]["event_ticker"]
    close = int(markets[0]["close_time"].timestamp())
    rec = SimpleNamespace(tickers={t: {"event": ev}}, events={ev: {"first_check": close - 3 * 86400, "close_ts": close}})
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        cache = Path(tmp) / "cache.db"
        frames, status, cover = sr.load_trades(rec, cache, TradeSource(markets, candles, empty=True), now=FAR_FUTURE)
        assert status[t].startswith("missing") and t not in frames and cover.get(t, 0) == 0
        # before the market closed: partial, kept, and refreshed next time
        frames, status, cover = sr.load_trades(rec, cache, TradeSource(markets, candles), now=close - 86400)
        assert status[t].startswith("partial") and cover[t] == close - 86400
        n_partial = len(frames[t])
        ex = sr.RecordedExchange(SimpleNamespace(snaps=pd.DataFrame(columns=["ticker"])), "trades", frames, cover)
        ex.now_ts = close
        ex.candle_frame("KX30YMORTW", t, 0, close)
        assert t in ex.incomplete_trade                     # data used past what was downloaded: flagged
        # after close, an empty answer doesn't erase or complete anything
        frames, status, _ = sr.load_trades(rec, cache, TradeSource(markets, candles, empty=True), now=FAR_FUTURE)
        assert "no trade data" in status[t] and "partial" in status[t] and len(frames[t]) == n_partial
        # a full answer after close completes it, keeping every row
        frames, status, cover = sr.load_trades(rec, cache, TradeSource(markets, candles), now=FAR_FUTURE)
        assert status[t] == "complete" and cover[t] == sr.INF and len(frames[t]) >= n_partial
        src = TradeSource(markets, candles, empty=True)
        frames, status, _ = sr.load_trades(rec, cache, src, now=FAR_FUTURE)
        assert status[t] == "complete (cached)" and src.calls == []


def test_market_details_and_opportunities_are_checked():
    """Fix 7: the strikes the shadow sees match the bot's, and missing market details are reported."""
    db, _, _ = _recorded()
    res, *_ = _clean()
    opp, meta = res["opportunities"], res["metadata"]
    assert opp["checks where the bot looked at strikes"] > 100 and opp["checks where the strikes differ"] == 0
    assert meta["strike type from Kalshi's list"] == len(res["rec"].tickers) and meta["close time differs from Kalshi's list"] == 0
    rec = _rec_with(db, "DROP TABLE kalshi_market_list")
    m = sr.metadata_check(rec)
    assert m["strike type from Kalshi's list"] == 0 and m["ASSUMED 'above X' (not recorded)"] > 0
    ties = [t for t, x in rec.tickers.items() if x["type_source"].startswith("ASSUMED")
            and abs(rec.pmms_by_release[pd.Timestamp(rec.events[x["event"]]["release"]).date()] - x["strike"]) < 1e-9]
    assert ties and all(rec.pmms_result(t) is None for t in ties)   # exactly at the strike: type matters, so unknown
    t0 = next(iter(res["rec"].tickers))
    rec = _rec_with(db, f"UPDATE kalshi_market_list SET json = json_set(json, '$.close_time', '2020-01-01T00:00:00+00:00') "
                        f"WHERE ticker = '{t0}'")
    assert sr.metadata_check(rec)["close time differs from Kalshi's list"] == 1
    rec = _rec_with(db)
    busy = rec.decisions[rec.decisions.action == "place"].ticker.iat[0]
    del rec.tickers[busy]                                   # a strike the shadow can't see
    conn, _ = _replay(rec)
    assert sr.opportunities(rec, conn)["checks where the strikes differ"] > 0


def test_fill_rule_names_and_no_bounds_statement():
    """Fix 8."""
    res, *_ = _clean()
    assert "zero_maker_fill" in sr.FILL_RULES and "takes_only" not in inspect.getsource(sr)
    report = (res["out_dir"] / "report.txt").read_text(encoding="utf-8")
    assert sr.NOT_BOUNDS in report and "guaranteed lower or upper bound" in sr.NOT_BOUNDS


def test_ids_include_code_and_settings_and_changes_are_flagged():
    """Fix 9 (ids)."""
    res, *_ = _clean()
    ids = res["ids"]
    assert set(ids) == {"spec_id", "code_id", "config_id"} and ids["code_id"] == sr.code_id()
    report = (res["out_dir"] / "report.txt").read_text(encoding="utf-8")
    assert all(v in report for v in ids.values())
    old = config.MIN_EDGE_CENTS
    try:
        config.MIN_EDGE_CENTS = old + 1
        assert sr.config_id() != ids["config_id"]
    finally:
        config.MIN_EDGE_CENTS = old
    assert sr.config_id() == ids["config_id"]
    names = {p.name for p in sr.code_files()}
    assert {"shadow_report.py", "runner.py", "strategy.py", "config.py"} <= names
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        assert sr.freeze_record(Path(tmp), ids) is None
        assert sr.freeze_record(Path(tmp), ids) is None
        warn = sr.freeze_record(Path(tmp), dict(ids, code_id="different"))
        assert warn and "code_id" in warn


def test_comparisons_are_unverified_when_checks_fail():
    """Fix 9 (labels): a failed reproduction, or missing trade data, labels the comparisons UNVERIFIED."""
    db, markets, candles = _recorded()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        res, _ = _shadow(db, markets, candles, Path(tmp) / "off", offline=True)
        p = res["rule_problems"]
        # the bot's own fill rule needs the trade data, so even the baseline can't be reproduced offline
        assert not res["reproduction"]["match"]
        assert all(any("does not reproduce" in x for x in v) for v in p.values())
        assert any("trade data" in x for x in p["trades"]) and any("trade data" in x for x in p["trades_or_quotes"])
        assert not any("trade data" in x for x in p["zero_maker_fill"])
        report = (res["out_dir"] / "report.txt").read_text(encoding="utf-8")
        assert "zero_maker_fill   UNVERIFIED" in report and "offline" in report.lower()
        w = res["weekly"]
        assert set(w[w["fill rule"] == "trades"].verification) == {"UNVERIFIED"}

        copy = _copy(db, Path(tmp) / "bad")
        c = sqlite3.connect(copy)
        c.execute("UPDATE checks SET balance = balance + 0.01 WHERE id = (SELECT MAX(id) FROM checks)")
        c.commit()
        c.close()
        res, _ = _shadow(copy, markets, candles, Path(tmp) / "out")
        assert not res["reproduction"]["match"]
        assert all(any("does not reproduce" in x for x in v) for v in res["rule_problems"].values())
        assert set(res["weekly"].verification) == {"UNVERIFIED"}
        assert "NO MATCH" in (res["out_dir"] / "report.txt").read_text(encoding="utf-8")


def test_reading_in_the_middle_of_a_check_is_flagged():
    db, markets, candles = _recorded()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        copy = _copy(db, Path(tmp) / "a")
        c = sqlite3.connect(copy)
        c.execute("INSERT INTO checks (ts, mode, outcome) VALUES (?, 'paper', 'running')", (int(time.time()),))
        c.commit()
        mem, note = sr.snapshot_between_checks(copy, wait_s=0)
        mem.close()
        assert note and "middle of a check" in note
        c.execute("UPDATE checks SET ts = ts - 3600 WHERE outcome = 'running'")     # an old one that never finished
        c.commit()
        c.close()
        mem, note = sr.snapshot_between_checks(copy, wait_s=0)
        mem.close()
        assert note is None
        assert len(sr.Recorded(sr.snapshot_database(copy)).unfinished) == 1


def test_reading_works_while_the_bot_writes():
    db, _, _ = _recorded()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        copy = Path(tmp) / "bot.db"
        copy.write_bytes(Path(db).read_bytes())
        writer = sqlite3.connect(copy)
        writer.execute("BEGIN")
        writer.execute("INSERT INTO bot_log VALUES ('x', 'bot is mid-write')")   # uncommitted write in progress
        mem = sr.snapshot_database(copy)
        n = mem.execute("SELECT COUNT(*) FROM bot_log WHERE message = 'bot is mid-write'").fetchone()[0]
        writer.rollback()
        writer.close()
        mem.close()
        assert n == 0   # a consistent snapshot: never half-written data


def test_database_is_opened_read_only():
    db, _, _ = _recorded()
    ro = sqlite3.connect(Path(db).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        ro.execute("INSERT INTO bot_log VALUES ('x', 'y')")
        raise AssertionError("write was allowed")
    except sqlite3.OperationalError:
        pass
    finally:
        ro.close()
    src = inspect.getsource(sr.snapshot_database)
    assert "mode=ro" in src


def test_no_order_can_be_sent():
    exch_methods = {m for m in dir(sr.RecordedExchange) if not m.startswith("_")}
    assert not {m for m in exch_methods if any(w in m.lower() for w in ("order", "cancel", "amend", "create", "submit"))} \
        - {"orderbook"}, exch_methods
    import bot.kalshi_client as kc
    code = inspect.getsource(kc) + inspect.getsource(sr)
    for bad in ("session.post", "requests.post", ".delete(", "/portfolio/orders", "create_order"):
        assert bad not in code, bad
    assert config.PAPER_MODE


def test_each_strategy_follows_its_rule():
    res, *_ = _clean()
    runs = res["runs"]
    for rule in sr.FILL_RULES:
        o = pd.read_sql_query("SELECT * FROM paper_orders", runs[("taker_only", rule)][0])
        assert (o.kind == "take").all()
        o = pd.read_sql_query("SELECT * FROM paper_orders", runs[("no_2day_posts", rule)][0])
        days = [(pd.Timestamp(w).date() - pd.Timestamp(int(t), unit="s", tz="UTC").tz_convert(ET).date()).days
                for w, t in zip(o.week_key, o.placed_ts)]
        assert not any(k == "post" and d >= 2 for k, d in zip(o.kind, days))
        o = pd.read_sql_query("SELECT * FROM paper_orders", runs[("no_longshots", rule)][0])
        side_p = np.where(o.side == "YES", o.p_model, 1 - o.p_model)
        assert (side_p >= 0.5).all()
    base = pd.read_sql_query("SELECT * FROM paper_orders", runs[("baseline", "trades")][0])
    days = [(pd.Timestamp(w).date() - pd.Timestamp(int(t), unit="s", tz="UTC").tz_convert(ET).date()).days
            for w, t in zip(base.week_key, base.placed_ts)]
    side_p = np.where(base.side == "YES", base.p_model, 1 - base.p_model)
    assert (base.kind == "post").any() and any(d >= 2 for d in days) and (side_p < 0.5).any(), \
        "the test data should give every rule something to remove"
    o = pd.read_sql_query("SELECT * FROM paper_orders WHERE kind='post'", runs[("baseline", "zero_maker_fill")][0])
    assert len(o) and (o.status != "filled").all()      # zero_maker_fill: posted orders never fill


def test_missing_snapshots_are_reported_not_invented():
    db, markets, candles = _recorded()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        copy = _copy(db, Path(tmp))
        c = sqlite3.connect(copy)
        gone = c.execute("SELECT check_id, ticker FROM book_snapshots ORDER BY check_id LIMIT 40 OFFSET 200").fetchall()
        for cid, t in gone:
            c.execute("DELETE FROM book_snapshots WHERE check_id = ? AND ticker = ?", (cid, t))
        c.commit()
        c.close()
        res, _ = _shadow(copy, markets, candles, Path(tmp) / "out")
        conn, exch = res["runs"][("baseline", "trades")]
        missing = {(t, w) for _, t, w in exch.missing}
        assert {t for _, t in gone} <= {t for t, _ in missing}
        d = pd.read_sql_query("SELECT * FROM decisions", conn)
        gone_ts = pd.read_sql_query("SELECT id, ts FROM checks", sqlite3.connect(copy)).set_index("id").ts.to_dict()
        for cid, t in gone[:10]:
            rows = d[(d.ticker == t) & (d.ts == gone_ts[cid])]
            assert (rows.action.isin(["skip", "cancel"])).all() and not (rows.action == "place").any()
        assert not res["reproduction"]["match"]     # and the report says the replay no longer matches


def test_offline_marks_trade_fills_unavailable():
    db, markets, candles = _recorded()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as out:
        res, source = _shadow(db, markets, candles, out, offline=True)
        assert source.calls == []                    # no download when offline
        assert all(s.startswith("missing") for s in res["trade_status"].values())
        conn, exch = res["runs"][("baseline", "trades")]
        assert exch.no_trade_data                      # posted orders' fills flagged as uncheckable
        o = pd.read_sql_query("SELECT * FROM paper_orders WHERE kind='post'", conn)
        assert (o.status != "filled").all()            # nothing assumed to fill without the data


def test_unknown_results_stay_pending():
    """No result seen by the bot and no Freddie Mac print: no profit is counted and it's labeled."""
    db, _, _ = _recorded()
    rec = _rec_with(db)
    last = max(rec.events, key=lambda e: rec.events[e]["close_ts"])
    rel = rec.events[last]["release"]
    rec = _rec_with(db,
                    f"DELETE FROM observations WHERE series_id = '{config.PMMS_SERIES}' AND obs_date >= "
                    f"'{(pd.Timestamp(rel) - pd.Timedelta(days=1)).date()}'",
                    f"UPDATE paper_orders SET result = NULL, pnl = NULL WHERE event_ticker = '{last}'",
                    f"DELETE FROM bot_log WHERE message LIKE 'Settled {last}%'")
    conn, exch = _replay(rec)
    w = sr.weekly(conn, rec, "baseline")
    row = w[w.week == sr.et(rec.events[last]["close_ts"]).date().isoformat()].iloc[0]
    assert row.status == "PENDING" and np.isnan(row.profit)
    assert exch.unknown_results and (w[w.status == "settled"].profit.notna()).all()


def test_no_lookahead_in_trade_data():
    db, _, candles = _recorded()
    mem = sr.snapshot_database(db)
    rec = sr.Recorded(mem)
    trades = {t: pd.DataFrame(c) for t, c in candles.items()}
    ex = sr.RecordedExchange(rec, "trades_or_quotes", trades)
    row = next(rec.checks.iloc[[len(rec.checks) // 2]].itertuples())
    ex.set_check(row)
    t = next(iter(rec.tickers))
    f = ex.candle_frame("KX30YMORTW", t, 0, 10 ** 12)
    assert (f.end_ts <= row.ts).all() and len(f) > 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            t0 = time.time()
            fn()
            print(f"PASS {name} ({time.time() - t0:.1f}s)")
