"""Week-by-week trading backtest.

Replays Kalshi's hourly price history through the SAME Runner class the paper bot
uses, so orders, positions, the $20/week and $5/strike limits, the balance and the
pause rule, the 15-minute cutoff, release-day rules and fees all behave the same.

What the replay can see at each hour:
  - Market list: only markets open at that moment. Results are hidden until
    SIM_SETTLE_DELAY_HOURS after close.
  - Order book: the best bid/ask at the end of that hour's candle, if it's at most
    MAX_QUOTE_AGE_MINUTES old. No sizes (history doesn't have them).
  - Rate data: only values public by that moment (bot/availability.py assumptions).
  - Candles for fill checks: only hours that have already ended.

Assumptions that can't be checked from history (see the report):
  - A posted order fills if a later full hour's prices went strictly through our
    price. Queue position and size are unknown.
  - A taken order fills at the quoted price for up to SIM_ASSUMED_DEPTH contracts.
  - The bot checks once an hour on the hour (the paper bot checks every 30 minutes).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from bot import data_layer
from bot.availability import PointInTimeData
from bot.runner import Runner

ET = "America/New_York"


def _ts(t) -> int:
    return int(pd.Timestamp(t).timestamp())


class HistoricalExchange:
    """Answers the same calls as KalshiClient, but from history, as of `now`.
    Lookups use pre-sorted arrays (binary search) instead of filtering tables on every call;
    the answers are exactly what the table-filtering version returned."""

    def __init__(self, markets: list[dict], candles: dict[str, pd.DataFrame], fee_info: dict | None = None):
        self.fee_info = fee_info or {}   # series -> Kalshi series info (fee_type, fee_multiplier)
        self.markets_ = markets
        self.by_ticker = {m["ticker"]: m for m in markets}
        self._raw_open = {m["ticker"]: self._raw(m, False) for m in markets}
        self._raw_done = {m["ticker"]: self._raw(m, True) for m in markets}
        self._close_ts = {m["ticker"]: _ts(m["close_time"]) for m in markets}
        self._series: dict[str, tuple] = {}
        for series in {m["series"] for m in markets}:
            ms = [m for m in markets if m["series"] == series]
            opens = np.array([-(2 ** 62) if pd.isna(m["open_time"]) else _ts(m["open_time"]) for m in ms], dtype=np.int64)
            closes = np.array([_ts(m["close_time"]) for m in ms], dtype=np.int64)
            self._series[series] = (opens, closes, [m["ticker"] for m in ms])
        self.candles = {}
        self._arr = {}
        for t, c in candles.items():
            c = c.sort_values("end_ts").reset_index(drop=True)
            self.candles[t] = c
            self._arr[t] = {col: c[col].to_numpy(dtype=float) for col in
                            ("yes_bid", "yes_ask", "bid_high", "ask_low", "trade_low", "trade_high")}
            self._arr[t]["end_ts"] = c["end_ts"].to_numpy(dtype=np.int64)
        self.now_ts = 0

    def set_time(self, now) -> None:
        self.now_ts = _ts(now)

    def _raw(self, m: dict, with_result: bool) -> dict:
        return {"ticker": m["ticker"], "event_ticker": m["event_ticker"], "floor_strike": m["strike"],
                "strike_type": m["strike_type"], "open_time": m["open_time"].isoformat() if pd.notna(m["open_time"]) else None,
                "close_time": m["close_time"].isoformat(), "result": m["result"] if with_result else ""}

    def markets(self, series: str, status: str | None = None) -> list[dict]:
        if series not in self._series:
            return []
        opens, closes, tickers = self._series[series]
        live = np.flatnonzero((opens <= self.now_ts) & (self.now_ts < closes))
        return [dict(self._raw_open[tickers[i]]) for i in live]

    def orderbook(self, ticker: str) -> dict:
        a = self._arr.get(ticker)
        yes, no = [], []
        if a is not None and len(a["end_ts"]):
            i = int(np.searchsorted(a["end_ts"], self.now_ts, side="right")) - 1     # last hour ending by now
            if i >= 0 and a["end_ts"][i] > self.now_ts - config.MAX_QUOTE_AGE_MINUTES * 60:
                bid, ask = a["yes_bid"][i], a["yes_ask"][i]
                if not np.isnan(bid) and 0 < bid < 1:
                    yes = [[f"{bid:.4f}", None]]
                if not np.isnan(ask) and 0 < ask < 1:
                    no = [[f"{1 - ask:.4f}", None]]
        return {"orderbook_fp": {"yes_dollars": yes, "no_dollars": no}}

    def _window(self, ticker, start_ts, end_ts):
        a = self._arr.get(ticker)
        if a is None:
            return None, 0, 0
        upto = min(int(end_ts), self.now_ts)
        lo = int(np.searchsorted(a["end_ts"], int(start_ts), side="left"))
        hi = int(np.searchsorted(a["end_ts"], upto, side="right"))
        return a, lo, hi

    def candlesticks(self, series, ticker, start_ts, end_ts, interval=60, historical=False) -> list[dict]:
        a, lo, hi = self._window(ticker, start_ts, end_ts)
        if a is None:
            return []

        def d(x):
            return None if np.isnan(x) else f"{x:.4f}"
        return [{"end_period_ts": int(a["end_ts"][i]),
                 "yes_bid": {"close_dollars": d(a["yes_bid"][i]), "high_dollars": d(a["bid_high"][i])},
                 "yes_ask": {"close_dollars": d(a["yes_ask"][i]), "low_dollars": d(a["ask_low"][i])},
                 "price": {"low_dollars": d(a["trade_low"][i]), "high_dollars": d(a["trade_high"][i]), "close_dollars": None},
                 "volume_fp": None} for i in range(lo, hi)]

    def candle_frame(self, series, ticker, start_ts, end_ts) -> pd.DataFrame:
        """Same rows and values as parse_candles(candlesticks(...)), without the text round trip.
        Prices are rounded to 4 decimals exactly as the text round trip does."""
        from bot.kalshi_client import CANDLE_COLUMNS
        a, lo, hi = self._window(ticker, start_ts, end_ts)
        if a is None or hi <= lo:
            return pd.DataFrame(columns=CANDLE_COLUMNS)
        out = {"end_ts": a["end_ts"][lo:hi]}
        for col in ("yes_bid", "yes_ask", "bid_high", "ask_low", "trade_low", "trade_high"):
            v = a[col][lo:hi]
            out[col] = np.array([np.nan if np.isnan(x) else float(f"{x:.4f}") for x in v])
        out["volume"] = np.full(hi - lo, np.nan)
        return pd.DataFrame(out, columns=CANDLE_COLUMNS)

    def markets_by_tickers(self, tickers: list[str]) -> list[dict]:
        out = []
        for t in tickers:
            if t in self.by_ticker:
                done = self.now_ts >= self._close_ts[t] + config.SIM_SETTLE_DELAY_HOURS * 3600
                out.append(dict(self._raw_done[t] if done else self._raw_open[t]))
        return out

    def series(self, series_ticker: str) -> dict:
        return self.fee_info.get(series_ticker, {})


def week_steps(close: pd.Timestamp) -> list[pd.Timestamp]:
    """Check times for one weekly market: every hour from the trading window's start,
    the pre-cutoff cancel time, and once after settlement."""
    start = (close - pd.Timedelta(days=config.TRADE_DAYS_BEFORE_CLOSE)).ceil("h")
    hours = list(pd.date_range(start, close, freq="h", inclusive="left"))
    cutoff = close - pd.Timedelta(minutes=config.NO_TRADE_FINAL_MINUTES + config.CANCEL_BUFFER_MINUTES)
    settle = close + pd.Timedelta(hours=config.SIM_SETTLE_DELAY_HOURS, minutes=1)
    return sorted(set(hours) | {cutoff, settle})


def _finite(*xs) -> bool:
    import math
    return all(x is not None and isinstance(x, (int, float)) and math.isfinite(x) for x in xs)


def _fingerprint(pmms, daily, t10) -> tuple:
    return tuple((len(s), s.index[0] if len(s) else None, s.index[-1] if len(s) else None,
                  float(s.iloc[-1]) if len(s) else None) for s in (pmms, daily, t10))


def run_simulation(markets: list[dict], candles: dict[str, pd.DataFrame], pmms, daily, t10, *,
                   allow_post: bool = True, honor_pause: bool = True, estimate_cache: dict | None = None,
                   fill_model: str = "conservative", fee_info: dict | None = None, progress: bool = False,
                   on_week=None, skip_ineligible: bool = True):
    """Returns an in-memory database with the full paper ledger, checks, decisions and books.

    estimate_cache: pass the same dict to several replays of the same data to reuse estimates.
    on_week(info): called after each week with that week's results (for live progress).
    skip_ineligible: skip a week only if the model could not produce a valid estimate at ANY
      of that week's check times (so the bot could not have traded). Results are identical
      to replaying it; it just saves time."""
    import time
    from bot.fast_estimate import PointInTimeEstimator

    conn = data_layer.connect(":memory:")
    conn.execute("CREATE TABLE sim_weeks (week_key TEXT, event_ticker TEXT, close_ts INTEGER, status TEXT, seconds REAL)")
    pit = PointInTimeData(pmms, daily, t10)
    cache = estimate_cache if estimate_cache is not None else {}
    fp = _fingerprint(pmms, daily, t10)
    if cache.get("fingerprint") != fp:
        cache.clear()
        cache["fingerprint"] = fp
        cache["estimator"] = PointInTimeEstimator()
    estimator = cache["estimator"]

    def provider(now):
        return pit.as_of(_ts(now))

    exch = HistoricalExchange(markets, candles, fee_info)
    runner = Runner(conn, exch, mode="backtest", fetch_data=False, quiet=True, series_provider=provider,
                    estimator=estimator, honor_stop_file=False, assumed_depth=config.SIM_ASSUMED_DEPTH,
                    allow_post=allow_post, honor_pause=honor_pause, fill_model=fill_model,
                    trading_hours=None, volume_cap=False)   # history has no volume; checks run around the clock

    def eligible(steps) -> bool:
        for t in steps:
            p, d, tt = pit.as_of(_ts(t))
            if len(p) < 60 or len(d) < 60:
                continue
            try:
                e = estimator(p, d, tt)
            except Exception:
                continue
            if _finite(e["estimate"], e["sigma"]) and e["sigma"] > 0:
                return True
        return False

    events: dict[str, pd.Timestamp] = {}
    for m in markets:
        events[m["event_ticker"]] = min(events.get(m["event_ticker"], m["close_time"]), m["close_time"])
    ordered = sorted(events.items(), key=lambda kv: kv[1])
    for i, (event, close) in enumerate(ordered, 1):
        t0 = time.time()
        steps = week_steps(close)
        week_key = close.tz_convert(ET).date().isoformat()
        if skip_ineligible and not eligible(steps):
            status = "skipped: model not eligible yet"
        else:
            for t in steps:
                exch.set_time(t)
                runner.check(t)
            status = "replayed"
        secs = time.time() - t0
        conn.execute("INSERT INTO sim_weeks VALUES (?, ?, ?, ?, ?)", (week_key, event, _ts(close), status, secs))
        conn.commit()
        if on_week is not None:
            o = conn.execute("SELECT COUNT(*), SUM(status = 'filled'), COALESCE(SUM(pnl), 0) FROM paper_orders "
                             "WHERE week_key = ?", (week_key,)).fetchone()
            on_week({"n": i, "of": len(ordered), "week": week_key, "event": event, "status": status,
                     "orders": o[0], "filled": int(o[1] or 0), "profit": float(o[2]),
                     "balance": runner.risk.balance(), "seconds": secs})
        elif progress and (i == 1 or i % 10 == 0 or i == len(ordered)):
            print(f"  simulating week {i}/{len(ordered)} ({close.tz_convert(ET):%b %d, %Y})")
    return conn


# ---------- results ----------

def weekly_results(conn, markets: list[dict], extra_cents: tuple[int, ...] = (1, 2, 3)) -> pd.DataFrame:
    """One row per weekly market in the history (including weeks with no trades),
    with what the bot did and how it came out."""
    closes: dict[str, pd.Timestamp] = {}
    for m in markets:
        k = m["close_time"].tz_convert(ET).date().isoformat()
        closes[k] = min(closes.get(k, m["close_time"]), m["close_time"])
    o = pd.read_sql_query("SELECT * FROM paper_orders", conn)
    ch = pd.read_sql_query("SELECT ts, outcome FROM checks", conn)
    try:
        skipped = set(pd.read_sql_query("SELECT week_key FROM sim_weeks WHERE status LIKE 'skipped%'", conn).week_key)
    except Exception:
        skipped = set()
    f = o[o.status == "filled"].copy()
    f["cost"] = f.price * f.contracts + f.fee_total
    rows = []
    for wk in sorted(closes):
        close_ts = _ts(closes[wk])
        start_ts = close_ts - config.TRADE_DAYS_BEFORE_CLOSE * 86400
        outs = set(ch[(ch.ts >= start_ts) & (ch.ts <= close_ts)].outcome)
        g, ow = f[f.week_key == wk], o[o.week_key == wk]
        if wk in skipped and not len(ow):
            status = "skipped: model not eligible yet"
        elif "paused" in outs:
            status = "paused (balance < $60)"
        elif "halted" in outs or "halted-data" in outs:
            status = "halted"
        elif "calendar-mismatch" in outs:
            status = "skipped: calendar mismatch"
        elif len(g):
            status = "traded"
        elif len(ow):
            status = "orders, none filled"
        else:
            status = "no trades"
        r = {"week": wk, "status": status, "orders": len(ow), "posted": int((ow.kind == "post").sum()),
             "filled": len(g), "contracts": int(g.contracts.sum()), "cost": g.cost.sum(), "profit": g.pnl.sum()}
        for x in extra_cents:
            r[f"profit_if_{x}c_worse"] = (g.pnl - x / 100 * g.contracts).sum()
        rows.append(r)
    df = pd.DataFrame(rows)
    if not df.empty:
        df["balance"] = config.BANKROLL + df.profit.cumsum()
    return df


def bootstrap_mean(x: np.ndarray, n: int = 10000, seed: int = 7) -> tuple[float, float]:
    """90% interval for the average weekly profit, resampling whole weeks."""
    if len(x) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 5)), float(np.percentile(means, 95))


def probability_check(conn, markets: list[dict]) -> pd.DataFrame:
    """Model vs. market at the first check at or after 9 AM ET each day, on strikes with both quotes."""
    d = pd.read_sql_query("SELECT d.ts, d.ticker, d.p_model, d.bid, d.ask FROM decisions d "
                          "WHERE d.p_model IS NOT NULL AND d.bid IS NOT NULL AND d.ask IS NOT NULL", conn)
    if d.empty:
        return pd.DataFrame()
    res = {m["ticker"]: (1.0 if m["result"] == "yes" else 0.0) for m in markets}
    close = {m["ticker"]: m["close_time"] for m in markets}
    d["when"] = pd.to_datetime(d.ts, unit="s", utc=True).dt.tz_convert(ET)
    d = d[d.when.dt.hour == config.RUN_HOUR_ET]
    d = d.drop_duplicates(["ticker", "ts"])
    d["outcome"] = d.ticker.map(res)
    d["days_before_close"] = [(close[t].tz_convert(ET).date() - w.date()).days for t, w in zip(d.ticker, d.when)]
    d["mid"] = (d.bid + d.ask) / 2
    g = d.groupby("days_before_close").apply(lambda x: pd.Series({
        "strikes": len(x), "model_brier": ((x.p_model - x.outcome) ** 2).mean(),
        "market_brier": ((x.mid - x.outcome) ** 2).mean()}), include_groups=False)
    return g.sort_index(ascending=False)


def fill_breakdown(conn) -> pd.DataFrame:
    o = pd.read_sql_query("SELECT * FROM paper_orders", conn)
    if o.empty:
        return pd.DataFrame()
    o["when"] = pd.to_datetime(o.placed_ts, unit="s", utc=True).dt.tz_convert(ET)
    o["day"] = [(pd.Timestamp(w).date() - pd.Timestamp(wk).date()).days for w, wk in zip(o.when, o.week_key)]
    o["day"] = o["day"].map(lambda d: "close day" if d == 0 else f"{-d} day(s) before")
    rows = []
    for (kind, day), g in o.groupby(["kind", "day"]):
        f = g[g.status == "filled"]
        rows.append({"type": kind, "placed": day, "orders": len(g), "filled": len(f),
                     "contracts": int(f.contracts.sum()), "profit": f.pnl.sum(),
                     "won": (f.pnl > 0).mean() if len(f) else float("nan")})
    return pd.DataFrame(rows)


def fill_calibration(conn) -> pd.DataFrame:
    """On trades that actually filled: the model's chance for the side we bought vs. how often it won.
    If 'won' is far below 'model_said', the bot is picking exactly the spots where the model is wrong
    (adverse selection), even if the model is well calibrated overall."""
    o = pd.read_sql_query("SELECT side, p_model, price, contracts, pnl, fee_total FROM paper_orders "
                          "WHERE status = 'filled' AND pnl IS NOT NULL", conn)
    if o.empty:
        return pd.DataFrame()
    o["model_said"] = np.where(o.side == "YES", o.p_model, 1 - o.p_model)
    o["won"] = (o.pnl + o.fee_total > 0).astype(float)
    o["bucket"] = pd.cut(o.model_said, [0, .1, .3, .5, .7, .9, 1.0001], labels=[
        "0-10%", "10-30%", "30-50%", "50-70%", "70-90%", "90-100%"])
    return o.groupby("bucket", observed=True).agg(
        trades=("won", "size"), model_said=("model_said", "mean"), actually_won=("won", "mean"),
        avg_price=("price", "mean"), profit=("pnl", "sum"))


def settlement_check(markets: list[dict], pmms: pd.Series) -> dict:
    """Do Kalshi's recorded results match Freddie Mac's published rate for that week?
    (Kalshi's series info lists a SOFR page as its settlement source; the market rules say
    Freddie Mac. This checks which one the results actually follow.)"""
    from bot.model import actual_release_date
    from bot.strategy import settles_yes
    by_day = {actual_release_date(d).date(): float(v) for d, v in pmms.items()}
    agree, total, bad = 0, 0, []
    for m in markets:
        day = m["close_time"].tz_convert(ET).date()
        if day not in by_day or m["result"] not in ("yes", "no"):
            continue
        total += 1
        if settles_yes(by_day[day], m["strike"], m["strike_type"]) == (m["result"] == "yes"):
            agree += 1
        else:
            bad.append(m["ticker"])
    return {"agree": agree, "total": total, "mismatches": bad[:10]}


def coverage(conn, candles: dict[str, pd.DataFrame]) -> dict:
    """Did the replay have prices for every strike the bot looked at?
    Every strike within STRIKE_RANGE of the estimate gets one decision per check."""
    d = pd.read_sql_query("SELECT ticker, bid, ask, reason FROM decisions WHERE action IN ('place', 'keep', 'skip')", conn)
    if d.empty:
        return {"strike_checks": 0}
    downloaded = d.ticker.isin(set(candles))
    has_quote = d.bid.notna() | d.ask.notna()
    return {
        "strike_checks": len(d),
        "with_prices": int(has_quote.sum()),
        "not_downloaded": int((~downloaded).sum()),
        "downloaded_but_no_recent_quote": int((downloaded & ~has_quote).sum()),
        "strikes_not_downloaded": sorted(set(d.ticker[~downloaded]))[:10],
    }


def outcome_counts(conn) -> pd.DataFrame:
    return pd.read_sql_query("SELECT outcome, COUNT(*) AS checks, COUNT(DISTINCT week_key) AS weeks "
                             "FROM checks GROUP BY outcome ORDER BY checks DESC", conn)
