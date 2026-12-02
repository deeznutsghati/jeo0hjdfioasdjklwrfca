"""Fake data and fake Kalshi exchanges for the tests. Nothing here touches the network."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import config
from bot import data_layer
from bot.model import actual_release_date, prob_above, survey_window

ET = "America/New_York"


def fake_data(seed=0):
    """Daily index = random walk; PMMS = window average + 10 bp + 2 bp noise (so the model can work)."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2022-01-03", "2026-12-04")
    ob = pd.Series(6.5 + np.cumsum(rng.normal(0, 0.04, len(days))), index=days)
    t10 = ob - 2.6 + np.cumsum(rng.normal(0, 0.01, len(days)))
    weeks = []
    for thu in pd.date_range("2022-01-06", "2026-12-03", freq="W-THU"):
        rel = actual_release_date(thu)
        s, e = survey_window(rel)
        val = ob[(ob.index >= s) & (ob.index <= e)].mean() + 0.10 + rng.normal(0, 0.02)
        weeks.append((rel, round(val, 2)))
    pmms = pd.Series([v for _, v in weeks], index=pd.DatetimeIndex([d for d, _ in weeks]))
    return pmms, ob, t10


def save_series(conn, pmms, ob, t10, pmms_thru=None, daily_thru=None):
    if pmms_thru:
        pmms = pmms[pmms.index <= pmms_thru]
    if daily_thru:
        ob, t10 = ob[ob.index <= daily_thru], t10[t10.index <= daily_thru]
    for sid, s in [(config.PMMS_SERIES, pmms), (config.DAILY_MORTGAGE_SERIES, ob), (config.TREASURY_10Y_SERIES, t10)]:
        data_layer.save_observations(conn, sid, pd.DataFrame({"obs_date": s.index.strftime("%Y-%m-%d"), "value": s.values}))


def long_history_data(seed=4):
    """Like fake_data, but with long histories like FRED's (weekly PMMS since 1990,
    Treasury since 1990), so the backtest has to deal with decades of unused rows."""
    pmms, ob, t10 = fake_data(seed)
    rng = np.random.default_rng(seed + 100)
    old_weeks = pd.date_range("1990-01-04", pmms.index[0] - pd.Timedelta(days=1), freq="W-THU")
    old_pmms = pd.Series(np.round(8 + np.cumsum(rng.normal(0, 0.03, len(old_weeks))), 2),
                         index=pd.DatetimeIndex([actual_release_date(d) for d in old_weeks]))
    old_days = pd.bdate_range("1990-01-02", t10.index[0] - pd.Timedelta(days=1))
    old_t10 = pd.Series(5 + np.cumsum(rng.normal(0, 0.02, len(old_days))) * 0.2, index=old_days)
    return pd.concat([old_pmms, pmms]), ob, pd.concat([old_t10, t10])


class FakeKalshi:
    """Settled weekly markets with hourly candles (for backtests).
    By default the last `n_weeks` prints; or every print between `start` and `end`."""

    def __init__(self, pmms, n_weeks=30, seed=1, start=None, end=None):
        rng = np.random.default_rng(seed)
        self.markets, self.candles = [], {}
        chosen = pmms.iloc[-n_weeks:] if start is None else pmms[(pmms.index >= start) & (pmms.index <= (end or pmms.index[-1]))]
        for i, (d, actual) in enumerate(chosen.items()):
            rel = actual_release_date(d)
            close = (rel + pd.Timedelta(hours=11, minutes=55)).tz_localize(ET)
            open_ = close - pd.Timedelta(days=6)
            market_view = actual + rng.normal(0, 0.04)   # the market's guess is off by ~4 bp
            hist = i % 2 == 0                               # half use the historical response format
            for k in range(-12, 13):
                strike = round(actual + k * 0.01, 2)
                ticker = f"KX30YMORTW-{rel:%y%b%d}-T{strike:.2f}".upper()
                self.markets.append({
                    "ticker": ticker, "event_ticker": ticker.rsplit("-", 1)[0], "_series": "KX30YMORTW",
                    "_historical": hist, "floor_strike": strike, "strike_type": "greater",
                    "open_time": open_.isoformat(), "close_time": close.isoformat(),
                    "result": "yes" if actual - strike > 0.005 else "no", "volume_fp": "100.00",
                })
                p = prob_above(strike, market_view, 0.04)
                bid, ask = max(0.01, round(p - 0.02, 2)), min(0.99, round(p + 0.02, 2))
                key = "close" if hist else "close_dollars"
                lo = "low" if hist else "low_dollars"
                hi = "high" if hist else "high_dollars"
                hours = pd.date_range(open_.ceil("h"), close, freq="h")
                cs = []
                for j, h in enumerate(hours):
                    traded = j % 3 == 0                      # a trade every third hour, 3c beyond the quotes
                    cs.append({
                        "end_period_ts": int(h.timestamp()),
                        "yes_bid": {key: f"{bid:.4f}", hi: f"{min(0.99, bid + 0.04):.4f}"},
                        "yes_ask": {key: f"{ask:.4f}", lo: f"{max(0.01, ask - 0.04):.4f}"},
                        "price": ({key: None, lo: f"{max(0.01, bid - 0.03):.4f}", hi: f"{min(0.99, ask + 0.03):.4f}"}
                                  if traded else {key: None}),
                        ("volume" if hist else "volume_fp"): "1.00",
                    })
                self.candles[ticker] = cs

    def all_markets(self, series):
        if series != "KX30YMORTW":
            raise RuntimeError("404")
        return list(self.markets)

    def candlesticks(self, series, ticker, start_ts, end_ts, interval=60, historical=False):
        return [c for c in self.candles[ticker] if start_ts <= c["end_period_ts"] <= end_ts]


class FakeLive:
    """One open weekly market with live order books. Can be told to fail on purpose."""

    def __init__(self, release, actual, market_view, seed=2, series="KX30YMORTW", close_date=None):
        rng = np.random.default_rng(seed)
        close_day = pd.Timestamp(close_date) if close_date else pd.Timestamp(release)
        self.close = (close_day + pd.Timedelta(hours=11, minutes=55)).tz_localize(ET)
        self.event = f"{series}-{pd.Timestamp(release):%y%b%d}".upper()
        self.series_name = series
        self.actual, self.settled = actual, False
        self.books, self.markets_, self.candles = {}, [], {}
        self.fail: set[str] = set()
        self.calls: list[str] = []
        for k in range(-12, 13):
            strike = round(round(market_view, 2) + k * 0.01, 2)
            ticker = f"{self.event}-T{strike:.2f}"
            self.markets_.append({"ticker": ticker, "event_ticker": self.event, "floor_strike": strike,
                                  "strike_type": "greater", "open_time": (self.close - pd.Timedelta(days=6)).isoformat(),
                                  "close_time": self.close.isoformat(), "result": ""})
            p = prob_above(strike, market_view, 0.04)
            half = rng.choice([0.01, 0.02, 0.05])
            self.set_book(ticker, max(0.01, round(p - half, 2)), min(0.99, round(p + half, 2)))

    def set_book(self, ticker, bid, ask, size=200):
        self.books[ticker] = {"orderbook_fp": {"yes_dollars": [[f"{bid:.4f}", f"{size:.2f}"]] if bid else [],
                                               "no_dollars": [[f"{1 - ask:.4f}", f"{size:.2f}"]] if ask else []}}

    def _maybe_fail(self, name, key=None):
        self.calls.append(name)
        if name in self.fail or (key and f"{name}:{key}" in self.fail):
            raise ConnectionError(f"simulated outage ({name})")

    def markets(self, series, status=None):
        self._maybe_fail("markets")
        return [] if series != self.series_name else [dict(m) for m in self.markets_]

    def orderbook(self, ticker):
        self._maybe_fail("orderbook", ticker)
        return self.books[ticker]

    def candlesticks(self, series, ticker, start_ts, end_ts, interval=60, historical=False):
        self._maybe_fail("candlesticks", ticker)
        return [c for c in self.candles.get(ticker, []) if start_ts <= c["end_period_ts"] <= end_ts]

    def markets_by_tickers(self, tickers):
        self._maybe_fail("markets_by_tickers")
        out = []
        for m in self.markets_:
            if m["ticker"] in tickers:
                m = dict(m)
                if self.settled:
                    m["result"] = "yes" if self.actual - m["floor_strike"] > 0.005 else "no"
                out.append(m)
        return out

    def series(self, s):
        self._maybe_fail("series")
        return {"fee_type": "quadratic", "fee_multiplier": 1}


def at_et(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz=ET).tz_convert("UTC")


def temp_db():
    tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)   # Windows can't delete files still open
    conn = data_layer.connect(Path(tmp.name) / "t.db")
    return tmp, conn
