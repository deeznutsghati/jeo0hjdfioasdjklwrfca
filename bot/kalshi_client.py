"""Kalshi API client.

This version reads public market data only (no login or API key needed).
Placing orders, which needs your API key, gets added in a later step.

Kalshi moves old settled markets to separate /historical endpoints, so this
client checks both the live and historical lists.
"""
from __future__ import annotations

import time

import pandas as pd
import requests

import config


class KalshiClient:
    def __init__(self, base_url: str = config.KALSHI_BASE_URL, timeout: int = 20, pause: float = 0.1):
        self.base = base_url.rstrip("/")
        self.timeout = timeout
        self.pause = pause   # small wait between calls to stay under rate limits
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "kalshi-mortgage-bot/0.2"

    # ---- low level ----
    def _get(self, path: str, params: dict | None = None) -> dict:
        last_error = None
        for attempt in range(4):
            try:
                r = self.session.get(self.base + path, params=params, timeout=self.timeout)
            except requests.RequestException as exc:
                last_error = exc
                time.sleep(1.5 * (attempt + 1))
                continue
            if r.status_code == 429 or r.status_code >= 500:   # rate limited or server hiccup: wait and retry
                last_error = requests.HTTPError(f"{r.status_code} from {path}")
                time.sleep(1.5 * (attempt + 1))
                continue
            r.raise_for_status()
            time.sleep(self.pause)
            return r.json()
        raise last_error

    def _paginate(self, path: str, key: str, params: dict, max_pages: int = 200) -> list[dict]:
        params = dict(params, limit=1000)
        items, cursor = [], None
        for _ in range(max_pages):
            if cursor:
                params["cursor"] = cursor
            data = self._get(path, params)
            items += data.get(key) or []
            cursor = data.get("cursor")
            if not cursor:
                break
        return items

    # ---- markets ----
    def markets(self, series_ticker: str, status: str | None = None) -> list[dict]:
        params = {"series_ticker": series_ticker}
        if status:
            params["status"] = status
        return self._paginate("/markets", "markets", params)

    def historical_markets(self, series_ticker: str) -> list[dict]:
        return self._paginate("/historical/markets", "markets", {"series_ticker": series_ticker})

    def all_markets(self, series_ticker: str) -> list[dict]:
        """Live + historical, each tagged so we know where to get its price history."""
        seen = {}
        try:
            for m in self.historical_markets(series_ticker):
                seen[m["ticker"]] = dict(m, _historical=True, _series=series_ticker)
        except requests.HTTPError as exc:
            print(f"  (historical list for {series_ticker} unavailable: {exc})")
        for m in self.markets(series_ticker):
            seen.setdefault(m["ticker"], dict(m, _historical=False, _series=series_ticker))
        return list(seen.values())

    def markets_by_tickers(self, tickers: list[str]) -> list[dict]:
        """Look up specific markets (e.g. to see how they settled). Checks historical too."""
        found = {}
        for i in range(0, len(tickers), 50):
            chunk = ",".join(tickers[i:i + 50])
            for m in self._get("/markets", {"tickers": chunk}).get("markets") or []:
                found[m["ticker"]] = m
        missing = [t for t in tickers if t not in found]
        if missing:
            try:
                for i in range(0, len(missing), 50):
                    chunk = ",".join(missing[i:i + 50])
                    for m in self._get("/historical/markets", {"tickers": chunk}).get("markets") or []:
                        found[m["ticker"]] = m
            except requests.HTTPError:
                pass
        return list(found.values())

    def orderbook(self, ticker: str) -> dict:
        return self._get(f"/markets/{ticker}/orderbook")

    def series(self, series_ticker: str) -> dict:
        """Series info, including fee_type and fee_multiplier."""
        return self._get(f"/series/{series_ticker}").get("series") or {}

    # ---- price history ----
    def candlesticks(self, series_ticker: str, ticker: str, start_ts: int, end_ts: int,
                     interval: int = 60, historical: bool = False) -> list[dict]:
        params = {"start_ts": int(start_ts), "end_ts": int(end_ts), "period_interval": interval}
        path = (f"/historical/markets/{ticker}/candlesticks" if historical
                else f"/series/{series_ticker}/markets/{ticker}/candlesticks")
        try:
            return self._get(path, params).get("candlesticks") or []
        except requests.HTTPError:
            # A market may have moved to the historical endpoints since we listed it.
            other = (f"/series/{series_ticker}/markets/{ticker}/candlesticks" if historical
                     else f"/historical/markets/{ticker}/candlesticks")
            return self._get(other, params).get("candlesticks") or []


# ---- parsing helpers (Kalshi prices are dollar strings like "0.5600") ----

def _num(v):
    try:
        return None if v in (None, "") else float(v)
    except (TypeError, ValueError):
        return None


def _px(obj: dict | None, field: str):
    """Live candles use 'close_dollars'; historical candles use 'close'."""
    if not obj:
        return None
    return _num(obj.get(f"{field}_dollars", obj.get(field)))


CANDLE_COLUMNS = ["end_ts", "yes_bid", "yes_ask", "bid_high", "ask_low", "trade_low", "trade_high", "volume"]


def parse_candles(raw: list[dict]) -> pd.DataFrame:
    rows = []
    for c in raw:
        rows.append({
            "end_ts": int(c["end_period_ts"]),
            "yes_bid": _px(c.get("yes_bid"), "close"),     # best bid at the end of the hour
            "yes_ask": _px(c.get("yes_ask"), "close"),     # best ask at the end of the hour
            "bid_high": _px(c.get("yes_bid"), "high"),     # highest bid during the hour
            "ask_low": _px(c.get("yes_ask"), "low"),       # lowest ask during the hour
            "trade_low": _px(c.get("price"), "low"),       # lowest trade price (None if no trades)
            "trade_high": _px(c.get("price"), "high"),
            "volume": _num(c.get("volume_fp", c.get("volume"))),
        })
    return pd.DataFrame(rows, columns=CANDLE_COLUMNS)


def parse_orderbook(resp: dict) -> dict:
    """Kalshi lists bids only, lowest price first. Best YES ask = 1 - best NO bid.
    Sizes may be None (backtest books rebuilt from price history have no sizes)."""
    def lv(levels, scale=1.0):
        out = []
        for p, q in levels or []:
            out.append((float(p) * scale, None if q in (None, "") else float(q)))
        out.sort(key=lambda x: x[0])
        return out

    ob = resp.get("orderbook_fp")
    if ob is not None:
        yes, no = lv(ob.get("yes_dollars")), lv(ob.get("no_dollars"))
    else:  # older format: prices in cents
        ob = resp.get("orderbook") or {}
        yes, no = lv(ob.get("yes"), 0.01), lv(ob.get("no"), 0.01)
    return {
        "bid": yes[-1][0] if yes else None,
        "bid_size": yes[-1][1] if yes else 0.0,
        "ask": round(1 - no[-1][0], 4) if no else None,
        "ask_size": no[-1][1] if no else 0.0,
        "yes_levels": yes,
        "no_levels": no,
    }


def _utc(v):
    """Fast timestamp parse (ISO strings from Kalshi). Missing -> NaT."""
    if v in (None, ""):
        return pd.NaT
    t = pd.Timestamp(v)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def parse_market(m: dict) -> dict:
    strike = _num(m.get("floor_strike"))
    if strike is None and "-T" in m.get("ticker", ""):
        strike = _num(m["ticker"].rsplit("-T", 1)[1])
    return {
        "ticker": m["ticker"],
        "event_ticker": m.get("event_ticker"),
        "series": m.get("_series"),
        "historical": bool(m.get("_historical")),
        "strike": strike,
        "strike_type": m.get("strike_type") or "greater",
        "open_time": _utc(m.get("open_time")),
        "close_time": _utc(m.get("close_time")),
        "result": (m.get("result") or "").lower(),
        "volume": _num(m.get("volume_fp", m.get("volume"))),
    }
