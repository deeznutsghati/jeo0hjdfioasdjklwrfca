"""Kalshi price history for the backtest: download hourly candles once and cache them.

Which strikes to download is decided ONLY from information known before the trading
week starts: every strike within SIM_CANDLE_BAND (30 bp) of the last Freddie Mac
print published before trading opens. (The old version used the model's Wednesday
estimate, which leaked Wednesday information into the Tuesday test.)
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

import pandas as pd

import config
from bot.kalshi_client import CANDLE_COLUMNS, parse_candles, parse_market
from bot.availability import pmms_known_ts

ET = "America/New_York"


def get_candles(conn: sqlite3.Connection, client, mk: dict, start_ts: int, end_ts: int) -> pd.DataFrame:
    """Hourly candles for one market, from the cache when we already have a settled market's history."""
    done = conn.execute("SELECT 1 FROM kalshi_candles2_fetched WHERE ticker = ?", (mk["ticker"],)).fetchone()
    if not done and client is not None:
        raw = client.candlesticks(mk["series"], mk["ticker"], start_ts, end_ts, 60, historical=mk["historical"])
        df = parse_candles(raw)
        conn.executemany(
            f"INSERT OR REPLACE INTO kalshi_candles2 ({', '.join(['ticker'] + CANDLE_COLUMNS)}) "
            f"VALUES ({', '.join(['?'] * (len(CANDLE_COLUMNS) + 1))})",
            [(mk["ticker"], *[None if pd.isna(v) else v for v in r]) for r in df[CANDLE_COLUMNS].itertuples(index=False)],
        )
        if mk["result"] in ("yes", "no"):   # only freeze the cache once the market has settled
            conn.execute("INSERT OR REPLACE INTO kalshi_candles2_fetched VALUES (?, ?)",
                         (mk["ticker"], datetime.now(timezone.utc).isoformat(timespec="seconds")))
        conn.commit()
    return pd.read_sql_query(
        f"SELECT {', '.join(CANDLE_COLUMNS)} FROM kalshi_candles2 WHERE ticker = ? ORDER BY end_ts",
        conn, params=(mk["ticker"],))


def settled_weekly_markets(raw_markets: list[dict]) -> list[dict]:
    out = []
    for m in raw_markets:
        p = parse_market(m)
        if (p["strike"] is not None and p["result"] in ("yes", "no") and pd.notna(p["close_time"])
                and p["strike_type"] in ("greater", "greater_or_equal")):
            out.append(p)
    return out


def select_for_backtest(markets: list[dict], pmms: pd.Series) -> list[dict]:
    """Keep strikes within SIM_CANDLE_BAND of the last PMMS print public before that
    week's trading window opens."""
    known = pmms_known_ts(pmms.index)
    out = []
    for m in markets:
        start = int((m["close_time"] - pd.Timedelta(days=config.TRADE_DAYS_BEFORE_CLOSE)).timestamp())
        i = int((known <= start).sum())
        if i == 0:
            continue
        prior = float(pmms.iloc[i - 1])
        if abs(m["strike"] - prior) <= config.SIM_CANDLE_BAND + 1e-9:
            out.append(dict(m, prior_pmms=prior))
    return out


def download_history(conn, client, markets: list[dict], progress: bool = True) -> dict[str, pd.DataFrame]:
    candles = {}
    for i, mk in enumerate(markets, 1):
        if progress and (i == 1 or i % 25 == 0 or i == len(markets)):
            print(f"  prices for market {i}/{len(markets)}")
        start = mk["close_time"] - pd.Timedelta(days=config.TRADE_DAYS_BEFORE_CLOSE + 2)
        if pd.notna(mk["open_time"]):
            start = max(start, mk["open_time"])
        candles[mk["ticker"]] = get_candles(conn, client, mk, int(start.timestamp()), int(mk["close_time"].timestamp()))
    return candles
