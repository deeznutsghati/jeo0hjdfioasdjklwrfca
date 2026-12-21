"""SQLite database for the gas paper bot (data/gas.db). Separate from the mortgage bot's bot.db."""
from __future__ import annotations

import json
import sqlite3
import zlib
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS checks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,              -- UTC
    outcome TEXT NOT NULL,         -- ok / failed / skipped
    message TEXT
);
CREATE TABLE IF NOT EXISTS aaa_daily (
    as_of TEXT PRIMARY KEY,        -- the date AAA shows the price for
    regular REAL NOT NULL,
    yesterday REAL,
    week_ago REAL,
    source TEXT NOT NULL,          -- 'current' = AAA's current average; 'yesterday' = filled from the next day's page
    fetched_at TEXT NOT NULL       -- UTC
);
CREATE TABLE IF NOT EXISTS market_snapshots (
    ts TEXT NOT NULL,
    event TEXT NOT NULL,
    ticker TEXT NOT NULL,
    strike REAL,
    yes_bid REAL, yes_ask REAL, bid_size REAL, ask_size REAL,
    last_price REAL, volume REAL,
    PRIMARY KEY (ts, ticker)
);
CREATE TABLE IF NOT EXISTS forecasts (
    ts TEXT NOT NULL,
    event TEXT NOT NULL,
    settle_day TEXT NOT NULL,
    anchor REAL, anchor_source TEXT,
    mu REAL, sd REAL, wholesale_through TEXT,
    dw1 REAL, dw2 REAL, margin REAL, dr1 REAL,
    PRIMARY KEY (ts, event)
);
CREATE TABLE IF NOT EXISTS positions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    event TEXT NOT NULL,
    ticker TEXT NOT NULL,
    strike REAL NOT NULL,
    side TEXT NOT NULL CHECK (side IN ('yes', 'no')),
    price REAL NOT NULL,           -- dollars per contract paid
    contracts INTEGER NOT NULL CHECK (contracts > 0),
    fee REAL NOT NULL,             -- dollars for the whole order
    p_model REAL NOT NULL,         -- model's chance that YES wins
    yes_bid REAL, yes_ask REAL, offered REAL,
    status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'settled')),
    result TEXT, payout REAL, settled_ts TEXT,
    UNIQUE (ticker)                -- one buy per strike, ever (each strike belongs to one week)
);
CREATE TABLE IF NOT EXISTS fred_cache (   -- last good download of each FRED series, used when FRED refuses a request
    series_id TEXT PRIMARY KEY,
    fetched_at TEXT NOT NULL,      -- UTC
    data BLOB NOT NULL             -- zlib-compressed JSON [[date, value], ...]
);
"""


def connect(path) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def save_fred(conn, series_id: str, s: pd.Series, now) -> None:
    rows = [[str(d.date()), float(v)] for d, v in s.items()]
    conn.execute("INSERT OR REPLACE INTO fred_cache VALUES (?,?,?)",
                 (series_id, str(now), zlib.compress(json.dumps(rows).encode())))
    conn.commit()


def load_fred(conn, series_id: str):
    """(series, fetched_at) from the last good download, or None."""
    row = conn.execute("SELECT data, fetched_at FROM fred_cache WHERE series_id = ?", (series_id,)).fetchone()
    if row is None:
        return None
    rows = json.loads(zlib.decompress(row[0]))
    return pd.Series([v for _, v in rows], index=pd.to_datetime([d for d, _ in rows])), row[1]


def balance(conn, bankroll: float) -> float:
    spent = conn.execute("SELECT COALESCE(SUM(price * contracts + fee), 0) FROM positions").fetchone()[0]
    paid = conn.execute("SELECT COALESCE(SUM(payout), 0) FROM positions WHERE status = 'settled'").fetchone()[0]
    return round(bankroll - spent + paid, 2)
