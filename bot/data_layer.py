"""Data layer: pulls rate data from FRED and stores it in a local SQLite file.

Every value is saved with when we first and last saw it. If a number is
later revised, the old value is kept in the `revisions` table, so a
backtest can tell what was actually known at the time.
"""
from __future__ import annotations

import io
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

import config

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"

SCHEMA = """
CREATE TABLE IF NOT EXISTS observations (
    series_id  TEXT NOT NULL,
    obs_date   TEXT NOT NULL,
    value      REAL,
    first_seen TEXT NOT NULL,
    last_seen  TEXT NOT NULL,
    PRIMARY KEY (series_id, obs_date)
);

CREATE TABLE IF NOT EXISTS revisions (
    series_id  TEXT NOT NULL,
    obs_date   TEXT NOT NULL,
    old_value  REAL,
    new_value  REAL,
    changed_at TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS log_revision
BEFORE UPDATE OF value ON observations
WHEN old.value IS NOT NULL AND old.value IS NOT new.value
BEGIN
    INSERT INTO revisions VALUES (old.series_id, old.obs_date, old.value, new.value, new.last_seen);
END;

-- Past Kalshi prices (hourly), saved so we only download each settled market once.
CREATE TABLE IF NOT EXISTS kalshi_candles2 (
    ticker     TEXT NOT NULL,
    end_ts     INTEGER NOT NULL,   -- unix seconds, end of the hour
    yes_bid    REAL,
    yes_ask    REAL,
    bid_high   REAL,
    ask_low    REAL,
    trade_low  REAL,
    trade_high REAL,
    volume     REAL,
    PRIMARY KEY (ticker, end_ts)
);
CREATE TABLE IF NOT EXISTS kalshi_candles2_fetched (
    ticker     TEXT PRIMARY KEY,
    fetched_at TEXT NOT NULL
);

-- Paper (pretend) orders and positions.
CREATE TABLE IF NOT EXISTS paper_orders (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    event_ticker    TEXT NOT NULL,
    ticker          TEXT NOT NULL,
    strike          REAL,
    strike_type     TEXT,
    side            TEXT NOT NULL,     -- YES or NO
    kind            TEXT NOT NULL,     -- take or post
    price           REAL NOT NULL,     -- dollars per contract
    contracts       INTEGER NOT NULL,
    fee             REAL NOT NULL,     -- dollars per contract (actual order size, rounded up per order)
    p_model         REAL,
    estimate        REAL,
    sigma           REAL,
    bid             REAL,
    ask             REAL,
    placed_ts       INTEGER NOT NULL,
    status          TEXT NOT NULL,     -- open, filled, cancelled
    status_note     TEXT,
    filled_ts       INTEGER,
    result          TEXT,              -- yes / no once the market settles
    pnl             REAL               -- dollars, once settled
);

CREATE TABLE IF NOT EXISTS bot_log (
    ts      TEXT NOT NULL,
    message TEXT NOT NULL
);

-- One row per check: what the bot saw and concluded.
CREATE TABLE IF NOT EXISTS checks (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    ts             INTEGER NOT NULL,        -- unix seconds
    mode           TEXT NOT NULL,           -- paper or backtest
    outcome        TEXT NOT NULL,           -- traded, waiting, stopped, error, ...
    message        TEXT,
    release_date   TEXT,
    data_through   TEXT,
    last_pmms      REAL,
    estimate       REAL,
    sigma          REAL,
    bias_fix       INTEGER,
    event_ticker   TEXT,
    close_ts       INTEGER,
    week_key       TEXT,
    committed      REAL,
    balance        REAL,
    fee_type       TEXT,                    -- from Kalshi's series info, when available
    fee_multiplier REAL,
    error          TEXT
);

-- Full order book for every strike looked at, at every check.
CREATE TABLE IF NOT EXISTS book_snapshots (
    check_id   INTEGER NOT NULL,
    ts         INTEGER NOT NULL,
    ticker     TEXT NOT NULL,
    strike     REAL,
    best_bid   REAL,
    best_ask   REAL,
    bid_size   REAL,
    ask_size   REAL,
    yes_levels TEXT,     -- JSON [[price, size], ...] lowest first, as Kalshi sends it
    no_levels  TEXT,
    source     TEXT      -- live or candle
);

-- Every decision, including skips and the reason.
CREATE TABLE IF NOT EXISTS decisions (
    check_id      INTEGER,          -- empty for actions taken outside a check (startup expiry sweep)
    ts            INTEGER NOT NULL,
    ticker        TEXT NOT NULL,
    strike        REAL,
    p_model       REAL,
    bid           REAL,
    ask           REAL,
    action        TEXT NOT NULL,   -- place, keep, cancel, fill, skip, expire
    reason        TEXT,
    side          TEXT,
    kind          TEXT,
    price         REAL,
    contracts     INTEGER,
    edge          REAL,
    fee_estimate  REAL,            -- per contract, as used in the decision
    order_id      INTEGER
);

-- Filled in by older versions; kept so old databases still open.
CREATE TABLE IF NOT EXISTS kalshi_snapshots (
    taken_at      TEXT NOT NULL,
    market_ticker TEXT NOT NULL,
    strike        REAL,
    yes_bid       REAL,
    yes_ask       REAL,
    yes_bid_size  REAL,
    yes_ask_size  REAL,
    volume        REAL,
    PRIMARY KEY (taken_at, market_ticker)
);
"""


# Columns added after the first version. Older databases get them on open.
NEW_COLUMNS = {
    "paper_orders": [
        ("week_key", "TEXT"),           # ET date the market closes; the weekly cap is counted per week_key
        ("expires_ts", "INTEGER"),      # NO_TRADE_FINAL_MINUTES before close; no fill counts after this
        ("fee_total", "REAL"),          # dollars for the whole order
        ("client_order_id", "TEXT"),
        ("check_id", "INTEGER"),
        ("closed_ts", "INTEGER"),       # when it was cancelled or expired
        ("parent_id", "INTEGER"),       # for part of an order that filled separately: the order it came from
    ],
    "checks": [
        ("api_failures", "INTEGER"),    # failed Kalshi/FRED calls during the check
        ("fee_source", "TEXT"),         # which fee schedule was used
        ("fill_model", "TEXT"),         # conservative or optimistic
    ],
}

INDEXES = """
CREATE UNIQUE INDEX IF NOT EXISTS one_open_order_per_strike ON paper_orders (ticker) WHERE status = 'open';
CREATE UNIQUE INDEX IF NOT EXISTS unique_client_order_id ON paper_orders (client_order_id);
CREATE INDEX IF NOT EXISTS decisions_by_check ON decisions (check_id);
CREATE INDEX IF NOT EXISTS books_by_check ON book_snapshots (check_id);
"""


def migrate(conn: sqlite3.Connection) -> list[str]:
    """Add any missing columns and indexes. Safe to run every time."""
    added = []
    for table, cols in NEW_COLUMNS.items():
        have = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
        for name, kind in cols:
            if name not in have:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")
                added.append(f"{table}.{name}")
    conn.executescript(INDEXES)
    conn.commit()
    return added


def connect(db_path: Path = config.DB_PATH) -> sqlite3.Connection:
    db_path = Path(db_path)
    if str(db_path) != ":memory:":
        db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA)
    migrate(conn)
    return conn


def backup_database(db_path: Path = config.DB_PATH, keep: int = config.DB_BACKUPS_TO_KEEP) -> Path | None:
    """Copy the database to data/backups/ using SQLite's own backup (safe even while open).
    Keeps the newest `keep` copies."""
    db_path = Path(db_path)
    if not db_path.exists():
        return None
    folder = db_path.parent / "backups"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    dest = folder / f"{db_path.stem}-{stamp}.db"
    src = sqlite3.connect(db_path)
    dst = sqlite3.connect(dest)
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
    old = sorted(folder.glob(f"{db_path.stem}-*.db"))
    for f in old[:-keep]:
        f.unlink()
    return dest


def parse_fred_csv(text: str) -> pd.DataFrame:
    """FRED CSVs have a date column then a value column. Missing values are '.'."""
    df = pd.read_csv(io.StringIO(text))
    date_col, value_col = df.columns[0], df.columns[1]
    return pd.DataFrame({
        "obs_date": pd.to_datetime(df[date_col]).dt.strftime("%Y-%m-%d"),
        "value": pd.to_numeric(df[value_col], errors="coerce"),
    })


def fetch_fred(series_id: str, timeout: int = 30) -> pd.DataFrame:
    resp = requests.get(
        FRED_CSV_URL.format(series_id=series_id),
        timeout=timeout,
        headers={"User-Agent": "kalshi-mortgage-bot/0.1"},
    )
    resp.raise_for_status()
    return parse_fred_csv(resp.text)


def save_observations(conn: sqlite3.Connection, series_id: str, df: pd.DataFrame) -> int:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = [
        (series_id, d, None if pd.isna(v) else float(v), now, now)
        for d, v in zip(df["obs_date"], df["value"])
    ]
    conn.executemany(
        """
        INSERT INTO observations (series_id, obs_date, value, first_seen, last_seen)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT (series_id, obs_date)
        DO UPDATE SET value = COALESCE(excluded.value, value), last_seen = excluded.last_seen
        """,
        rows,
    )
    conn.commit()
    return len(rows)


def import_csv(conn: sqlite3.Connection, series_id: str, path: str | Path) -> int:
    """Backup plan: if the download fails, save the CSV from the FRED website and load it here."""
    return save_observations(conn, series_id, parse_fred_csv(Path(path).read_text()))


def load_series(conn: sqlite3.Connection, series_id: str) -> pd.Series:
    df = pd.read_sql_query(
        "SELECT obs_date, value FROM observations WHERE series_id = ? AND value IS NOT NULL ORDER BY obs_date",
        conn,
        params=(series_id,),
    )
    s = pd.Series(df["value"].values, index=pd.to_datetime(df["obs_date"]), name=series_id)
    return s.astype(float)


def update_all(conn: sqlite3.Connection) -> list[str]:
    """Download every series. Returns a list of failures (empty if all worked)."""
    failures = []
    for series_id in config.SERIES:
        try:
            n = save_observations(conn, series_id, fetch_fred(series_id))
            latest = load_series(conn, series_id)
            last = f"{latest.index[-1]:%Y-%m-%d} = {latest.iloc[-1]:.3f}" if len(latest) else "no data"
            print(f"  {series_id:<14} {n:>6} rows   latest: {last}")
        except Exception as exc:  # keep going if one source fails
            short = str(exc)[:150]
            print(f"  {series_id:<14} FAILED: {short}")
            failures.append(f"FRED {series_id}: {short}")
    return failures
