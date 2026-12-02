"""Shadow strategies: replays four FIXED strategy variants on what the paper bot actually
recorded, side by side. Research only. It never changes the bot or its database, never
sends an order, and makes no decision with information that wasn't recorded at that time.

Usage (in the bot folder):
    py shadow_report.py              downloads Kalshi's public hourly trade data (for maker fills)
    py shadow_report.py --offline    no downloads; trade-based maker fills are marked UNVERIFIED

What it reads:  data/bot.db, copied into memory with SQLite's online backup (safe while the bot
                runs), and the names of the bot's startup backups in data/backups (restart times).
What it writes: data/research/shadow/<date-time>/ (report + CSV tables), a cache of downloaded
                Kalshi trade data (kalshi_trades_cache.db) and frozen_spec.json, all in
                data/research/shadow. Nothing else.

How the replay works: the bot's own frozen code (bot/runner.py) is driven through every check
and every restart the paper bot recorded, at the same times, with a stand-in exchange that only
answers from those recordings: the estimate, the full order books, the fee info each check used,
the calls that failed at each check, and when the bot saw each market settle. The baseline replay
is then compared with the bot's own records field by field. If anything material differs, or the
trade data a fill rule needs is missing, that comparison is labeled UNVERIFIED.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import config
from bot import data_layer
from bot.kalshi_client import CANDLE_COLUMNS, parse_candles
from bot.model import actual_release_date
from bot.runner import Runner
from bot.strategy import FALLBACK_FEES, fees_from_series, settles_yes

ET = "America/New_York"
INF = float("inf")

# ---------------------------------------------------------------------------------------------
# FROZEN DEFINITIONS. Set on 2026-11-24, before any of the weeks they will be judged on settled.
# Changing them after seeing results would mean choosing a rule on the same weeks used to test it.
# ---------------------------------------------------------------------------------------------
FROZEN_ON = "2026-11-24"
STRATEGIES = {
    "baseline": "The bot exactly as it runs (frozen rules, no change).",
    "taker_only": "Same, but never posts limit orders; it only buys at the ask.",
    "no_2day_posts": "Same, but no limit orders placed 2 or more days before the market's close date (ET).",
    "no_longshots": "Same, but never buys a side the model gives under 50% (the order is skipped, not swapped).",
}
FILL_RULES = {
    "zero_maker_fill": "Posted orders never fill; only purchases at the recorded ask count.",
    "trades": "A posted order fills only if a later full hour shows a Kalshi trade strictly through its price "
              "(the paper bot's own rule). Needs Kalshi's hourly trade data.",
    "trades_or_quotes": "Also counts a recorded order book crossing the order's price (optimistic; ignores "
                        "queue position).",
}
NOT_BOUNDS = ("None of these fill rules is a guaranteed lower or upper bound on profit: which posted orders fill "
              "changes the budget left for later orders, so results can move either way.")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:12]


SPEC_ID = _sha(json.dumps([FROZEN_ON, STRATEGIES, FILL_RULES], sort_keys=True).encode())


def code_files() -> list[Path]:
    return [Path(__file__).resolve()] + sorted((config.ROOT / "bot").glob("*.py")) + [config.ROOT / "config.py"]


def code_id() -> str:
    h = hashlib.sha256()
    for p in code_files():
        h.update(p.name.encode())
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def config_id() -> str:
    vals = {k: getattr(config, k) for k in dir(config)
            if k.isupper() and isinstance(getattr(config, k), (bool, int, float, str, list, tuple))}
    return _sha(json.dumps(vals, sort_keys=True, default=str).encode())


LINES: list[str] = []
TABLES: dict[str, pd.DataFrame] = {}
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 500)


def say(*parts) -> None:
    line = " ".join(str(p) for p in parts)
    print(line, flush=True)
    LINES.append(line)


def show(df: pd.DataFrame, title: str | None = None, name: str | None = None, digits: int = 2) -> None:
    if title:
        say(title)
    if df is None or len(df) == 0:
        say("  (none)")
        return
    say(df.to_string(float_format=lambda x: f"{x:.{digits}f}"))
    if name:
        TABLES[name] = df


def section(title: str) -> None:
    say("")
    say("=" * 100)
    say(title)
    say("=" * 100)


def et(ts) -> pd.Timestamp:
    return pd.Timestamp(int(ts), unit="s", tz="UTC").tz_convert(ET)


def series_of_event(event: str) -> str:
    return "KX30YMORTW" if str(event).startswith("KX30YMORTW") else "KXFRM"


class MissingObservation(Exception):
    """The paper bot didn't record this. The replay never invents it."""


class RecordedFailure(ConnectionError):
    """This call failed for the paper bot at this check, so it fails in the replay too."""


# ---------------------------------------------------------------------------------------------
# Loading what the paper bot recorded (read-only, consistent snapshot)
# ---------------------------------------------------------------------------------------------
def snapshot_database(db_path: Path) -> sqlite3.Connection:
    """Copy the live database into memory with SQLite's online backup API: a consistent
    snapshot even while the bot is writing, and the original is opened read-only."""
    src = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
    mem = sqlite3.connect(":memory:")
    try:
        src.backup(mem)
    finally:
        src.close()
    return mem


def snapshot_between_checks(db_path: Path, wait_s: int = 120, step_s: float = 5.0):
    """A snapshot taken while the bot is in the middle of a check would hold half a check.
    Wait (up to wait_s) for it to finish. Returns (connection, note or None)."""
    deadline = time.time() + wait_s
    while True:
        mem = snapshot_database(db_path)
        row = mem.execute("SELECT ts FROM checks WHERE mode = 'paper' AND outcome = 'running' "
                          "ORDER BY ts DESC LIMIT 1").fetchone()
        if row is None or time.time() - row[0] > 900:      # none running, or an old one that never finished
            return mem, None
        if time.time() >= deadline:
            return mem, "the bot was in the middle of a check when this report read the database"
        mem.close()
        time.sleep(step_s)


_KALSHI_FAILS = [(re.compile(r"(?:^|; )order book (\S+): "), "order book {}"),
                 (re.compile(r"(?:^|; )candles (\S+): "), "candles {}"),
                 (re.compile(r"(?:^|; )market list (\S+): "), "market list {}"),
                 (re.compile(r"(?:^|; )series info (\S+): "), "series info {}"),
                 (re.compile(r"(?:^|; )settlement lookup: "), "settlement lookup")]


def parse_failures(error, n) -> tuple[list[str], int]:
    """Which Kalshi calls failed at a recorded check, and how many other failures (FRED data
    updates) it counted. Both feed the bot's 'N failed checks in a row' rule."""
    if not isinstance(error, str) or pd.isna(n) or not int(n):
        return [], 0
    labels = []
    for pat, fmt in _KALSHI_FAILS:
        for m in pat.finditer(error):
            labels.append(fmt.format(*m.groups()))
    return labels, max(0, int(n) - len(labels))


class Recorded:
    def __init__(self, conn: sqlite3.Connection, backups_dir: Path | None = None):
        q = lambda sql: pd.read_sql_query(sql, conn)
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        self.checks = q("SELECT * FROM checks WHERE mode = 'paper' ORDER BY ts, id")
        ids = set(self.checks.id)
        snaps = q("SELECT * FROM book_snapshots WHERE source = 'paper'")
        self.snaps = snaps[snaps.check_id.isin(ids)].copy()
        dec = q("SELECT rowid AS seq, * FROM decisions ORDER BY rowid")
        self.decisions = dec[dec.check_id.isin(ids) | dec.check_id.isna()].copy()
        self.orders = q("SELECT * FROM paper_orders ORDER BY id")
        self.bot_log = q("SELECT * FROM bot_log")
        pm = data_layer.load_series(conn, config.PMMS_SERIES)
        self.pmms_by_release = {actual_release_date(d).date(): float(v) for d, v in pm.items()}
        self.snap_by = {(int(r.check_id), r.ticker): r for r in self.snaps.itertuples()}
        self.fails = {int(r.id): parse_failures(r.error, r.api_failures) for r in self.checks.itertuples()}

        # Weekly markets the bot found, and their recorded close times
        c = self.checks[self.checks.event_ticker.notna()]
        self.events = {}
        for ev, g in c.groupby("event_ticker"):
            rel = g.release_date.dropna().mode()
            self.events[ev] = {"close_ts": int(g.close_ts.min()), "release": rel.iat[0] if len(rel) else None,
                               "series": series_of_event(ev), "first_check": int(g.ts.min()),
                               "last_check": int(g.ts.max())}

        # Kalshi's own market metadata, where the database has it (saved by the backtest)
        self.market_meta = {}
        if "kalshi_market_list" in tables:
            for (j,) in conn.execute("SELECT json FROM kalshi_market_list"):
                m = json.loads(j)
                self.market_meta[m.get("ticker")] = m

        # Every strike the bot looked at: from books, decisions and orders (a failed book still counts)
        seen = pd.concat([
            self.snaps[["ticker", "strike", "ts"]],
            self.decisions[self.decisions.check_id.notna() & self.decisions.action.isin(["place", "keep", "skip"])]
            [["ticker", "strike", "ts"]],
            self.orders.rename(columns={"placed_ts": "ts"})[["ticker", "strike", "ts"]]], ignore_index=True)
        order_type = dict(zip(self.orders.ticker, self.orders.strike_type))
        self.tickers = {}
        for t, g in seen.groupby("ticker"):
            ev = t.rsplit("-", 1)[0]
            if ev not in self.events:
                continue
            meta = self.market_meta.get(t)
            if meta and meta.get("strike_type"):
                st, src = meta["strike_type"], "Kalshi market list"
            elif t in order_type and isinstance(order_type[t], str):
                st, src = order_type[t], "bot order"
            else:
                st, src = "greater", "ASSUMED ('above X')"
            self.tickers[t] = {"event": ev, "strike": float(g.strike.dropna().iat[0]), "first_seen": int(g.ts.min()),
                               "strike_type": st, "type_source": src}

        # When the bot saw each market settle (its log line at that check), and what Kalshi said
        self.settle_seen = {}
        for r in self.bot_log[self.bot_log.message.astype(str).str.startswith("Settled ")].itertuples():
            t = r.message.split()[1]
            ts = int(pd.Timestamp(r.ts).timestamp())
            ev = t.rsplit("-", 1)[0]
            self.settle_seen[ev] = min(self.settle_seen.get(ev, ts), ts)
        self.bot_result = {t: r for t, r in zip(self.orders.ticker, self.orders.result) if isinstance(r, str) and r}

        # Restarts: each start of the paper bot makes a backup named with its UTC start time, then
        # closes overdue orders (decisions with no check id).
        self.backups_dir = backups_dir
        stamps = []
        if backups_dir is not None and Path(backups_dir).is_dir():
            for p in Path(backups_dir).glob("bot-*.db"):
                m = re.fullmatch(r"bot-(\d{8}-\d{6})\.db", p.name)
                if m:
                    stamps.append(int(datetime.strptime(m.group(1), "%Y%m%d-%H%M%S")
                                      .replace(tzinfo=timezone.utc).timestamp()))
        self.backup_stamps = sorted(stamps)
        sweeps = sorted(set(int(x) for x in self.decisions[self.decisions.check_id.isna()].ts))
        starts = {}
        for b in self.backup_stamps:
            near = [s for s in sweeps if b <= s <= b + 600]
            starts.setdefault(near[0] if near else b, "backup file")
        for s in sweeps:
            if not any(b <= s <= b + 600 for b in self.backup_stamps):
                starts.setdefault(s, "startup cleanup record")
        first = int(self.checks.ts.min()) if len(self.checks) else 0
        last = int(self.checks.ts.max()) if len(self.checks) else 0
        self.startups = sorted((t, why) for t, why in starts.items() if first - 86400 <= t <= last)
        # Orders whose fill check failed during a startup cleanup (Kalshi unreachable then)
        nd = self.decisions[self.decisions.check_id.isna()]
        bad = nd[nd.reason.astype(str).str.startswith(("expired at cutoff; could not check",
                                                        "expired at end of trading hours; could not check"))]
        self.startup_fails = {int(t): {f"candles {x}" for x in g.ticker} for t, g in bad.groupby("ts")}
        self.unfinished = self.checks[self.checks.outcome == "running"]
        if backups_dir is None or not Path(backups_dir).is_dir():
            self.restart_note = "restart history NOT AVAILABLE (no backups folder); restarts can't be replayed"
        elif len(self.backup_stamps) >= config.DB_BACKUPS_TO_KEEP and self.backup_stamps[0] > first:
            self.restart_note = (f"restart history INCOMPLETE before {et(self.backup_stamps[0]):%a %b %d %I:%M %p ET} "
                                 f"(the bot keeps only its newest {config.DB_BACKUPS_TO_KEEP} backups)")
        else:
            self.restart_note = "restart history complete for the recorded period"

    def pmms_result(self, ticker: str) -> str | None:
        info = self.tickers.get(ticker)
        if not info:
            return None
        rel = self.events[info["event"]]["release"]
        actual = self.pmms_by_release.get(pd.Timestamp(rel).date()) if rel else None
        if actual is None:
            return None
        if info["type_source"].startswith("ASSUMED") and abs(actual - info["strike"]) < 1e-9:
            return None        # a print exactly at the strike: the answer depends on the unrecorded strike type
        return "yes" if settles_yes(actual, info["strike"], info["strike_type"]) else "no"

    def result_for(self, ticker: str) -> tuple[str | None, str]:
        if ticker in self.bot_result:
            return self.bot_result[ticker], "Kalshi (seen by the bot)"
        r = self.pmms_result(ticker)
        return (r, "Freddie Mac print") if r else (None, "unknown")

    def settle_time(self, event: str) -> tuple[int, str]:
        """(time the result is known, 'observed' or 'ASSUMED')."""
        if event in self.settle_seen:
            return self.settle_seen[event], "observed"
        return self.events[event]["close_ts"] + config.SIM_SETTLE_DELAY_HOURS * 3600, "ASSUMED"


# ---------------------------------------------------------------------------------------------
# Kalshi's public hourly trade data (only for the trade-based fill rules). Cached in its own file.
# ---------------------------------------------------------------------------------------------
def load_trades(rec: Recorded, cache_path: Path, client=None, now: float | None = None) -> tuple[dict, dict, dict]:
    """Returns ({ticker: candles}, {ticker: status}, {ticker: covered-until unix time}).
    A ticker is marked complete only after a non-empty download made after its market closed.
    Empty or partial downloads are kept but retried next time; rows are added, never removed."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(cache_path)
    db.execute(f"CREATE TABLE IF NOT EXISTS candles (ticker TEXT, {', '.join(c + ' REAL' for c in CANDLE_COLUMNS)}, "
               "PRIMARY KEY (ticker, end_ts))")
    db.execute("CREATE TABLE IF NOT EXISTS fetch_log (ticker TEXT PRIMARY KEY, fetched_ts INTEGER, n_rows INTEGER, "
               "complete INTEGER)")
    status, cover = {}, {}
    now = int(time.time() if now is None else now)
    for t, info in rec.tickers.items():
        ev = rec.events[info["event"]]
        row = db.execute("SELECT fetched_ts, n_rows, complete FROM fetch_log WHERE ticker = ?", (t,)).fetchone()
        if row and row[2]:
            status[t], cover[t] = "complete (cached)", INF
            continue
        note = "missing (offline)"
        if client is not None:
            try:
                raw = client.candlesticks(series_of_event(info["event"]), t, ev["first_check"] - 4 * 86400,
                                          ev["close_ts"], 60, historical=False)
                df = parse_candles(raw)
                if len(df) == 0:
                    note = "missing: Kalshi returned no trade data (will retry next run)"
                else:
                    db.executemany(f"INSERT OR REPLACE INTO candles VALUES ({', '.join(['?'] * (len(CANDLE_COLUMNS) + 1))})",
                                   [(t, *[None if pd.isna(v) else float(v) for v in r])
                                    for r in df[CANDLE_COLUMNS].itertuples(index=False)])
                    complete = int(now > ev["close_ts"] + 3600)
                    db.execute("INSERT OR REPLACE INTO fetch_log VALUES (?, ?, ?, ?)", (t, now, len(df), complete))
                    db.commit()
                    status[t] = "complete" if complete else "partial: market still open (will refresh)"
                    cover[t] = INF if complete else now
                    continue
            except Exception as exc:
                note = f"download failed ({type(exc).__name__})"
        if row:
            status[t], cover[t] = f"{note}; using partial data from {et(row[0]):%a %b %d %I:%M %p ET}", row[0]
        else:
            status[t] = note
    frames = {}
    for t in rec.tickers:
        df = pd.read_sql_query(f"SELECT {', '.join(CANDLE_COLUMNS)} FROM candles WHERE ticker = ? ORDER BY end_ts",
                               db, params=(t,))
        if len(df):
            frames[t] = df
    db.close()
    return frames, status, cover


# ---------------------------------------------------------------------------------------------
# The stand-in exchange: answers only from recordings, as of the current moment
# ---------------------------------------------------------------------------------------------
class RecordedExchange:
    """Read-only. Has no way to place, change or cancel an order anywhere."""

    def __init__(self, rec: Recorded, fill_rule: str, trades: dict, trade_cover: dict | None = None):
        if fill_rule not in FILL_RULES:
            raise ValueError(fill_rule)
        self.rec, self.fill_rule, self.trades = rec, fill_rule, trades
        self.trade_cover = trade_cover if trade_cover is not None else {t: INF for t in trades}
        self.cur = None
        self.now_ts = 0
        self.fail_labels: list[str] = []
        self.other_failures = 0
        self.missing: list[tuple] = []          # (ts, what, why) needed but not recorded
        self.no_trade_data: set[str] = set()     # posted-order fills that couldn't be checked
        self.incomplete_trade: set[str] = set()
        self.assumed_settlement: set[str] = set()
        self.unknown_results: set[str] = set()
        self._by_ticker_snaps = {t: g.sort_values("ts") for t, g in rec.snaps.groupby("ticker")}

    def set_check(self, row) -> None:
        self.cur, self.now_ts = row, int(row.ts)
        self.fail_labels, self.other_failures = self.rec.fails.get(int(row.id), ([], 0))

    def set_moment(self, ts: int) -> None:
        """A restart between checks: no check record; only the calls recorded as failing then fail."""
        self.cur, self.now_ts, self.other_failures = None, int(ts), 0
        self.fail_labels = sorted(self.rec.startup_fails.get(int(ts), set()))

    def _maybe_fail(self, label: str) -> None:
        if label in self.fail_labels:
            raise RecordedFailure(f"{label} failed for the paper bot at this check")

    def markets(self, series, status=None):
        self._maybe_fail(f"market list {series}")
        out = []
        for t, info in self.rec.tickers.items():
            ev = self.rec.events[info["event"]]
            if ev["series"] != series or info["first_seen"] > self.now_ts or ev["close_ts"] <= self.now_ts:
                continue
            out.append({"ticker": t, "event_ticker": info["event"], "floor_strike": info["strike"],
                        "strike_type": info["strike_type"], "close_time": et(ev["close_ts"]).isoformat(),
                        "result": ""})
        return out

    def orderbook(self, ticker):
        self._maybe_fail(f"order book {ticker}")
        r = self.rec.snap_by.get((int(self.cur.id), ticker)) if self.cur is not None else None
        if r is None:
            self.missing.append((self.now_ts, ticker, "order book not recorded at this check"))
            raise MissingObservation("not recorded by the paper bot at this check")
        lv = lambda s: [[repr(float(p)), None if q is None else repr(float(q))] for p, q in json.loads(s or "[]")]
        return {"orderbook_fp": {"yes_dollars": lv(r.yes_levels), "no_dollars": lv(r.no_levels)}}

    def candle_frame(self, series, ticker, start_ts, end_ts):
        self._maybe_fail(f"candles {ticker}")
        upto = min(int(end_ts), self.now_ts)
        parts = []
        if self.fill_rule in ("trades", "trades_or_quotes"):
            c = self.trades.get(ticker)
            if c is None:
                self.no_trade_data.add(ticker)
            else:
                if upto > self.trade_cover.get(ticker, 0):
                    self.incomplete_trade.add(ticker)
                parts.append(c[(c.end_ts >= start_ts) & (c.end_ts <= upto)])
        if self.fill_rule == "trades_or_quotes":
            s = self._by_ticker_snaps.get(ticker)
            if s is not None:
                s = s[(s.ts >= start_ts) & (s.ts <= upto)]
                parts.append(pd.DataFrame({"end_ts": s.ts.to_numpy(), "yes_bid": s.best_bid.to_numpy(dtype=float),
                                           "yes_ask": s.best_ask.to_numpy(dtype=float),
                                           "bid_high": s.best_bid.to_numpy(dtype=float),
                                           "ask_low": s.best_ask.to_numpy(dtype=float),
                                           "trade_low": np.nan, "trade_high": np.nan, "volume": np.nan}))
        if not parts:
            return pd.DataFrame(columns=CANDLE_COLUMNS)
        return pd.concat(parts, ignore_index=True).sort_values("end_ts", kind="stable").reset_index(drop=True)

    def markets_by_tickers(self, tickers):
        self._maybe_fail("settlement lookup")
        out = []
        for t in tickers:
            info = self.rec.tickers.get(t)
            if not info:
                continue
            ev = self.rec.events[info["event"]]
            known_at, how = self.rec.settle_time(info["event"])
            res = ""
            if self.now_ts >= known_at:
                r, _ = self.rec.result_for(t)
                if r is None:
                    self.unknown_results.add(t)
                else:
                    res = r
                    if how == "ASSUMED":
                        self.assumed_settlement.add(info["event"])
            out.append({"ticker": t, "event_ticker": info["event"], "floor_strike": info["strike"],
                        "strike_type": info["strike_type"], "close_time": et(ev["close_ts"]).isoformat(),
                        "result": res})
        return out

    def series(self, s):
        raise MissingObservation("fee info comes from each check's own record")


class ShadowRunner(Runner):
    """The bot's Runner, unchanged, plus: one filter for the variant being tested, the fee info
    each check actually recorded, the recorded non-Kalshi failures, and restarts."""

    def __init__(self, *args, strategy: str = "baseline", exch: RecordedExchange | None = None, **kwargs):
        if strategy not in STRATEGIES:
            raise ValueError(strategy)
        super().__init__(*args, **kwargs)
        self.strategy = strategy
        self.exch = exch
        self._days_to_close = None

    def restart(self, now) -> None:
        """What a fresh start of paper_trade.py does: new in-memory state, then close overdue orders."""
        self.consecutive_errors, self.halted = 0, False
        self._fees, self.watch_cutoffs = {}, set()
        self.sweep_expired(now)

    def _check(self, now, now_ts, cid, state):
        if self.exch is not None and self.exch.other_failures:
            self._failures.extend(["FRED data update failed (recorded)"] * self.exch.other_failures)
        return super()._check(now, now_ts, cid, state)

    def _fees_for(self, series: str):
        r = self.exch.cur if self.exch is not None else None
        if r is None or pd.isna(r.fee_source):
            if self.exch is not None:
                self.exch.missing.append((self.exch.now_ts, series, "fee info not recorded at this check"))
            return FALLBACK_FEES, {}
        if f"series info {series}" in self.exch.fail_labels:
            self._failures.append(f"series info {series}: failed for the paper bot at this check")
            return FALLBACK_FEES, {}
        info = {} if pd.isna(r.fee_type) else {
            "fee_type": r.fee_type, "fee_multiplier": None if pd.isna(r.fee_multiplier) else float(r.fee_multiplier)}
        return (fees_from_series(info) if info else FALLBACK_FEES), info

    def _trade_strike(self, mk, event, week_key, cutoff_ts, est, sigma, is_close_day, now, now_ts, cid, *rest, **kw):
        self._days_to_close = (pd.Timestamp(week_key).date() - now.tz_convert(ET).date()).days
        return super()._trade_strike(mk, event, week_key, cutoff_ts, est, sigma, is_close_day, now, now_ts, cid, *rest, **kw)

    def _decide(self, p, bid, ask, contracts, fees, is_close_day):
        want, reason = super()._decide(p, bid, ask, contracts, fees, is_close_day)
        if want is None:
            return want, reason
        if self.strategy == "no_2day_posts" and want.kind == "post" and (self._days_to_close or 0) >= 2:
            return None, "shadow rule: no limit orders 2+ days before close"
        if self.strategy == "no_longshots":
            side_p = p if want.side == "YES" else 1 - p
            if side_p < 0.5:
                return None, "shadow rule: no buys under 50% model chance"
        return want, reason


def replay(rec: Recorded, strategy: str, fill_rule: str, trades: dict, trade_cover: dict | None = None):
    """One chronological pass over every recorded restart and check. Returns (in-memory db, exchange)."""
    conn = data_layer.connect(":memory:")
    exch = RecordedExchange(rec, fill_rule, trades, trade_cover)
    dummy, short = pd.Series(np.arange(100.0)), pd.Series(np.arange(5.0))

    def provider(now):       # the estimate itself comes from the record; this only repeats "not enough data"
        r = exch.cur
        return (short, short, short) if r is not None and r.outcome == "no-data" else (dummy, dummy, dummy)

    def estimator(p, d, t):
        r = exch.cur
        if r is None or pd.isna(r.estimate) or pd.isna(r.sigma) or pd.isna(r.release_date):
            raise MissingObservation(f"no estimate recorded at this check ({getattr(r, 'outcome', '?')})")
        release, through = pd.Timestamp(r.release_date), pd.Timestamp(r.data_through)
        return {"release": release, "data_through": through, "days_before_release": int((release - through).days),
                "last_date": None, "last_pmms": float(r.last_pmms), "estimate": float(r.estimate),
                "sigma": float(r.sigma), "bias_fix": bool(r.bias_fix) if not pd.isna(r.bias_fix) else False}

    runner = ShadowRunner(conn, exch, mode="shadow", fetch_data=False, quiet=True,
                          series_provider=provider, estimator=estimator,
                          stop_file=_RecordedStop(exch), honor_stop_file=True,
                          allow_post=(strategy != "taker_only"),
                          fill_model="optimistic" if fill_rule == "trades_or_quotes" else "conservative",
                          strategy=strategy, exch=exch)
    timeline = [(ts, 0, None) for ts, _ in rec.startups] + [(int(r.ts), 1, r) for r in rec.checks.itertuples()]
    for ts, kind, r in sorted(timeline, key=lambda e: (e[0], e[1])):
        now = pd.Timestamp(ts, unit="s", tz="UTC")
        if kind == 0:
            exch.set_moment(ts)
            runner.restart(now)
        else:
            exch.set_check(r)
            runner.check(now)
    return conn, exch


class _RecordedStop:
    """Repeats the paper bot's kill-switch state: 'on' only at checks where it was on."""

    def __init__(self, exch: RecordedExchange):
        self.exch = exch

    def exists(self) -> bool:
        return self.exch.cur is not None and self.exch.cur.outcome == "stopped"


# ---------------------------------------------------------------------------------------------
# Checking the replay against the bot's own records
# ---------------------------------------------------------------------------------------------
_VOLATILE = ("order book unavailable", "fill check failed", "expired at cutoff; could not check",
             "expired at end of trading hours; could not check")


def norm_text(r) -> str:
    if r is None or (isinstance(r, float) and np.isnan(r)):
        return ""
    r = str(r)
    for prefix in _VOLATILE:
        if r.startswith(prefix):
            return prefix          # the rest is the exception text, which differs by design
    return r


ORDER_FIELDS = ["event_ticker", "ticker", "strike", "strike_type", "side", "kind", "price", "contracts", "fee",
                "fee_total", "p_model", "estimate", "sigma", "bid", "ask", "placed_ts", "status", "status_note",
                "filled_ts", "result", "pnl", "week_key", "expires_ts", "closed_ts", "parent_id"]
DECISION_FIELDS = ["startup", "ts", "ticker", "strike", "p_model", "bid", "ask", "action", "reason", "side", "kind",
                   "price", "contracts", "edge", "fee_estimate", "order_no"]
CHECK_FIELDS = ["ts", "outcome", "release_date", "data_through", "last_pmms", "estimate", "sigma", "bias_fix",
                "event_ticker", "close_ts", "week_key", "committed", "balance", "fee_type", "fee_multiplier",
                "fee_source", "api_failures"]


def _same(x: pd.Series, y: pd.Series) -> np.ndarray:
    xn, yn = pd.to_numeric(x, errors="coerce"), pd.to_numeric(y, errors="coerce")
    num = (xn.notna() | x.isna()) & (yn.notna() | y.isna())
    a = np.isclose(xn.to_numpy(dtype=float), yn.to_numpy(dtype=float), rtol=0, atol=1e-9) | (xn.isna() & yn.isna()).to_numpy()
    s = (x.astype(object).where(x.notna(), "").astype(str).to_numpy() ==
         y.astype(object).where(y.notna(), "").astype(str).to_numpy())
    return np.where(num.to_numpy(), a, s)


def compare_table(a: pd.DataFrame, b: pd.DataFrame, fields: list[str], name: str, context) -> dict:
    n = min(len(a), len(b))
    a, b = a.reset_index(drop=True).iloc[:n], b.reset_index(drop=True).iloc[:n]
    bad = np.zeros(n, dtype=bool)
    counts = Counter()
    first = None
    for f in fields:
        ok = _same(a[f], b[f])
        counts.update({f: int((~ok).sum())} if (~ok).any() else {})
        bad |= ~ok
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        cols = [f for f in fields if not _same(a[f].iloc[[i]], b[f].iloc[[i]])[0]]
        first = f"{name} #{i + 1} ({context(a.iloc[i])}): " + "; ".join(
            f"{c} bot={a[c].iloc[i]!r} shadow={b[c].iloc[i]!r}" for c in cols)
    return {"differing": int(bad.sum()), "fields": dict(counts), "first": first}


def reproduction(rec: Recorded, conn) -> dict:
    """Does the shadow baseline make exactly the bot's recorded orders, decisions and checks,
    including fees, model odds, quotes, settlements, balances and failure counts?"""
    out = {}
    a = rec.orders.sort_values("id").reset_index(drop=True)
    b = pd.read_sql_query("SELECT * FROM paper_orders ORDER BY id", conn)
    for df in (a, b):
        df["status_note"] = df.status_note.map(norm_text)
    when = lambda r: f"{r.ticker} placed {et(r.placed_ts):%a %b %d %I:%M %p ET}"
    out["orders"] = dict(bot=len(a), shadow=len(b), **compare_table(a, b, ORDER_FIELDS, "order", when))

    def prep(d, order_ids):
        d = d.copy()
        rank = {i: k for k, i in enumerate(sorted(order_ids), 1)}
        d["order_no"] = d.order_id.map(lambda x: rank.get(int(x)) if pd.notna(x) else None)
        d["startup"] = d.check_id.isna().astype(int)
        d["reason"] = d.reason.map(norm_text)
        return d.reset_index(drop=True)
    da = prep(rec.decisions.sort_values("seq"), a.id)
    db = prep(pd.read_sql_query("SELECT rowid AS seq, * FROM decisions ORDER BY rowid", conn), b.id)
    dwhen = lambda r: f"{r.action} {r.ticker} at {et(r.ts):%a %b %d %I:%M %p ET}"
    out["decisions"] = dict(bot=len(da), shadow=len(db), **compare_table(da, db, DECISION_FIELDS, "decision", dwhen))

    ca = rec.checks.reset_index(drop=True)
    cb = pd.read_sql_query("SELECT * FROM checks ORDER BY ts, id", conn)
    cwhen = lambda r: f"check at {et(r.ts):%a %b %d %I:%M %p ET}"
    out["checks"] = dict(bot=len(ca), shadow=len(cb), **compare_table(ca, cb, CHECK_FIELDS, "check", cwhen))
    n = min(len(ca), len(cb))
    msg = (ca.message.iloc[:n].map(norm_text).to_numpy() != cb.message.iloc[:n].map(norm_text).to_numpy()) & \
          (ca.outcome.iloc[:n].to_numpy() != "error")
    out["checks"]["messages differing (informational)"] = int(msg.sum())

    out["match"] = all(out[k]["bot"] == out[k]["shadow"] and out[k]["differing"] == 0
                       for k in ("orders", "decisions", "checks"))
    return out


def opportunities(rec: Recorded, conn) -> dict:
    """Did the shadow look at exactly the strikes the bot looked at, at every check?"""
    def sets(d):
        d = d[d.check_id.notna() & d.action.isin(["place", "keep", "skip"]) &
              ~d.reason.astype(str).str.startswith("fill check failed")]
        return d.groupby("ts").ticker.agg(frozenset).to_dict()
    a = sets(rec.decisions)
    b = sets(pd.read_sql_query("SELECT * FROM decisions", conn))
    diff = sorted(ts for ts in set(a) | set(b) if a.get(ts, frozenset()) != b.get(ts, frozenset()))
    ex = []
    for ts in diff[:3]:
        miss, extra = a.get(ts, frozenset()) - b.get(ts, frozenset()), b.get(ts, frozenset()) - a.get(ts, frozenset())
        ex.append(f"{et(ts):%a %b %d %I:%M %p}: bot-only {sorted(miss)} shadow-only {sorted(extra)}")
    return {"checks where the bot looked at strikes": len(a), "checks where the strikes differ": len(diff),
            "examples": ex}


def metadata_check(rec: Recorded) -> dict:
    """Where each strike's market details came from, and whether Kalshi's own list (when the
    database has it) agrees with the close time the bot recorded."""
    src = Counter(x["type_source"] for x in rec.tickers.values())
    bad = []
    for t, x in rec.tickers.items():
        m = rec.market_meta.get(t)
        if m and m.get("close_time"):
            if int(pd.Timestamp(m["close_time"]).timestamp()) != rec.events[x["event"]]["close_ts"]:
                bad.append(t)
    return {"strike type from Kalshi's list": src.get("Kalshi market list", 0),
            "from the bot's own orders": src.get("bot order", 0),
            "ASSUMED 'above X' (not recorded)": src.get("ASSUMED ('above X')", 0),
            "close time differs from Kalshi's list": len(bad), "examples": bad[:5]}


def settlement_check(rec: Recorded) -> dict:
    """Kalshi's results for the bot's orders vs. Freddie Mac's print in the database.
    No print = UNVERIFIED, never counted as a match."""
    f = rec.orders[rec.orders.result.notna()]
    out = {"matched": 0, "MISMATCHED": 0, "UNVERIFIED (no Freddie Mac print)": 0, "mismatches": []}
    for t, r in zip(f.ticker, f.result):
        pm = rec.pmms_result(t)
        if pm is None:
            out["UNVERIFIED (no Freddie Mac print)"] += 1
        elif pm == r:
            out["matched"] += 1
        else:
            out["MISMATCHED"] += 1
            out["mismatches"].append(t)
    out["mismatches"] = out["mismatches"][:10]
    return out


# ---------------------------------------------------------------------------------------------
# Coverage and results
# ---------------------------------------------------------------------------------------------
def coverage(rec: Recorded, trade_status: dict) -> pd.DataFrame:
    rows = []
    every = config.CHECK_EVERY_MINUTES * 60
    d = rec.decisions
    for ev, info in sorted(rec.events.items(), key=lambda kv: kv[1]["close_ts"]):
        close = info["close_ts"]
        start = close - config.TRADE_DAYS_BEFORE_CLOSE * 86400
        cutoff = close - config.NO_TRADE_FINAL_MINUTES * 60
        c = rec.checks[(rec.checks.ts >= start) & (rec.checks.ts < cutoff)]
        slots = np.arange(((start + every - 1) // every) * every, cutoff, every)
        cts = np.sort(c.ts.to_numpy())
        covered = int(sum(1 for m in slots if np.searchsorted(cts, m, "left") < np.searchsorted(cts, m + every, "left")))
        times = np.sort(np.concatenate([[start], cts, [cutoff]]))
        gap = float(np.diff(times).max() / 3600) if len(times) > 1 else np.nan
        tick = [t for t, x in rec.tickers.items() if x["event"] == ev]
        s = rec.snaps[rec.snaps.ticker.isin(tick)]
        dd = d[d.ticker.isin(tick)]
        rel = info["release"]
        actual = rec.pmms_by_release.get(pd.Timestamp(rel).date()) if rel else None
        known_at, how = rec.settle_time(ev)
        src = Counter(rec.tickers[t]["type_source"] for t in tick)
        ts_ = [trade_status.get(t, "missing") for t in tick]
        rows.append({
            "event": ev, "series": info["series"], "closes (ET)": et(close).strftime("%a %b %d %I:%M %p"),
            "first check (ET)": et(c.ts.min()).strftime("%a %I:%M %p") if len(c) else "-",
            "bot started late": bool(len(c) and c.ts.min() > start + 2 * every),
            "checks in window": len(c), "30-min slots": len(slots), "slots with a check": covered,
            "share observed": covered / len(slots) if len(slots) else np.nan, "longest gap (h)": gap,
            "restarts in window": sum(1 for t, _ in rec.startups if start <= t <= close),
            "checks with failed calls": int((c.api_failures.fillna(0) > 0).sum()),
            "checks with no estimate": int(c.estimate.isna().sum()),
            "strikes looked at": len(tick), "book snapshots": len(s),
            "books not recorded": int(dd.reason.astype(str).str.startswith("order book unavailable").sum()),
            "snapshots missing sizes": int((s.best_ask.notna() & s.ask_size.isna()).sum()
                                           + (s.best_bid.notna() & s.bid_size.isna()).sum()),
            "strike type: Kalshi list": src.get("Kalshi market list", 0), "strike type: bot order": src.get("bot order", 0),
            "strike type: ASSUMED": src.get("ASSUMED ('above X')", 0),
            "Freddie Mac print": actual if actual is not None else "not yet",
            "settlement timing": (f"observed {et(known_at):%a %I:%M %p}" if how == "observed" else "ASSUMED close + 2h"),
            "trade data complete": f"{sum(x.startswith('complete') for x in ts_)} of {len(tick)}",
        })
    return pd.DataFrame(rows)


def weekly(conn, rec: Recorded, label: str) -> pd.DataFrame:
    o = pd.read_sql_query("SELECT * FROM paper_orders", conn)
    rows = []
    for ev, info in sorted(rec.events.items(), key=lambda kv: kv[1]["close_ts"]):
        wk = et(info["close_ts"]).date().isoformat()
        g = o[o.week_key == wk]
        f = g[g.status == "filled"]
        mid = (f.bid + f.ask) / 2
        side_mid = np.where(f.side == "YES", mid, 1 - mid)
        side_p = np.where(f.side == "YES", f.p_model, 1 - f.p_model)
        settled = len(f) == 0 or f.pnl.notna().all()
        _, how = rec.settle_time(ev)
        rows.append({
            "strategy": label, "week": wk, "series": info["series"], "orders placed": int(g.parent_id.isna().sum()),
            "taker contracts": int(f[f.kind == "take"].contracts.sum()),
            "maker contracts": int(f[f.kind == "post"].contracts.sum()),
            "cost": float((f.price * f.contracts + f.fee_total).sum()), "fees": float(f.fee_total.sum()),
            "paid vs mid": float(((f.price - side_mid) * f.contracts).sum()),
            "model chance (fills)": float(np.mean(side_p)) if len(f) else np.nan,
            "status": ("no fills" if len(f) == 0 else "settled") if settled else "PENDING",
            "settlement timing": how if len(f) else "-",
            "profit": float(f.pnl.sum()) if settled else np.nan,
        })
    return pd.DataFrame(rows)


def summarize(w: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (strategy, series), g in w.groupby(["strategy", "series"], sort=False):
        s = g[g.status != "PENDING"].sort_values("week")
        cum = s.profit.cumsum()
        dd = float((cum.cummax().clip(lower=0) - cum).max()) if len(cum) else 0.0
        rows.append({"strategy": strategy, "series": series, "settled weeks": len(s),
                     "weeks with fills": int((s.status == "settled").sum()), "pending weeks": int((g.status == "PENDING").sum()),
                     "profit (settled)": float(s.profit.sum()), "worst week": float(s.profit.min()) if len(s) else np.nan,
                     "max drawdown": dd, "taker contracts": int(g["taker contracts"].sum()),
                     "maker contracts": int(g["maker contracts"].sum()), "fees": float(g.fees.sum()),
                     "paid vs mid": float(g["paid vs mid"].sum())})
    return pd.DataFrame(rows)


def taker_depth(conn) -> dict:
    """How often a purchase at the ask was capped by the size displayed at the best price
    (the paper bot never reaches past the best price level)."""
    o = pd.read_sql_query("SELECT * FROM paper_orders WHERE kind = 'take'", conn)
    b = pd.read_sql_query("SELECT check_id, ticker, best_bid, best_ask, bid_size, ask_size FROM book_snapshots", conn)
    m = o.merge(b, on=["check_id", "ticker"], how="left")
    shown = np.where(m.side == "YES", m.ask_size, m.bid_size).astype(float)
    capped = (~np.isnan(shown)) & (m.contracts.to_numpy(dtype=float) >= np.floor(shown))
    return {"purchases at the ask": len(m), "capped by displayed size": int(capped.sum()),
            "contracts bought": int(m.contracts.sum()),
            "median size shown at best price": float(np.nanmedian(shown)) if len(m) and (~np.isnan(shown)).any() else np.nan}


def differences(base_conn, conn) -> dict:
    key = ["ticker", "side", "kind", "price", "placed_ts"]
    a = pd.read_sql_query("SELECT * FROM paper_orders WHERE status = 'filled'", base_conn)[key + ["contracts", "pnl"]]
    b = pd.read_sql_query("SELECT * FROM paper_orders WHERE status = 'filled'", conn)[key + ["contracts", "pnl"]]
    m = a.merge(b, on=key, how="outer", suffixes=("_base", "_alt"), indicator=True)
    only_b, only_a = m[m._merge == "right_only"], m[m._merge == "left_only"]
    both = m[m._merge == "both"]
    return {"fills in both": len(both), "same size": int((both.contracts_base == both.contracts_alt).sum()),
            "only in this strategy": len(only_b), "their profit": float(only_b.pnl_alt.sum()),
            "only in baseline": len(only_a), "baseline profit on those": float(only_a.pnl_base.sum())}


def freeze_record(base_out: Path, ids: dict) -> str | None:
    """The first run's ids are kept in frozen_spec.json; later runs warn if code or settings changed."""
    p = base_out / "frozen_spec.json"
    if not p.exists():
        p.write_text(json.dumps(dict(ids, first_run=datetime.now().isoformat(timespec="seconds")), indent=2))
        return None
    old = json.loads(p.read_text())
    changed = [k for k in ("spec_id", "code_id", "config_id") if old.get(k) != ids[k]]
    if changed:
        return (f"{', '.join(changed)} changed since the first shadow report ({old.get('first_run')}): the code or "
                f"settings are not the ones frozen then, so this report isn't comparable with reports made before")
    return None


# ---------------------------------------------------------------------------------------------
def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--db", default=None, help=argparse.SUPPRESS)       # for tests
    ap.add_argument("--out", default=None, help=argparse.SUPPRESS)      # for tests
    ap.add_argument("--wait", type=int, default=120, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    db_path = Path(args.db) if args.db else config.DB_PATH
    base_out = Path(args.out) if args.out else config.DATA_DIR / "research" / "shadow"
    out_dir = base_out / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=False)
    LINES.clear()
    TABLES.clear()
    t0 = time.time()
    ids = {"spec_id": SPEC_ID, "code_id": code_id(), "config_id": config_id()}

    say(f"SHADOW STRATEGY REPORT   {datetime.now():%Y-%m-%d %H:%M}   research only; paper mode; no orders; "
        f"the bot and its database are not changed")
    say(f"Definitions frozen {FROZEN_ON}.  spec id {ids['spec_id']}  code id {ids['code_id']}  "
        f"config id {ids['config_id']}")
    for k, v in STRATEGIES.items():
        say(f"  {k:14s} {v}")
    say("Maker fill rules shown side by side:")
    for k, v in FILL_RULES.items():
        say(f"  {k:17s} {v}")
    say("  " + NOT_BOUNDS)
    changed = freeze_record(base_out, ids)

    mem, mid_check = snapshot_between_checks(db_path, wait_s=getattr(args, "wait", 120))
    rec = Recorded(mem, Path(db_path).parent / "backups")
    mem.close()
    if rec.checks.empty:
        say("\nNo paper-trading checks recorded yet. Run the paper bot (start_bot), then try again.")
        (out_dir / "report.txt").write_text("\n".join(LINES), encoding="utf-8")
        return {"out_dir": out_dir, "ids": ids}
    say(f"\nRecorded paper checks: {len(rec.checks)} from {et(rec.checks.ts.min()):%a %b %d %I:%M %p} to "
        f"{et(rec.checks.ts.max()):%a %b %d %I:%M %p ET}; weekly markets: {len(rec.events)}; strikes looked at: "
        f"{len(rec.tickers)}; book snapshots: {len(rec.snaps)}; bot orders: {len(rec.orders)}; "
        f"restarts found: {len(rec.startups)} ({rec.restart_note}).")

    client = None
    if not args.offline:
        try:
            from bot.kalshi_client import KalshiClient
            client = KalshiClient()
        except Exception as exc:
            say(f"Kalshi trade data download unavailable ({exc}).")
    trades, trade_status, trade_cover = load_trades(rec, base_out / "kalshi_trades_cache.db", client)

    runs = {}
    for rule in FILL_RULES:
        for strat in STRATEGIES:
            if strat == "taker_only" and rule != "zero_maker_fill":
                continue          # no posted orders, so the fill rule doesn't matter
            runs[(strat, rule)] = replay(rec, strat, rule, trades, trade_cover)
    for rule in ("trades", "trades_or_quotes"):
        runs[("taker_only", rule)] = runs[("taker_only", "zero_maker_fill")]

    rep = reproduction(rec, runs[("baseline", "trades")][0])
    opp = opportunities(rec, runs[("baseline", "trades")][0])
    sett = settlement_check(rec)
    problems_all = []
    if mid_check:
        problems_all.append(mid_check + " (run it again in a minute)")
    if not rep["match"]:
        problems_all.append("the shadow baseline does not reproduce the bot's records")
    if opp["checks where the strikes differ"]:
        problems_all.append("the shadow looked at different strikes than the bot")
    if sett["MISMATCHED"]:
        problems_all.append("Kalshi results disagree with Freddie Mac's print")
    if sett["UNVERIFIED (no Freddie Mac print)"]:
        problems_all.append(f"{sett['UNVERIFIED (no Freddie Mac print)']} settled order(s) can't be cross-checked "
                            f"against Freddie Mac yet (print not in the database)")
    meta = metadata_check(rec)
    if meta["close time differs from Kalshi's list"]:
        problems_all.append("recorded close times differ from Kalshi's market list")
    rule_problems = {}
    for rule in FILL_RULES:
        p = list(problems_all)
        if rule != "zero_maker_fill":
            gaps = set().union(*[runs[(s, rule)][1].no_trade_data | runs[(s, rule)][1].incomplete_trade
                                 for s in STRATEGIES])
            if gaps:
                p.append(f"trade data missing or incomplete for {len(gaps)} strike(s) with posted orders")
        unk = set().union(*[runs[(s, rule)][1].unknown_results for s in STRATEGIES])
        if unk:
            p.append(f"settlement result unknown for {len(unk)} strike(s)")
        rule_problems[rule] = p
    label = lambda rule: "VERIFIED INPUTS" if not rule_problems[rule] else "UNVERIFIED: " + "; ".join(rule_problems[rule])

    section("VERIFICATION STATUS")
    for rule in FILL_RULES:
        say(f"  {rule:17s} {label(rule)}")
    if changed:
        say(f"  WARNING: {changed}")
    assumed = set().union(*[runs[k][1].assumed_settlement for k in runs])
    if assumed:
        say(f"  Settlement timing ASSUMED (close + {config.SIM_SETTLE_DELAY_HOURS}h, not seen by the bot) for: "
            f"{', '.join(sorted(assumed))}")
    say(f"  Restarts: {len(rec.startups)} replayed; {rec.restart_note}.")

    section("1. WHAT WAS RECORDED (nothing below is invented; gaps are reported, not filled)")
    cov = coverage(rec, trade_status)
    show(cov.set_index("event").T, name="coverage")
    every = config.CHECK_EVERY_MINUTES * 60
    ts = rec.checks.ts.to_numpy()
    gaps = [(a, b) for a, b in zip(ts[:-1], ts[1:]) if b - a > 2 * every
            and not any(a < s <= b for s, _ in rec.startups)]
    if gaps:
        say(f"Gaps over {2 * config.CHECK_EVERY_MINUTES} min with no restart record (computer asleep, or a restart "
            f"not recorded; the bot's in-memory state across these is uncertain): " +
            ", ".join(f"{et(a):%a %I:%M %p}-{et(b):%a %I:%M %p}" for a, b in gaps[:8]) + (" ..." if len(gaps) > 8 else ""))
    say("Market details used for the strikes the bot looked at: " +
        ", ".join(f"{k} {v}" for k, v in meta.items() if k != "examples") +
        (f"  e.g. {meta['examples']}" if meta["examples"] else ""))
    if len(rec.unfinished):
        say(f"Checks that never finished (bot closed or crashed mid-check): {len(rec.unfinished)} at " +
            ", ".join(f"{et(t):%a %I:%M %p}" for t in rec.unfinished.ts[:5]))
    say("Settlement check (Kalshi's result for each bot order vs. Freddie Mac's print): " +
        ", ".join(f"{k} {v}" for k, v in sett.items() if k != "mismatches") +
        (f"  <-- {', '.join(sett['mismatches'])}" if sett["mismatches"] else ""))

    section("2. CAN THE SHADOW REPRODUCE THE BOT? (baseline, the bot's own fill rule)")
    say("Compared field by field: every order (fees, model odds, quotes, sizes, fills, results, profit, timing),")
    say("every decision (including startup cleanups), and every check (outcome, estimate, fees, balance, committed")
    say("money, failed calls).")
    for k in ("orders", "decisions", "checks"):
        r = rep[k]
        say(f"  {k:10s} bot {r['bot']}, shadow {r['shadow']}, rows that differ {r['differing']}"
            + (f", by field {r['fields']}" if r["fields"] else ""))
        if r["first"]:
            say(f"             first difference: {r['first']}")
    say(f"  check messages that differ (informational only): {rep['checks']['messages differing (informational)']}")
    say(f"  strikes looked at: {opp['checks where the bot looked at strikes']} checks, "
        f"{opp['checks where the strikes differ']} differ" + (f"; e.g. {opp['examples']}" if opp["examples"] else ""))
    say(f"  RESULT: {'MATCH' if rep['match'] else 'NO MATCH - every comparison below is UNVERIFIED'}")
    if args.offline:
        say("  (Offline: the bot's own fill rule needs Kalshi's trade data, so the baseline can't be reproduced "
            "without downloading it. Run without --offline to verify.)")
    miss = runs[("baseline", "trades")][1].no_trade_data | runs[("baseline", "trades")][1].incomplete_trade
    if miss:
        say(f"  Trade data missing/incomplete for {len(miss)} strike(s), so those fills can't be checked: "
            f"{', '.join(sorted(miss)[:8])}")

    section("3. SIDE BY SIDE, BY WEEK (KX30YMORTW and KXFRM kept separate; PENDING = not settled yet, no profit counted)")
    say(NOT_BOUNDS)
    all_weeks = []
    for rule, text in FILL_RULES.items():
        say("")
        say(f"--- Fill rule: {rule}. {text}")
        say(f"--- {label(rule)}")
        w = pd.concat([weekly(runs[(s, rule)][0], rec, s) for s in STRATEGIES], ignore_index=True)
        w.insert(0, "fill rule", rule)
        w.insert(1, "verification", "VERIFIED INPUTS" if not rule_problems[rule] else "UNVERIFIED")
        all_weeks.append(w)
        for series, g in w.groupby("series"):
            say(f"[{series}]")
            show(g.drop(columns=["fill rule", "verification", "series"]).set_index(["week", "strategy"])
                 .sort_index(level=0, sort_remaining=False))
        show(summarize(w).set_index(["strategy", "series"]), "Totals:" if not rule_problems[rule] else "Totals (UNVERIFIED):")
        rows = [dict(strategy=s, **differences(runs[("baseline", rule)][0], runs[(s, rule)][0]))
                for s in STRATEGIES if s != "baseline"]
        show(pd.DataFrame(rows).set_index("strategy"), "Fills compared with the baseline (same fill rule):")
        show(pd.DataFrame([dict(strategy=s, **taker_depth(runs[(s, rule)][0])) for s in STRATEGIES]).set_index("strategy"),
             "Purchases at the ask vs. the recorded depth (the bot only buys at the best price, up to the size shown):")
        gaps_ = runs[("baseline", rule)][1].missing
        if gaps_:
            say(f"Not recorded, so not traded in any strategy: {len(gaps_)} item(s), e.g. {gaps_[:3]}")
    TABLES["weekly"] = pd.concat(all_weeks, ignore_index=True)

    section("4. WHAT THIS CAN AND CAN'T TELL YOU")
    for line in [
        "VERIFIED from the recordings (when section 2 says MATCH): the estimate, the full order books, the fees each",
        "  check used, failed calls, restarts, and when the bot saw each market settle. Taker purchases use the",
        "  recorded best ask and its displayed size, exactly as the paper bot does.",
        "ASSUMED: whether a POSTED order would have filled. 'trades' needs a Kalshi trade through our price; even",
        "  then our place in the queue is unknown. 'trades_or_quotes' is optimistic. 'zero_maker_fill' counts no",
        "  maker fills. " + NOT_BOUNDS,
        "  Settlement timing is ASSUMED (close + 2h) only for weeks where the bot held no position to observe it.",
        "  Snapshots every 30 minutes can't show what happened between checks.",
        "NOT KNOWABLE without real orders: queue position, partial fills, and whether our own orders would have",
        "  moved the market. A few weeks can't separate the strategies: wait for many settled weeks.",
        f"Strategies were fixed on {FROZEN_ON} before these weeks settled; nothing here was tuned on them.",
    ]:
        say(line)
    say(f"\nDone in {time.time() - t0:.0f}s. Report and tables saved to {out_dir}")
    (out_dir / "report.txt").write_text("\n".join(LINES), encoding="utf-8")
    for name, df in TABLES.items():
        df.to_csv(out_dir / f"{name}.csv")
    return {"out_dir": out_dir, "reproduction": rep, "opportunities": opp, "settlement": sett, "runs": runs,
            "metadata": meta, "mid_check": mid_check,
            "rec": rec, "coverage": cov, "weekly": TABLES["weekly"], "trade_status": trade_status,
            "rule_problems": rule_problems, "ids": ids, "changed": changed}


if __name__ == "__main__":
    main()
