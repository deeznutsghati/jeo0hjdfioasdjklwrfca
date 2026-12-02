"""Paper-trading runner. The week-by-week backtest drives this same class, so the
backtest and the paper bot share every rule.

Each check:
  1. Expire any order past its cutoff (no network needed).
  2. Settle finished trades.
  3. Stop if halted, the kill switch is on, or the balance is below the pause level.
  4. Update data, compute the estimate, run data sanity checks.
  5. Find this week's Kalshi market; confirm its close date matches our release date.
  6. If within CANCEL_BUFFER_MINUTES of the cutoff (close - 15 min): cancel everything.
  7. Record fills on open orders (only fills before each order's cutoff count).
  8. For each strike near the estimate: save the full order book, decide, and place,
     keep, reprice, cancel or skip. Every decision is logged with its reason.
  9. Check the risk limits again. Any breach cancels everything and halts trading.

Safeguards for the 15-minute cutoff:
  - Every order carries expires_ts = close - 15 min. A fill after that time never counts.
  - The loop wakes up CANCEL_BUFFER_MINUTES before every known cutoff, not just every 30 min.
  - After a crash, restart, sleep or lost connection, the first thing a check does is
    expire overdue orders, using only the local database.
Trading hours (config.TRADING_HOURS, e.g. 8 AM-8 PM Central): no new orders outside them, and
every order also expires at the end of the trading day, so nothing rests overnight.

Fills on posted orders (config.FILL_VOLUME_CAP): an hour that shows a trade through our price
fills at most the contracts Kalshi reports traded in that hour, so big orders can fill in parts.
Each part becomes its own filled row (parent_id = the order it came from).

In paper mode no order ever leaves this computer. Live trading is not built.
"""
from __future__ import annotations

import json
import math
import numbers
import time

import pandas as pd

import config
from bot.data_layer import load_series, update_all
from bot.estimate import current_estimate
from bot.kalshi_client import parse_candles, parse_market, parse_orderbook
from bot.risk import RiskManager
from bot.strategy import FALLBACK_FEES, decide_with_reason, fees_from_series, fill_evidence, model_prob

ET = "America/New_York"


def _series_of(event_ticker: str) -> str:
    return event_ticker.split("-")[0]


def _ts(t: pd.Timestamp) -> int:
    return int(t.timestamp())


_FROM_CONFIG = object()


def _local(t) -> pd.Timestamp:
    t = pd.Timestamp(int(t), unit="s", tz="UTC") if isinstance(t, numbers.Real) else pd.Timestamp(t)
    return t.tz_convert(config.TRADING_TIMEZONE)


def _minutes(x) -> int:
    """A time of day as minutes after midnight: 8, (6, 30) or "06:30"."""
    if isinstance(x, str):
        h, m = x.split(":")
        return int(h) * 60 + int(m)
    if isinstance(x, (tuple, list)):
        return int(x[0]) * 60 + int(x[1])
    return int(x) * 60


def _span(hours) -> tuple[int, int]:
    return _minutes(hours[0]), _minutes(hours[1])


def in_trading_hours(now, hours) -> bool:
    """True if `now` is inside the trading window (local time), or if there is none.
    (start, end) with start < end is a daytime window, e.g. 8 AM-8 PM. With start > end it runs
    through midnight, e.g. ("08:00", "06:30") = all day except 6:30-8 AM."""
    if not hours:
        return True
    start, end = _span(hours)
    loc = _local(now)
    t = loc.hour * 60 + loc.minute
    return start <= t < end if start < end else (t >= start or t < end)


def _next_at(now, minutes: int) -> int:
    """Unix time of the next moment after `now` when the local clock reads `minutes` after midnight."""
    loc = _local(now)
    at = lambda d: d.replace(hour=minutes // 60, minute=minutes % 60, second=0, microsecond=0, nanosecond=0)
    t = at(loc)
    if t <= loc:
        t = at(loc + pd.Timedelta(days=1))
    return _ts(t)


def day_end_ts(now, hours) -> int:
    """Unix time of the next end of the trading window (local), e.g. 8 PM or 6:30 AM Central."""
    return _next_at(now, _span(hours)[1])


def next_open_ts(now, hours) -> int:
    """Unix time of the next start of the trading window (local), e.g. 8 AM Central."""
    return _next_at(now, _span(hours)[0])


def is_window_end(ts_, hours) -> bool:
    """True if this time is exactly the end of the trading window (an order expiring then)."""
    loc = _local(ts_)
    return loc.hour * 60 + loc.minute == _span(hours)[1] and loc.second == 0


def just_after_end(now, hours, minutes: int = 30) -> bool:
    """True in the first `minutes` after the window ends (the closing check that records expiries)."""
    start, end = _span(hours)
    loc = _local(now)
    return 0 <= (loc.hour * 60 + loc.minute - end) % 1440 < minutes


def hours_text(hours) -> str:
    def h(m):
        hh, mm = divmod(m, 60)
        return f"{(hh - 1) % 12 + 1}{':%02d' % mm if mm else ''} {'AM' if hh < 12 else 'PM'}"
    start, end = _span(hours)
    if start < end:
        return f"{h(start)}-{h(end)} {config.TRADING_TIMEZONE_NAME}"
    return f"all hours except {h(end)}-{h(start)} {config.TRADING_TIMEZONE_NAME}"


def _finite(*xs) -> bool:
    return all(x is not None and isinstance(x, (int, float)) and math.isfinite(x) for x in xs)


class Runner:
    def __init__(self, conn, client, *, mode: str = "paper", fetch_data: bool = True, quiet: bool = False,
                 series_provider=None, estimator=None, stop_file=None, honor_stop_file: bool = True,
                 assumed_depth: int | None = None, allow_post: bool = True, honor_pause: bool = True,
                 fill_model: str | None = None, trading_hours=_FROM_CONFIG, volume_cap=_FROM_CONFIG):
        if not config.PAPER_MODE:
            raise RuntimeError("Live trading isn't built. Set PAPER_MODE = True in config.py.")
        self.conn, self.client, self.mode = conn, client, mode
        self.fetch_data, self.quiet = fetch_data, quiet
        self.series_provider = series_provider or self._db_series
        self.estimator = estimator or current_estimate
        self.risk = RiskManager(conn, stop_file)
        self.honor_stop_file = honor_stop_file
        self.assumed_depth = assumed_depth
        self.allow_post = allow_post
        self.honor_pause = honor_pause
        self.halted = False
        self.consecutive_errors = 0
        self.watch_cutoffs: set[int] = set()
        self.fill_model = fill_model or config.FILL_MODEL
        if self.fill_model not in ("conservative", "optimistic"):
            raise ValueError("fill_model must be 'conservative' or 'optimistic'")
        self._fees: dict[str, tuple] = {}       # series -> (FeeSchedule, info); successes only
        self._failures: list[str] = []          # failed Kalshi/FRED calls during the current check
        self.trading_hours = config.TRADING_HOURS if trading_hours is _FROM_CONFIG else trading_hours
        self.volume_cap = config.FILL_VOLUME_CAP if volume_cap is _FROM_CONFIG else bool(volume_cap)

    def restore_state(self) -> None:
        """For runs that start fresh every time (scheduled runs): pick up the failed-checks-in-a-row
        count and a halt from the database, so a new process doesn't silently reset them.
        A halt stays until someone resumes the bot (resume())."""
        n = 0
        for outcome, fails in self.conn.execute(
                "SELECT outcome, api_failures FROM checks WHERE mode = ? AND outcome != 'running' "
                "ORDER BY ts DESC, id DESC LIMIT 100", (self.mode,)):
            if outcome == "error" or (fails or 0) > 0:
                n += 1
            else:
                break
        self.consecutive_errors = n
        halt = self.conn.execute("SELECT MAX(ts) FROM checks WHERE mode = ? AND outcome = 'halted'",
                                 (self.mode,)).fetchone()[0]
        resumed = [int(pd.Timestamp(t).timestamp()) for (t,) in
                   self.conn.execute("SELECT ts FROM bot_log WHERE message LIKE 'RESUMED%'")]
        self.halted = halt is not None and (not resumed or max(resumed) < halt)

    def resume(self, now) -> None:
        """Clear a halt (a person decided it's safe). Recorded in the log."""
        self.halted = False
        self.log("RESUMED by user: halt cleared.", now)
        self.conn.commit()

    # ---------- small helpers ----------
    def _call(self, what: str, fn, *args, **kwargs):
        """Every call to Kalshi goes through here, so ANY failure counts toward the
        consecutive-failure rule, even when the check carries on without that piece."""
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            self._failures.append(f"{what}: {type(exc).__name__}: {str(exc)[:150]}")
            raise

    def _db_series(self, now):
        return tuple(load_series(self.conn, s) for s in
                     (config.PMMS_SERIES, config.DAILY_MORTGAGE_SERIES, config.TREASURY_10Y_SERIES))

    def log(self, msg: str, now: pd.Timestamp) -> None:
        if not self.quiet:
            print(f"[{now.tz_convert(ET):%a %b %d %I:%M %p ET}] {msg}")
        self.conn.execute("INSERT INTO bot_log VALUES (?, ?)", (now.isoformat(timespec="seconds"), msg))

    def _orders(self, where: str, params=()) -> list[dict]:
        cur = self.conn.execute(f"SELECT * FROM paper_orders WHERE {where} ORDER BY id", params)
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def open_orders(self, ticker: str | None = None) -> list[dict]:
        return self._orders("status = 'open' AND ticker = ?", (ticker,)) if ticker else self._orders("status = 'open'")

    def _decision(self, cid, ts, ticker, strike, action, reason, p=None, bid=None, ask=None,
                  order=None, contracts=None, order_id=None, price=None, side=None, kind=None) -> None:
        self.conn.execute(
            "INSERT INTO decisions (check_id, ts, ticker, strike, p_model, bid, ask, action, reason, side, kind, "
            "price, contracts, edge, fee_estimate, order_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (cid, ts, ticker, strike, p, bid, ask, action, reason,
             order.side if order else side, order.kind if order else kind,
             order.price if order else price, contracts,
             order.edge if order else None, order.fee if order else None, order_id))

    def _close(self, o: dict, note: str, now_ts: int, cid, action: str = "cancel") -> None:
        self.conn.execute("UPDATE paper_orders SET status = 'cancelled', status_note = ?, closed_ts = ? "
                          "WHERE id = ? AND status = 'open'", (note, now_ts, o["id"]))
        self._decision(cid, now_ts, o["ticker"], o["strike"], action, note, order_id=o["id"],
                       price=o["price"], side=o["side"], kind=o["kind"], contracts=o["contracts"])

    def _fill(self, o: dict, fill_ts: int, note: str, now_ts: int, cid, now) -> None:
        self.conn.execute("UPDATE paper_orders SET status = 'filled', status_note = ?, filled_ts = ? "
                          "WHERE id = ? AND status = 'open'", (note, fill_ts, o["id"]))
        self._decision(cid, now_ts, o["ticker"], o["strike"], "fill", note, order_id=o["id"],
                       price=o["price"], side=o["side"], kind=o["kind"], contracts=o["contracts"])
        self.log(f"FILLED {o['ticker']} {o['side']} x{o['contracts']} @ ${o['price']:.2f} ({note})", now)

    def cancel_all(self, reason: str, now, cid=None) -> int:
        orders = self.open_orders()
        for o in orders:
            self._close(o, reason, _ts(now), cid)
        if orders:
            self.log(f"Cancelled {len(orders)} open order(s): {reason}", now)
        self.conn.commit()
        return len(orders)

    # ---------- fills ----------
    def _fill_time(self, o: dict, upto_ts: int):
        """(time, evidence) of the first full hour after placement, at or before the order's
        cutoff, that shows a fill under self.fill_model; (None, None) if none. Raises if Kalshi
        can't be reached."""
        last = min(upto_ts, o["expires_ts"]) if o.get("expires_ts") else upto_ts
        if last < o["placed_ts"] + 3600:
            return None, None
        c = self._candles(o, last)
        for r in c.itertuples():
            ev = fill_evidence(o["side"], o["price"], r.ask_low, r.bid_high, r.trade_low, r.trade_high, self.fill_model)
            if ev:
                return int(r.end_ts), ev
        return None, None

    def _candles(self, o: dict, last: int) -> pd.DataFrame:
        """Full hours after the order was placed, up to `last`. Raises if Kalshi can't be reached."""
        if hasattr(self.client, "candle_frame"):     # backtest exchange: same rows, no text round trip
            c = self._call(f"candles {o['ticker']}", self.client.candle_frame,
                           _series_of(o["event_ticker"]), o["ticker"], o["placed_ts"], last)
        else:
            raw = self._call(f"candles {o['ticker']}", self.client.candlesticks,
                             _series_of(o["event_ticker"]), o["ticker"], o["placed_ts"], last, 60)
            c = parse_candles(raw)
        return c[(c.end_ts >= o["placed_ts"] + 3600) & (c.end_ts <= last)]

    def _apply_capped_fills(self, o: dict, upto_ts: int, now_ts: int, cid, now, before_cutoff: bool = False) -> dict | None:
        """Volume-capped fills up to `upto_ts` (never past the order's expiry). Each full hour that
        shows a fill fills at most that hour's traded volume; hours already counted are skipped.
        Returns the order as it now stands if contracts are still unfilled, else None.
        Raises if Kalshi can't be reached (after recording any fills already found)."""
        last = min(upto_ts, o["expires_ts"]) if o.get("expires_ts") else upto_ts
        if last < o["placed_ts"] + 3600:
            return o
        done = self.conn.execute("SELECT MAX(filled_ts) FROM paper_orders WHERE parent_id = ?", (o["id"],)).fetchone()[0]
        c = self._candles(o, last)
        if done is not None:
            c = c[c.end_ts > done]
        for r in c.itertuples():
            ev = fill_evidence(o["side"], o["price"], r.ask_low, r.bid_high, r.trade_low, r.trade_high, self.fill_model)
            vol = r.volume
            qty = 0 if vol is None or pd.isna(vol) else int(math.floor(float(vol) + 1e-9))
            qty = min(qty, o["contracts"])
            if not ev or qty <= 0:
                continue
            note = f"{self._evidence_note(ev, before_cutoff)}; {vol:g} traded that hour"
            if qty == o["contracts"]:
                self._fill(o, int(r.end_ts), note, now_ts, cid, now)
                return None
            o = self._partial_fill(o, qty, int(r.end_ts), note, now_ts, cid, now)
        return o

    def _partial_fill(self, o: dict, qty: int, fill_ts: int, note: str, now_ts: int, cid, now) -> dict:
        """Split `qty` contracts off an open order as their own filled row. Price, fees and committed
        money are conserved exactly (fees split in proportion to contracts)."""
        total_fee = o["fee_total"] if o.get("fee_total") is not None else o["fee"] * o["contracts"]
        fee_per = total_fee / o["contracts"]
        part_fee = round(fee_per * qty, 10)
        k = self.conn.execute("SELECT COUNT(*) FROM paper_orders WHERE parent_id = ?", (o["id"],)).fetchone()[0] + 1
        child = {c: v for c, v in o.items() if c != "id"}
        child.update(contracts=qty, status="filled", status_note=f"{note} (part {k}: {qty} contracts)", filled_ts=fill_ts,
                     fee=fee_per, fee_total=part_fee, parent_id=o["id"], closed_ts=None,
                     client_order_id=f"{o.get('client_order_id') or o['id']}-part{k}")
        cols = list(child)
        child_id = self.conn.execute(f"INSERT INTO paper_orders ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                                     [child[c] for c in cols]).lastrowid
        left = o["contracts"] - qty
        self.conn.execute("UPDATE paper_orders SET contracts = ?, fee_total = ? WHERE id = ? AND status = 'open'",
                          (left, round(total_fee - part_fee, 10), o["id"]))
        self._decision(cid, now_ts, o["ticker"], o["strike"], "fill", f"{note} (part {k})", order_id=child_id,
                       price=o["price"], side=o["side"], kind=o["kind"], contracts=qty)
        self.log(f"PARTLY FILLED {o['ticker']} {o['side']} x{qty} @ ${o['price']:.2f} ({note}); {left} still open", now)
        return self._orders("id = ?", (o["id"],))[0]

    @staticmethod
    def _evidence_note(ev: str, before_cutoff: bool = False) -> str:
        what = "a trade printed through our price" if ev == "trade" else "the quote moved through our price (optimistic)"
        return what + (" before the cutoff" if before_cutoff else "")

    def update_fills(self, now, cid) -> None:
        now_ts = _ts(now)
        for o in self.open_orders():
            try:
                if self.volume_cap:
                    self._apply_capped_fills(o, now_ts, now_ts, cid, now)
                    continue
                t, ev = self._fill_time(o, now_ts)
            except Exception as exc:
                self._decision(cid, now_ts, o["ticker"], o["strike"], "skip", f"fill check failed: {exc}", order_id=o["id"])
                continue
            if t is not None:
                self._fill(o, t, self._evidence_note(ev), now_ts, cid, now)

    def sweep_expired(self, now, cid=None) -> int:
        """Close every open order past its cutoff. Checks for fills before the cutoff first;
        if Kalshi can't be reached the order is still closed (and the note says so)."""
        now_ts = _ts(now)
        n = 0
        for o in self._orders("status = 'open' AND (expires_ts IS NULL OR expires_ts <= ?)", (now_ts,)):
            if o.get("expires_ts") is None:
                self._close(o, "cancelled: placed by an older version without a cutoff", now_ts, cid, "expire")
                n += 1
                continue
            day_end = bool(self.trading_hours) and is_window_end(o["expires_ts"], self.trading_hours)
            what = f"expired at end of trading hours ({hours_text(self.trading_hours)})" if day_end else None
            try:
                if self.volume_cap:
                    left = self._apply_capped_fills(o, o["expires_ts"], now_ts, cid, now, before_cutoff=True)
                    if left is None:
                        continue
                    o = left
                    t = None
                else:
                    t, ev = self._fill_time(o, o["expires_ts"])
            except Exception as exc:
                o = (self._orders("id = ?", (o["id"],)) or [o])[0]
                if o["status"] != "open":
                    continue
                head = "expired at end of trading hours" if day_end else "expired at cutoff"
                self._close(o, f"{head}; could not check for earlier fills ({exc})", now_ts, cid, "expire")
                n += 1
                continue
            if t is not None:
                self._fill(o, t, self._evidence_note(ev, before_cutoff=True), now_ts, cid, now)
            else:
                self._close(o, what or "expired at cutoff (15 min before close)", now_ts, cid, "expire")
                n += 1
        if n:
            self.log(f"Closed {n} overdue order(s) (past their cutoff or the end of trading hours, or from an older version).", now)
        self.conn.commit()
        return n

    # ---------- settlement ----------
    def settle(self, now, cid) -> None:
        rows = self.conn.execute("SELECT DISTINCT ticker FROM paper_orders "
                                 "WHERE (status = 'filled' AND result IS NULL) OR status = 'open'").fetchall()
        tickers = [r[0] for r in rows]
        if not tickers:
            return
        info = {m["ticker"]: parse_market(m) for m in self._call("settlement lookup", self.client.markets_by_tickers, tickers)}
        now_ts = _ts(now)
        for t, mk in info.items():
            if pd.notna(mk["close_time"]) and now >= mk["close_time"]:
                for o in self.open_orders(t):
                    self._close(o, "market closed", now_ts, cid)
            if mk["result"] in ("yes", "no"):
                for o in self._orders("ticker = ? AND status = 'filled' AND result IS NULL", (t,)):
                    win = (o["side"] == "YES") == (mk["result"] == "yes")
                    fee_total = o["fee_total"] if o["fee_total"] is not None else o["fee"] * o["contracts"]
                    pnl = ((1.0 if win else 0.0) - o["price"]) * o["contracts"] - fee_total
                    self.conn.execute("UPDATE paper_orders SET result = ?, pnl = ? WHERE id = ?",
                                      (mk["result"], pnl, o["id"]))
                    self.log(f"Settled {t} {o['side']} x{o['contracts']} @ ${o['price']:.2f}: "
                             f"market said {mk['result'].upper()}, profit ${pnl:+.2f}", now)
        self.conn.commit()

    # ---------- market discovery ----------
    def current_event(self, release, now):
        markets, failures = [], []
        for series in config.KALSHI_SERIES:
            try:
                markets += [dict(m, _series=series) for m in self._call(f"market list {series}", self.client.markets,
                                                                         series, status="open")]
            except Exception as exc:
                failures.append(f"{series}: {exc}")
        if failures and not markets:
            raise ConnectionError("could not list Kalshi markets (" + "; ".join(failures) + ")")
        parsed = [parse_market(m) for m in markets]
        good = [m for m in parsed if m["strike"] is not None and pd.notna(m["close_time"]) and m["close_time"] > now
                and m["strike_type"] in ("greater", "greater_or_equal")
                and abs((m["close_time"].tz_convert(ET).date() - release.date()).days) <= 1]
        if not good:
            return None
        events: dict[str, list] = {}
        for m in good:
            events.setdefault(m["event_ticker"], []).append(m)
        event = max(events, key=lambda e: len(events[e]))
        return event, events[event]

    def _fees_for(self, series: str):
        """Fee schedule from Kalshi's series info (cached once it works). If Kalshi can't be
        reached, use the conservative fallback and count the failure."""
        if series not in self._fees:
            try:
                info = self._call(f"series info {series}", self.client.series, series) or {}
            except Exception:
                return FALLBACK_FEES, {}
            self._fees[series] = (fees_from_series(info), info)
        return self._fees[series]

    # ---------- one check ----------
    def check(self, now: pd.Timestamp | None = None) -> str:
        now = pd.Timestamp.now(tz="UTC") if now is None else now
        now_ts = _ts(now)
        cid = self.conn.execute("INSERT INTO checks (ts, mode, outcome, fill_model) VALUES (?, ?, 'running', ?)",
                                (now_ts, self.mode, self.fill_model)).lastrowid
        state: dict = {}
        self._failures = []
        try:
            outcome, msg = self._check(now, now_ts, cid, state)
        except Exception as exc:
            outcome, msg = "error", f"{type(exc).__name__}: {exc}"
            state["error"] = repr(exc)
            self.log(f"ERROR during check: {msg}. Will retry in {config.ERROR_RETRY_MINUTES} min.", now)
        failed = outcome == "error" or bool(self._failures)
        self.consecutive_errors = self.consecutive_errors + 1 if failed else 0
        if self._failures:
            self.log(f"{len(self._failures)} call(s) to Kalshi/FRED failed this check "
                     f"({self.consecutive_errors} of {config.MAX_CONSECUTIVE_ERRORS} in a row before cancelling "
                     f"everything): {self._failures[0]}", now)
        if self.consecutive_errors >= config.MAX_CONSECUTIVE_ERRORS:
            self.cancel_all(f"{self.consecutive_errors} checks in a row had failed calls", now, cid)
        errors = "; ".join(([state["error"]] if state.get("error") else []) + self._failures) or None
        self.conn.execute(
            "UPDATE checks SET outcome = ?, message = ?, release_date = ?, data_through = ?, last_pmms = ?, "
            "estimate = ?, sigma = ?, bias_fix = ?, event_ticker = ?, close_ts = ?, week_key = ?, committed = ?, "
            "balance = ?, fee_type = ?, fee_multiplier = ?, error = ?, api_failures = ?, fee_source = ? WHERE id = ?",
            (outcome, msg, state.get("release_date"), state.get("data_through"), state.get("last_pmms"),
             state.get("estimate"), state.get("sigma"), state.get("bias_fix"), state.get("event_ticker"),
             state.get("close_ts"), state.get("week_key"), state.get("committed"), self.risk.balance(),
             state.get("fee_type"), state.get("fee_multiplier"), errors, len(self._failures),
             state.get("fee_source"), cid))
        self.conn.commit()
        return outcome

    def _check(self, now, now_ts, cid, state) -> tuple[str, str]:
        self.sweep_expired(now, cid)
        try:
            self.settle(now, cid)
        except Exception as exc:
            self.log(f"Could not check settlements this time ({exc}).", now)

        if self.halted:
            self.cancel_all("bot halted after a failed risk check", now, cid)
            return "halted", "Halted after a failed risk check. Review, then restart the bot."
        if self.honor_stop_file and self.risk.stop_requested():
            self.cancel_all("kill switch (STOP file)", now, cid)
            self.log("STOP file found. Not trading. Delete the STOP file to resume.", now)
            return "stopped", "STOP file found"
        if self.honor_pause and self.risk.paused():
            self.cancel_all("balance below pause level", now, cid)
            msg = f"PAUSED: balance ${self.risk.balance():.2f} is below ${config.PAUSE_BELOW_BALANCE:.2f}."
            self.log(msg, now)
            return "paused", msg
        if self.trading_hours and not in_trading_hours(now, self.trading_hours):
            self.cancel_all("outside trading hours", now, cid)
            msg = f"Outside trading hours ({hours_text(self.trading_hours)}). No trading."
            self.log(msg, now)
            return "closed", msg

        if self.fetch_data:
            try:
                fails = update_all(self.conn) or []
            except Exception as exc:
                fails = [f"FRED update: {exc}"]
            if fails:
                self._failures.extend(fails)
                self.log(f"Data update failed ({fails[0]}); using saved data.", now)
        pmms, daily, t10 = self.series_provider(now)
        if len(pmms) < 60 or len(daily) < 60:
            self.cancel_all("not enough rate data", now, cid)
            return "no-data", "Not enough rate data to estimate."
        try:
            e = self.estimator(pmms, daily, t10)
        except Exception as exc:
            self.cancel_all("estimate failed", now, cid)
            state["error"] = repr(exc)
            return "error", f"Estimate failed: {exc}"
        state.update(release_date=e["release"].date().isoformat(), data_through=e["data_through"].date().isoformat(),
                     last_pmms=e["last_pmms"], estimate=e["estimate"], sigma=e["sigma"], bias_fix=int(e["bias_fix"]))
        est, sigma = e["estimate"], e["sigma"]
        if not _finite(est, sigma) or sigma <= 0:
            self.cancel_all("estimate is not a valid number", now, cid)
            return "error", "Estimate is not a valid number."
        if e["days_before_release"] > config.MAX_DATA_AGE_DAYS:
            self.cancel_all("rate data is stale", now, cid)
            msg = f"Daily rate data only runs through {e['data_through']:%a %b %d}. Waiting for fresher data."
            self.log(msg, now)
            return "waiting", msg
        if abs(est - e["last_pmms"]) > config.MAX_ESTIMATE_JUMP:
            self.cancel_all("estimate jumped too far from last week", now, cid)
            msg = (f"Estimate {est:.3f}% is more than {config.MAX_ESTIMATE_JUMP * 100:.0f} bp from last week's "
                   f"{e['last_pmms']:.2f}%. Likely a data problem; not trading.")
            self.log(msg, now)
            return "halted-data", msg

        found = self.current_event(e["release"], now)
        if found is None:
            msg = f"No open Kalshi market for the {e['release']:%a %b %d} release yet."
            self.log(msg, now)
            return "waiting", msg
        event, markets = found
        close = min(m["close_time"] for m in markets)
        close_ts = _ts(close)
        cutoff_ts = close_ts - config.NO_TRADE_FINAL_MINUTES * 60
        self.watch_cutoffs.add(cutoff_ts)
        close_day = close.tz_convert(ET).date()
        week_key = close_day.isoformat()
        state.update(event_ticker=event, close_ts=close_ts, week_key=week_key)
        fees, info = self._fees_for(_series_of(event))
        state.update(fee_type=info.get("fee_type"), fee_multiplier=info.get("fee_multiplier"), fee_source=fees.source)

        if close_day != e["release"].date():
            self.cancel_all("Kalshi's close date doesn't match our release date", now, cid)
            msg = (f"{event} closes {close_day:%a %b %d} but our calendar says the release is "
                   f"{e['release']:%a %b %d}. Not trading this week until that's checked.")
            self.log(msg, now)
            return "calendar-mismatch", msg
        if now_ts >= cutoff_ts - config.CANCEL_BUFFER_MINUTES * 60:
            self.cancel_all("market closes soon (15-minute cutoff)", now, cid)
            return "closing", f"{event} is inside its closing window; no orders."
        if now < close - pd.Timedelta(days=config.TRADE_DAYS_BEFORE_CLOSE):
            msg = (f"{event} closes {close.tz_convert(ET):%a %I:%M %p ET}. Trading starts "
                   f"{config.TRADE_DAYS_BEFORE_CLOSE} days before close.")
            self.log(msg, now)
            return "waiting", msg

        self.update_fills(now, cid)
        is_close_day = now.tz_convert(ET).date() == close_day
        near = sorted((m for m in markets if abs(m["strike"] - est) <= config.STRIKE_RANGE + 1e-9),
                      key=lambda m: m["strike"])
        actions = []
        for mk in near:
            a = self._trade_strike(mk, event, week_key, cutoff_ts, est, sigma, is_close_day, now, now_ts, cid, fees)
            if a:
                actions.append(a)
        self.conn.commit()

        problems = self.risk.violations(week_key)
        if problems:
            self.halted = True
            self.cancel_all("risk check failed", now, cid)
            msg = "CRITICAL risk check failed: " + "; ".join(problems) + ". Trading halted."
            self.log(msg, now)
            return "halted", msg

        state["committed"] = self.risk.committed(week_key)
        msg = (f"Estimate {est:.3f}% (typical miss {sigma * 100:.1f} bp). {event} closes "
               f"{close.tz_convert(ET):%a %I:%M %p ET}. Committed ${state['committed']:.2f} of "
               f"${config.MAX_WEEKLY_RISK:.2f}. Balance ${self.risk.balance():.2f}.")
        self.log(msg, now)
        for a in actions:
            self.log("  " + a, now)
        return ("traded" if actions else "no-trade"), msg

    def _decide(self, p, bid, ask, contracts, fees, is_close_day):
        want, reason = decide_with_reason(p, bid, ask, contracts, fees)
        if want is not None and want.kind == "post":
            if not self.allow_post:
                return None, "limit orders turned off for this run"
            if is_close_day and not config.POST_ON_CLOSE_DAY:
                return None, "no limit orders on the day the market closes"
        return want, reason

    def _size(self, want, reason, p, book, fees, week_key, ticker, is_close_day, exclude_id):
        """Find the order size, then re-check the decision with fees for THAT size.
        Returns (order or None, contracts, reason)."""
        bid, ask = book["bid"], book["ask"]
        for _ in range(3):
            n = self.risk.contracts_allowed(week_key, ticker, want.price, want.kind, fees, exclude_id)
            if n < 1:
                return None, 0, "risk limit reached (week or strike)"
            if want.kind == "take":
                depth = book["ask_size"] if want.side == "YES" else book["bid_size"]
                if depth is None:
                    depth = self.assumed_depth or 0
                n = min(n, int(depth))
                if n < 1:
                    return None, 0, "no contracts available at that price"
            again, r2 = self._decide(p, bid, ask, n, fees, is_close_day)
            if again is None:
                return None, 0, f"not enough edge after fees for an order of {n} contract(s): {r2}"
            if (again.side, again.kind, again.price) == (want.side, want.kind, want.price):
                return again, n, r2
            want, reason = again, r2
        return None, 0, "could not settle on an order size"

    def _trade_strike(self, mk, event, week_key, cutoff_ts, est, sigma, is_close_day, now, now_ts, cid,
                      fees=FALLBACK_FEES):
        t, strike = mk["ticker"], mk["strike"]
        existing = (self.open_orders(t) or [None])[0]
        try:
            raw = self._call(f"order book {t}", self.client.orderbook, t)
            book = parse_orderbook(raw)
        except Exception as exc:
            if existing:
                self._close(existing, "order book unavailable", now_ts, cid)
            self._decision(cid, now_ts, t, strike, "skip", f"order book unavailable: {exc}")
            return None
        self.conn.execute(
            "INSERT INTO book_snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (cid, now_ts, t, strike, book["bid"], book["ask"], book["bid_size"], book["ask_size"],
             json.dumps(book["yes_levels"]), json.dumps(book["no_levels"]), self.mode))
        bid, ask = book["bid"], book["ask"]
        p = model_prob(strike, mk["strike_type"], est, sigma)

        bad = ((bid is not None and not (0 < bid < 1)) or (ask is not None and not (0 < ask < 1))
               or (bid is not None and ask is not None and bid >= ask - 1e-9))
        if bad:
            if existing:
                self._close(existing, "order book looks wrong (crossed or out of range)", now_ts, cid)
            self._decision(cid, now_ts, t, strike, "skip", "order book looks wrong (crossed or out of range)",
                           p, bid, ask)
            return None

        if existing:   # does the live book cross our resting order right now?
            crossed = ((existing["side"] == "YES" and ask is not None and ask <= existing["price"] + 1e-9) or
                       (existing["side"] == "NO" and bid is not None and bid >= 1 - existing["price"] - 1e-9))
            if crossed and self.fill_model == "optimistic":
                self._fill(existing, now_ts, "the order book crossed our price (optimistic)", now_ts, cid, now)
                existing = None
            elif crossed:
                self._decision(cid, now_ts, t, strike, "note",
                               "quote crossed our price; not counted as a fill (conservative: needs a trade)",
                               p, bid, ask, order_id=existing["id"])

        want, reason = self._decide(p, bid, ask, config.ORDER_CONTRACTS, fees, is_close_day)
        n = 0
        if want is not None:
            want, n, reason = self._size(want, reason, p, book, fees, week_key, t, is_close_day,
                                         existing["id"] if existing else None)

        if existing and want and want.side == existing["side"] and want.kind == "post" \
                and abs(want.price - existing["price"]) < 1e-9:
            self._decision(cid, now_ts, t, strike, "keep", "our order is still the right price", p, bid, ask,
                           want, existing["contracts"], existing["id"])
            return None
        if existing:
            self._close(existing, "repriced" if want else f"no longer wanted: {reason}", now_ts, cid)
        if want is None:
            self._decision(cid, now_ts, t, strike, "skip", reason, p, bid, ask)
            return None

        fee_total = fees.total(want.price, n, want.kind)
        status = "filled" if want.kind == "take" else "open"
        cur = self.conn.execute(
            "INSERT INTO paper_orders (event_ticker, ticker, strike, strike_type, side, kind, price, contracts, fee, "
            "p_model, estimate, sigma, bid, ask, placed_ts, status, status_note, filled_ts, week_key, expires_ts, "
            "fee_total, client_order_id, check_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (event, t, strike, mk["strike_type"], want.side, want.kind, want.price, n, fee_total / n, p, est, sigma,
             bid, ask, now_ts, status, "took the ask" if want.kind == "take" else "posted",
             now_ts if status == "filled" else None, week_key,
             min(cutoff_ts, day_end_ts(now, self.trading_hours)) if self.trading_hours else cutoff_ts, fee_total,
             f"{self.mode}-{week_key}-{t}-{cid}", cid))
        self._decision(cid, now_ts, t, strike, "place", reason, p, bid, ask, want, n, cur.lastrowid)
        p_side = p if want.side == "YES" else 1 - p
        return (f"{'BOUGHT' if want.kind == 'take' else 'posted'} {want.side} x{n} @ ${want.price:.2f} "
                f"on Above {strike:.2f}% (model gives {want.side} {p_side:.0%}, edge {want.edge * 100:.0f}c "
                f"after fees, fee ${fee_total:.2f})")

    # ---------- scheduling ----------
    def next_wake(self, now_ts: int) -> int:
        """Next check time: the next 30-minute mark, or sooner if a cutoff is coming up
        or the last check failed."""
        every = config.CHECK_EVERY_MINUTES * 60
        wake = (now_ts // every + 1) * every
        if self.consecutive_errors:
            wake = min(wake, now_ts + config.ERROR_RETRY_MINUTES * 60)
        cutoffs = set(self.watch_cutoffs) | {o["expires_ts"] for o in self.open_orders() if o.get("expires_ts")}
        for c in cutoffs:
            w = c - config.CANCEL_BUFFER_MINUTES * 60
            if w > now_ts:
                wake = min(wake, w)
        self.watch_cutoffs = {c for c in self.watch_cutoffs if c > now_ts}
        if self.trading_hours and not in_trading_hours(wake, self.trading_hours):
            ends = day_end_ts(pd.Timestamp(now_ts, unit="s", tz="UTC"), self.trading_hours)
            if now_ts < ends <= wake and in_trading_hours(pd.Timestamp(now_ts, unit="s", tz="UTC"), self.trading_hours):
                return ends            # one last check at the end of the day: closes what expired
            wake = next_open_ts(pd.Timestamp(wake, unit="s", tz="UTC"), self.trading_hours)
        return wake


def run_forever(runner: Runner, now_fn=None, sleep_fn=time.sleep, max_checks: int | None = None) -> None:
    """Check, then sleep until the next wake time. Sleeps in short steps so that if the
    laptop was asleep, the bot checks right away on waking (and expires overdue orders first)."""
    now_fn = now_fn or (lambda: pd.Timestamp.now(tz="UTC"))
    checks = 0
    while max_checks is None or checks < max_checks:
        try:
            runner.check(now_fn())
        except Exception as exc:   # check() handles its own errors; this is a last line of defense
            runner.consecutive_errors += 1
            print(f"Unexpected error: {exc!r}. Will retry.")
        checks += 1
        wake = runner.next_wake(_ts(now_fn()))
        if not runner.quiet:
            print(f"Next check at {pd.Timestamp(wake, unit='s', tz='UTC').tz_convert(ET):%I:%M %p ET}. "
                  f"Close this window to stop.\n")
        while _ts(now_fn()) < wake:
            sleep_fn(min(60, max(1, wake - _ts(now_fn()))))
