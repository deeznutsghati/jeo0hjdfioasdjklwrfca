"""One check of the gas paper bot. Paper mode only: nothing here can send an order to Kalshi.

Every check:
  1. settles finished positions from Kalshi's results
  2. records AAA's national average once a day (the logger)
  3. saves the current week's Kalshi prices for every strike (the logger)
  4. inside the trading window (Wed 2 PM - Fri night Central), runs the model and makes pretend buys at the ask
     when the model's edge is over 10 cents, one buy per strike per week
"""
from __future__ import annotations

import math
import traceback

import pandas as pd

import gas_config as C
from gas import aaa as aaa_mod
from gas import model as M
from gas.store import balance, load_fred, save_fred

DAY = pd.Timedelta(days=1)


def settle_day(event_ticker: str) -> pd.Timestamp:
    """KXAAAGASW-26DEC07 -> 2026-12-07 (the Monday AAA's price is read)."""
    return pd.to_datetime(event_ticker.split("-")[1][:7], format="%y%b%d")


def event_ticker_for(day) -> str:
    return f"{C.SERIES}-{pd.Timestamp(day):%y%b%d}".upper()


def window(T: pd.Timestamp):
    def at(days_before, hhmm):
        h, m = (int(x) for x in hhmm.split(":"))
        return (T - days_before * DAY).replace(hour=h, minute=m).tz_localize(C.TIMEZONE)
    return at(*C.TRADE_START), at(*C.TRADE_END)


def fee(price: float, contracts: int) -> float:
    return math.ceil(C.TAKER_FEE_RATE * contracts * price * (1 - price) * 100 - 1e-9) / 100


def _num(v):
    try:
        return None if v in (None, "") else float(v)
    except (TypeError, ValueError):
        return None


class GasRunner:
    def __init__(self, conn, client, fred_fn=M.fetch_fred, aaa_fn=aaa_mod.fetch, stop_file=C.STOP_FILE):
        self.conn, self.client = conn, client
        self.fred_fn, self.aaa_fn, self.stop_file = fred_fn, aaa_fn, stop_file
        self.now = pd.Timestamp.now(tz="UTC")
        self.notes: list[str] = []
        self.problems: list[str] = []

    # ---------- helpers ----------
    def _markets(self, event: str) -> list[dict]:
        ms = self.client._get("/markets", {"event_ticker": event, "limit": 200}).get("markets") or []
        if not ms:
            try:
                ms = self.client._get("/historical/markets", {"event_ticker": event, "limit": 200}).get("markets") or []
            except Exception:
                ms = []
        return ms

    def _step(self, name, fn, *a):
        try:
            return fn(*a)
        except Exception as exc:
            self.problems.append(f"{name}: {type(exc).__name__}: {str(exc)[:200]}")
            traceback.print_exc()
            return None

    # ---------- 1. settle ----------
    def settle(self, now):
        rows = self.conn.execute("SELECT * FROM positions WHERE status = 'open'").fetchall()
        if not rows:
            return
        found = {m["ticker"]: m for m in self.client.markets_by_tickers([r["ticker"] for r in rows])}
        for r in rows:
            m = found.get(r["ticker"])
            res = (m or {}).get("result", "").lower()
            if res in ("yes", "no"):
                payout = float(r["contracts"]) if res == r["side"] else 0.0
            elif res == "void":
                payout = r["price"] * r["contracts"] + r["fee"]
            else:
                continue
            self.conn.execute("UPDATE positions SET status='settled', result=?, payout=?, settled_ts=? WHERE id=?",
                              (res, payout, str(now), r["id"]))
            self.notes.append(f"Settled {r['ticker']} {r['side'].upper()} x{r['contracts']}: {res} -> "
                              f"${payout - r['price'] * r['contracts'] - r['fee']:+.2f}")
        self.conn.commit()

    # ---------- 2. AAA logger ----------
    def log_aaa(self, now):
        local = now.tz_convert(C.TIMEZONE)
        h, m = (int(x) for x in C.AAA_FETCH_AFTER.split(":"))
        if local.hour * 60 + local.minute < h * 60 + m:
            return
        today = str(local.date())
        if self.conn.execute("SELECT 1 FROM aaa_daily WHERE as_of = ?", (today,)).fetchone():
            return
        data, _ = self.aaa_fn()
        as_of = data["as_of"] or today
        if as_of != today:
            self.notes.append(f"AAA page says 'as of {as_of}', expected {today}")
        ins = "INSERT OR IGNORE INTO aaa_daily (as_of, regular, yesterday, week_ago, source, fetched_at) VALUES (?,?,?,?,?,?)"
        self.conn.execute(ins, (as_of, data["regular"], data["yesterday"], data["week_ago"], "current", str(now)))
        if data["yesterday"] is not None:   # fills a day a missed run skipped
            prev = str((pd.Timestamp(as_of) - DAY).date())
            self.conn.execute(ins, (prev, data["yesterday"], None, None, "yesterday", str(now)))
        self.conn.commit()
        self.notes.append(f"AAA national average {as_of}: ${data['regular']:.3f}")

    # ---------- 3. market logger ----------
    def current_event(self, now):
        evs = self.client._get("/events", {"series_ticker": C.SERIES, "status": "open"}).get("events") or []
        evs = [e["event_ticker"] for e in evs if e["event_ticker"].startswith(C.SERIES + "-")]
        evs = [e for e in evs if settle_day(e).tz_localize(C.TIMEZONE) > now.tz_convert(C.TIMEZONE) - DAY]
        return min(evs, key=settle_day) if evs else None

    def snapshot(self, now, event, markets):
        rows = []
        for m in markets:
            rows.append((str(now), event, m["ticker"], _num(m.get("floor_strike")), _num(m.get("yes_bid_dollars")),
                         _num(m.get("yes_ask_dollars")), _num(m.get("yes_bid_size_fp")), _num(m.get("yes_ask_size_fp")),
                         _num(m.get("last_price_dollars")), _num(m.get("volume_fp"))))
        self.conn.executemany("INSERT OR IGNORE INTO market_snapshots VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
        self.conn.commit()

    # ---------- 4. trading ----------
    def _fred(self, series_id: str, T) -> pd.Series:
        """A FRED series; if the download fails, the last good copy, but only when that copy already holds this week's
        inputs (wholesale through Tuesday T-6, retail for Monday T-7). Otherwise the check fails as before: no buys."""
        try:
            s = self.fred_fn(series_id)
        except Exception as exc:
            saved = load_fred(self.conn, series_id)
            need = T - (7 if series_id == C.RETAIL_SERIES else 6) * DAY
            if saved is None or saved[0].index.max() < need:
                raise
            self.notes.append(f"FRED download of {series_id} failed ({type(exc).__name__}); "
                              f"used the copy saved {saved[1][:16]} UTC")
            return saved[0]
        save_fred(self.conn, series_id, s, self.now)
        return s

    def anchor(self, T):
        """AAA's price on Monday T-7: Kalshi's settlement value, else our own AAA log, else EIA + 1.5 cents."""
        prev = T - 7 * DAY
        for m in self._markets(event_ticker_for(prev)):
            v = _num(m.get("expiration_value"))
            if v is not None:
                return v, "kalshi settlement"
        row = self.conn.execute("SELECT regular FROM aaa_daily WHERE as_of = ?", (str(prev.date()),)).fetchone()
        if row:
            return float(row[0]), "aaa log"
        r = self._fred(C.RETAIL_SERIES, T)
        v = M.retail_monday(r, prev)
        if math.isfinite(v):
            return v + C.AAA_EIA_OFFSET, "eia + offset"
        raise LookupError(f"no AAA price for {prev:%b %d}")

    def trade(self, now, event, markets, T):
        if self.stop_file.exists():
            self.notes.append("STOP_GAS file present: no new buys.")
            return
        cash = balance(self.conn, C.BANKROLL)
        if cash < 1:
            self.notes.append(f"Balance ${cash:.2f}: out of pretend money, no new buys.")
            return
        ny, gc, r = (self._fred(s, T) for s in (*C.WHOLESALE_SERIES, C.RETAIL_SERIES))
        f = M.forecast(M.wholesale_from(ny, gc), r, T)
        a0, src = self.anchor(T)
        self.conn.execute("INSERT OR REPLACE INTO forecasts VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                          (str(now), event, str(T.date()), a0, src, f["mu"], f["sd"], f["wholesale_through"],
                           f["dw1"], f["dw2"], f["margin"], f["dr1"]))
        self.notes.append(f"Forecast for {T:%a %b %d}: ${a0 + f['mu']:.3f} (last Monday ${a0:.3f} from {src}, "
                          f"change {100 * f['mu']:+.1f}c, spread {100 * f['sd']:.1f}c, wholesale through "
                          f"{f['wholesale_through']})")
        held = {r_[0] for r_ in self.conn.execute("SELECT ticker FROM positions WHERE event = ?", (event,))}
        ideas = []
        for m in markets:
            k, bid, ask = _num(m.get("floor_strike")), _num(m.get("yes_bid_dollars")), _num(m.get("yes_ask_dollars"))
            if m.get("status") not in (None, "active", "open") or k is None or m["ticker"] in held:
                continue
            p = M.prob_above(k, a0, f["mu"], f["sd"])
            if ask is not None and C.MIN_PRICE <= ask <= C.MAX_PRICE and p - ask > C.EDGE:
                ideas.append((p - ask, m, "yes", ask, _num(m.get("yes_ask_size_fp")), p, bid, ask))
            elif bid is not None and C.MIN_PRICE <= 1 - bid <= C.MAX_PRICE and (1 - p) - (1 - bid) > C.EDGE:
                ideas.append((bid - p, m, "no", round(1 - bid, 4), _num(m.get("yes_bid_size_fp")), p, bid, ask))
        for edge, m, side, px, offered, p, bid, ask in sorted(ideas, key=lambda x: -x[0]):
            n = int(C.STAKE_PER_STRIKE // px)
            if offered is not None:
                n = min(n, int(offered))
            while n > 0 and n * px + fee(px, n) > cash:
                n -= 1
            if n <= 0:
                self.notes.append(f"Skip {m['ticker']} {side.upper()}: nothing offered or not enough money")
                continue
            fe = fee(px, n)
            self.conn.execute(
                "INSERT INTO positions (ts, event, ticker, strike, side, price, contracts, fee, p_model, yes_bid, yes_ask,"
                " offered) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (str(now), event, m["ticker"], _num(m["floor_strike"]), side, px, n, fe, p, bid, ask, offered))
            cash -= n * px + fe
            self.notes.append(f"BUY {side.upper()} {m['ticker']} x{n} at {100 * px:.0f}c (fee ${fe:.2f}); "
                              f"model {100 * p:.0f}% yes, edge {100 * edge:.0f}c")
        self.conn.commit()

    # ---------- the check ----------
    def check(self, now=None) -> str:
        if not C.PAPER_MODE:
            return "refused"
        now = pd.Timestamp.now(tz="UTC") if now is None else now
        self.now = now
        self._step("settle", self.settle, now)
        self._step("AAA", self.log_aaa, now)
        event = self._step("find this week's market", self.current_event, now)
        if event:
            markets = self._step("read prices", self._markets, event) or []
            if markets:
                self._step("save prices", self.snapshot, now, event, markets)
                T = settle_day(event)
                start, end = window(T)
                close = pd.Timestamp(markets[0]["close_time"]).tz_convert("America/New_York")
                if close.date() != (T - DAY).date():
                    self.problems.append(f"{event}: Kalshi closes {close:%b %d}, expected the Sunday before {T:%b %d}")
                elif start <= now < end:
                    self._step("trade", self.trade, now, event, markets, T)
                else:
                    self.notes.append(f"{event}: outside the trading window ({start:%a %I:%M %p} - {end:%a %I:%M %p} "
                                      f"{C.TIMEZONE_NAME}); prices saved only")
        else:
            self.notes.append("No open gas market right now.")
        outcome = "failed" if self.problems else "ok"
        msg = "\n".join(self.notes + [f"PROBLEM {p}" for p in self.problems])
        self.conn.execute("INSERT INTO checks (ts, outcome, message) VALUES (?,?,?)", (str(now), outcome, msg))
        self.conn.commit()
        return outcome
