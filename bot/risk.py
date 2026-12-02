"""Risk manager: hard limits the strategy can't override.

  - Weekly cap: fills + open orders for one release week (week_key = the ET date the
    market closes) never exceed MAX_WEEKLY_RISK ($20), across all events and series.
    A contract can only lose what was paid for it, so this is the most you can lose in a week.
  - Per strike: never more than MAX_PER_STRIKE ($5) on one strike.
  - Pause: if the balance falls below PAUSE_BELOW_BALANCE ($60), stop trading.
  - Kill switch: if a file named STOP is in the bot folder, cancel everything and stop.

Committed money = price + estimated fee, for every open and filled order.
"""
from __future__ import annotations

import math
import sqlite3

import config

_COST = "COALESCE(fee_total, fee * contracts) + price * contracts"


class RiskManager:
    def __init__(self, conn: sqlite3.Connection, stop_file=None):
        self.conn = conn
        self.stop_file = stop_file

    def stop_requested(self) -> bool:
        f = self.stop_file if self.stop_file is not None else config.STOP_FILE
        return f.exists()

    def realized_pnl(self) -> float:
        row = self.conn.execute(
            "SELECT COALESCE(SUM(pnl), 0) FROM paper_orders WHERE status = 'filled' AND pnl IS NOT NULL").fetchone()
        return float(row[0])

    def balance(self) -> float:
        """Starting bankroll plus profit/loss from settled trades."""
        return config.BANKROLL + self.realized_pnl()

    def paused(self) -> bool:
        return self.balance() < config.PAUSE_BELOW_BALANCE

    def committed(self, week_key: str, ticker: str | None = None, exclude_id: int | None = None) -> float:
        """Money in open + filled orders. `exclude_id` leaves out an order that's about to be replaced."""
        sql = f"SELECT COALESCE(SUM({_COST}), 0) FROM paper_orders WHERE week_key = ? AND status IN ('open', 'filled')"
        params = [week_key]
        if ticker:
            sql += " AND ticker = ?"
            params.append(ticker)
        if exclude_id is not None:
            sql += " AND id != ?"
            params.append(exclude_id)
        return float(self.conn.execute(sql, params).fetchone()[0])

    def contracts_allowed(self, week_key: str, ticker: str, price: float, kind: str, fees=None,
                          exclude_id: int | None = None) -> int:
        """Largest order (in contracts) that keeps the week and the strike under their caps,
        counting the fee on the actual order size."""
        from bot.strategy import FALLBACK_FEES
        fees = fees or FALLBACK_FEES
        weekly_left = config.MAX_WEEKLY_RISK - self.committed(week_key, exclude_id=exclude_id)
        strike_left = config.MAX_PER_STRIKE - self.committed(week_key, ticker, exclude_id)
        budget = min(weekly_left, strike_left)
        if budget <= 0 or price <= 0:
            return 0
        n = min(config.MAX_CONTRACTS_PER_ORDER, math.floor(budget / price + 1e-9))
        while n > 0 and n * price + fees.total(price, n, kind) > budget + 1e-9:
            n -= 1
        return max(0, n)

    def violations(self, week_key: str) -> list[str]:
        """Invariant check after every check. Any result here halts trading."""
        out = []
        w = self.committed(week_key)
        if w > config.MAX_WEEKLY_RISK + 1e-6:
            out.append(f"week {week_key} committed ${w:.2f} > ${config.MAX_WEEKLY_RISK:.2f}")
        for t, v in self.conn.execute(
                f"SELECT ticker, SUM({_COST}) FROM paper_orders WHERE week_key = ? AND status IN ('open','filled') "
                "GROUP BY ticker", (week_key,)):
            if v > config.MAX_PER_STRIKE + 1e-6:
                out.append(f"{t} committed ${v:.2f} > ${config.MAX_PER_STRIKE:.2f}")
        for t, n in self.conn.execute(
                "SELECT ticker, COUNT(*) FROM paper_orders WHERE status = 'open' GROUP BY ticker HAVING COUNT(*) > 1"):
            out.append(f"{t} has {n} open orders")
        return out
