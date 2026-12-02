"""One paper-trading check, then exit. Made for scheduled runs (GitHub Actions every 30 minutes),
so no computer has to stay on. Paper mode only: no order ever leaves this program.

Usage:
    py scheduled_check.py            one check if it's inside trading hours (8 AM-8 PM Central), plus one
                                     end-of-day check in the half hour after 8 PM; otherwise nothing
    py scheduled_check.py --force    one check even outside trading hours (the bot itself still
                                     refuses new orders outside them; settlement still runs)
    py scheduled_check.py --resume   clear a halt after a failed risk check, then check

Each run is a fresh start, so it first restores the safety state from the database: how many
checks in a row have failed (3 in a row cancels every open order) and whether trading is halted.
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

import config
from bot.data_layer import connect, migrate
from bot.runner import Runner, hours_text, in_trading_hours
from bot.safety import InstanceLock


def summary(conn, runner: Runner, outcome: str, now) -> str:
    msg = conn.execute("SELECT message FROM checks ORDER BY id DESC LIMIT 1").fetchone()[0] or ""
    open_n = conn.execute("SELECT COUNT(*) FROM paper_orders WHERE status = 'open'").fetchone()[0]
    local = now.tz_convert(config.TRADING_TIMEZONE)
    return "\n".join([
        f"### Paper check {local:%a %b %d %I:%M %p} {config.TRADING_TIMEZONE_NAME}: {outcome}",
        "", msg, "",
        f"- Balance: ${runner.risk.balance():.2f} (pretend money; started at ${config.BANKROLL:.2f})",
        f"- Open limit orders: {open_n}",
        f"- Failed checks in a row: {runner.consecutive_errors} of {config.MAX_CONSECUTIVE_ERRORS}",
        f"- Halted: {'YES - run the workflow with resume after reviewing' if runner.halted else 'no'}",
    ])


def main(argv=None, now=None, client=None) -> str:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--db", default=None, help=argparse.SUPPRESS)        # for tests
    args = ap.parse_args(argv)
    if not config.PAPER_MODE:
        print("PAPER_MODE is off in config.py, and live trading isn't built. Not starting.")
        return "refused"
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    if config.TRADING_HOURS and not args.force and not in_trading_hours(now, config.TRADING_HOURS):
        local = now.tz_convert(config.TRADING_TIMEZONE)
        if not (local.hour == config.TRADING_HOURS[1] and local.minute < 30):    # end-of-day check runs
            print(f"Outside trading hours ({hours_text(config.TRADING_HOURS)}). Nothing to do.")
            return "skipped"
    db_path = args.db or config.DB_PATH
    lock = InstanceLock(config.DATA_DIR / "bot.lock") if args.db is None else None
    if lock is not None and not lock.acquire():
        print("Another copy of the bot is running. Not starting a second one.")
        return "locked"
    try:
        conn = connect(db_path)
        migrate(conn)
        if client is None:
            from bot.kalshi_client import KalshiClient
            client = KalshiClient()
        runner = Runner(conn, client, quiet=False)
        runner.restore_state()
        if args.resume:
            runner.resume(now)
        outcome = runner.check(now)
        text = summary(conn, runner, outcome, now)
        print("\n" + text)
        if os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
                f.write(text + "\n")
        conn.close()
        return outcome
    finally:
        if lock is not None:
            lock.release()


if __name__ == "__main__":
    main()
    sys.exit(0)        # a failed check is recorded in the database; the run still saves it
