"""One gas paper-bot check, then exit (GitHub Actions runs this every 30 minutes).
Paper mode only: no order ever leaves this program.

Usage:  py gas_check.py
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

import gas_config as C
from gas.runner import GasRunner
from gas.store import balance, connect


def summary(conn, outcome: str, now) -> str:
    msg = conn.execute("SELECT message FROM checks ORDER BY id DESC LIMIT 1").fetchone()[0] or ""
    n_open = conn.execute("SELECT COUNT(*) FROM positions WHERE status = 'open'").fetchone()[0]
    at_risk = conn.execute("SELECT COALESCE(SUM(price * contracts + fee), 0) FROM positions WHERE status = 'open'"
                           ).fetchone()[0]
    done = conn.execute("SELECT COUNT(*), COALESCE(SUM(payout - price * contracts - fee), 0) FROM positions "
                        "WHERE status = 'settled'").fetchone()
    aaa = conn.execute("SELECT as_of, regular FROM aaa_daily ORDER BY as_of DESC LIMIT 1").fetchone()
    local = now.tz_convert(C.TIMEZONE)
    return "\n".join([
        f"### Gas paper check {local:%a %b %d %I:%M %p} {C.TIMEZONE_NAME}: {outcome}", "", msg, "",
        f"- Balance: ${balance(conn, C.BANKROLL):,.2f} (pretend money; started at ${C.BANKROLL:,.2f}, no stop)",
        f"- Open positions: {n_open} (${at_risk:,.2f} spent)",
        f"- Settled positions: {done[0]}, total ${done[1]:+,.2f}",
        f"- Latest AAA price logged: {f'${aaa[1]:.3f} on {aaa[0]}' if aaa else 'none yet'}",
    ])


def main(argv=None, now=None, client=None, **runner_kw) -> str:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=None, help=argparse.SUPPRESS)   # for tests
    args = ap.parse_args(argv)
    if not C.PAPER_MODE:
        print("PAPER_MODE is off in gas_config.py, and live trading isn't built. Not starting.")
        return "refused"
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    conn = connect(args.db or C.DB_PATH)
    if client is None:
        from bot.kalshi_client import KalshiClient
        client = KalshiClient()
    outcome = GasRunner(conn, client, **runner_kw).check(now)
    text = summary(conn, outcome, now)
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text + "\n")
    conn.close()
    return outcome


if __name__ == "__main__":
    main()
    sys.exit(0)   # a failed check is recorded in the database; the run still saves it
