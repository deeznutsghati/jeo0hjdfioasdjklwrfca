"""Paper trading (pretend trades, no money). No order is ever sent to Kalshi.

Usage:
    py paper_trade.py          one check, then exit
    py paper_trade.py --loop   keep checking until you close the window
                               (or just double-click start_bot.bat)
"""
import sys

import pandas as pd

import config
from bot.data_layer import backup_database, connect, migrate
from bot.kalshi_client import KalshiClient
from bot.runner import Runner, run_forever
from bot.safety import InstanceLock


def main():
    if not config.PAPER_MODE:
        print("PAPER_MODE is off in config.py, and live trading isn't built. Not starting.")
        return
    lock = InstanceLock(config.DATA_DIR / "bot.lock")
    if not lock.acquire():
        print("Another copy of the bot is already running. Close it first. (This prevents duplicate orders.)")
        input("Press Enter to close this window.")
        return
    try:
        print("Kalshi mortgage bot: PAPER TRADING (no real money)\n")
        saved = backup_database()
        if saved:
            print(f"Database backed up to {saved}")
        conn = connect()
        added = migrate(conn)
        if added:
            print(f"Database upgraded: added {', '.join(added)}")
        runner = Runner(conn, KalshiClient())
        now = pd.Timestamp.now(tz="UTC")
        runner.sweep_expired(now)   # first: close anything past its cutoff while the bot was off
        try:
            if "--loop" in sys.argv:
                run_forever(runner)
            else:
                runner.check()
        except KeyboardInterrupt:
            print("\nStopped.")
        finally:
            conn.close()
    finally:
        lock.release()


if __name__ == "__main__":
    main()
