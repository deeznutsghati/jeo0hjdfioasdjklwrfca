"""Read-only connection test: can this machine reach FRED and Kalshi's public market data?
Places no orders and writes nothing. Usage:  py connection_test.py
(On GitHub: Actions -> Connection test -> Run workflow.)"""
from __future__ import annotations

import sys
import time

import config
from bot.data_layer import fetch_fred
from bot.kalshi_client import parse_candles, parse_orderbook


def main(fetch=fetch_fred, client=None) -> dict:
    results = {}
    for s in config.SERIES:
        t0 = time.time()
        try:
            df = fetch(s).dropna(subset=["value"])
            results[s] = f"OK   {len(df)} values, latest {df.obs_date.iloc[-1]} = {df.value.iloc[-1]:.3f} ({time.time() - t0:.1f}s)"
        except Exception as exc:
            results[s] = f"FAIL {type(exc).__name__}: {str(exc)[:120]}"
    try:
        if client is None:
            from bot.kalshi_client import KalshiClient
            client = KalshiClient()
        markets = client.markets(config.KALSHI_SERIES[0], status="open")
        results["Kalshi market list"] = f"OK   {len(markets)} open {config.KALSHI_SERIES[0]} markets"
        if markets:
            m = markets[0]
            book = parse_orderbook(client.orderbook(m["ticker"]))
            results["Kalshi order book"] = f"OK   {m['ticker']}: bid {book['bid']}, ask {book['ask']}"
            now = int(time.time())
            c = parse_candles(client.candlesticks(config.KALSHI_SERIES[0], m["ticker"], now - 3 * 86400, now, 60))
            results["Kalshi trade data"] = f"OK   {len(c)} hourly rows, volume reported in {int(c.volume.notna().sum())}"
    except Exception as exc:
        results["Kalshi"] = f"FAIL {type(exc).__name__}: {str(exc)[:120]}"
    for k, v in results.items():
        print(f"{k:<20} {v}")
    return results


if __name__ == "__main__":
    res = main()
    sys.exit(1 if any(v.startswith("FAIL") for v in res.values()) else 0)
