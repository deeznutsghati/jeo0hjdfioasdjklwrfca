"""This week's estimate and strike probabilities, using whatever data is in hand right now.

Usage:
    py nowcast.py              (updates data first)
    py nowcast.py --no-update
"""
import sys

import numpy as np

import config
from bot.data_layer import connect, load_series, update_all
from bot.estimate import current_estimate
from bot.model import prob_above


def main():
    with connect() as conn:
        if "--no-update" not in sys.argv:
            print("Updating data from FRED...")
            update_all(conn)
        pmms = load_series(conn, config.PMMS_SERIES)
        daily = load_series(conn, config.DAILY_MORTGAGE_SERIES)
        t10 = load_series(conn, config.TREASURY_10Y_SERIES)

    e = current_estimate(pmms, daily, t10)
    print(f"\nLast PMMS: {e['last_pmms']:.2f}% on {e['last_date']:%a %b %d}")
    print(f"Next release: {e['release']:%a %b %d, %Y}   (daily data through {e['data_through']:%a %b %d})")
    print(f"Model: {config.MODEL_NAME}{' + bias fix' if e['bias_fix'] else ''}   "
          f"estimate {e['estimate']:.3f}%   typical miss {e['sigma'] * 100:.1f} bp")
    print("\n  Strike     P(Above)")
    center = round(e["estimate"], 2)
    for strike in np.round(np.arange(center - 0.08, center + 0.0801, 0.01), 2):
        print(f"  {strike:5.2f}%    {prob_above(strike, e['estimate'], e['sigma']) * 100:5.1f}%")


if __name__ == "__main__":
    main()
