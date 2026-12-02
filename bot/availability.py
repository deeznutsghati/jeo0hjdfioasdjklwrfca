"""When each number became public. The backtest uses this so a past decision only
sees data that existed at that moment.

These are ASSUMPTIONS about publication timing (set in config.py), not verified
against archived FRED vintages:
  - Freddie Mac PMMS for a release: public at noon ET on the actual release day.
  - Optimal Blue daily rate for day D: public the next business day by 9 AM ET.
  - 10-year Treasury for day D: public the next business day by 6 PM ET.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

import config
from bot.model import actual_release_date

ET = "America/New_York"
_HOLIDAYS = USFederalHolidayCalendar().holidays(start="2000-01-01", end="2040-12-31").values.astype("datetime64[D]")


def _at_et(days: pd.DatetimeIndex, hour: int) -> np.ndarray:
    """Unix seconds for each day at `hour` ET."""
    if len(days) == 0:
        return np.array([], dtype=np.int64)
    ts = (pd.DatetimeIndex(days).normalize() + pd.Timedelta(hours=hour)).tz_localize(ET)
    # explicit unit: pandas may store dates in s, ms, us or ns depending on version
    return ts.tz_convert("UTC").as_unit("s").asi8.astype(np.int64)


def pmms_known_ts(index: pd.DatetimeIndex) -> np.ndarray:
    return _at_et(pd.DatetimeIndex([actual_release_date(d) for d in index]), config.PMMS_RELEASE_HOUR_ET)


def next_business_day_ts(index: pd.DatetimeIndex, hour: int) -> np.ndarray:
    """Next weekday that isn't a US federal holiday, at `hour` ET."""
    d = pd.DatetimeIndex(index).values.astype("datetime64[D]")
    nxt = np.busday_offset(d, 1, roll="forward", holidays=_HOLIDAYS)
    return _at_et(pd.DatetimeIndex(nxt), hour)


class PointInTimeData:
    """Holds full history; `as_of(ts)` returns only what was public at unix time `ts`."""

    def __init__(self, pmms: pd.Series, daily: pd.Series, t10: pd.Series):
        self.series = {"pmms": pmms.sort_index(), "daily": daily.sort_index(), "t10": t10.sort_index()}
        self.known = {
            "pmms": pmms_known_ts(self.series["pmms"].index),
            "daily": next_business_day_ts(self.series["daily"].index, config.DAILY_INDEX_LAG_HOUR_ET),
            "t10": next_business_day_ts(self.series["t10"].index, config.TREASURY_LAG_HOUR_ET),
        }
        for k, v in self.known.items():   # publication time must not go backwards as dates advance
            self.known[k] = np.maximum.accumulate(v) if len(v) else v

    def counts(self, ts: int) -> tuple[int, int, int]:
        return tuple(int(np.searchsorted(self.known[k], ts, side="right")) for k in ("pmms", "daily", "t10"))

    def as_of(self, ts: int) -> tuple[pd.Series, pd.Series, pd.Series]:
        n = self.counts(ts)
        return tuple(self.series[k].iloc[:c] for k, c in zip(("pmms", "daily", "t10"), n))
