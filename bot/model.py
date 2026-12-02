"""Estimate this week's Freddie Mac 30-year rate (PMMS) and turn it into strike probabilities.

How PMMS works (from Freddie Mac):
  - Average of loan application rates from the prior Thursday through Wednesday.
  - Released Thursday at noon ET; on Wednesday when Thursday is a US holiday.

So if we know the daily rates for that Thursday-to-Wednesday window, we can
estimate the number before it comes out.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config

THURSDAY = 3

# Federal holidays that can land on a Thursday (month, day). Thanksgiving handled separately.
FIXED_HOLIDAYS = {(1, 1), (6, 19), (7, 4), (11, 11), (12, 25)}


# ---------- Calendar ----------

def is_thanksgiving(d: pd.Timestamp) -> bool:
    return d.month == 11 and d.weekday() == THURSDAY and 22 <= d.day <= 28


def actual_release_date(d) -> pd.Timestamp:
    """Freddie publishes Wednesday when Thursday is a holiday. Check their calendar for edge cases."""
    d = pd.Timestamp(d).normalize()
    if d.weekday() == THURSDAY and (is_thanksgiving(d) or (d.month, d.day) in FIXED_HOLIDAYS):
        return d - pd.Timedelta(days=1)
    return d


def survey_window(release) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Prior Thursday through the day before release (normally Wednesday)."""
    release = actual_release_date(release)
    back = (release.weekday() - THURSDAY) % 7 or 7
    return release - pd.Timedelta(days=back), release - pd.Timedelta(days=1)


def next_release_after(last_pmms_date) -> pd.Timestamp:
    d = pd.Timestamp(last_pmms_date).normalize()
    # step to the next Thursday after the last print
    last = d
    d = d + pd.Timedelta(days=((THURSDAY - d.weekday()) % 7) or 7)
    if actual_release_date(d) <= last:   # last print was the early (holiday) release of this same week
        d = d + pd.Timedelta(days=7)
    return actual_release_date(d)


# ---------- Features ----------

def window_average(daily: pd.Series, start, end, data_through=None) -> float:
    """Average daily value over [start, end], using only data known by `data_through`.
    Days we don't have yet are filled with the latest known value (rates tend to stay put).
    (Same result as the original version; uses a sorted-index lookup for speed.
    `daily` must be sorted by date, as load_series returns it.)"""
    end = pd.Timestamp(end)
    data_through = end if data_through is None else min(pd.Timestamp(data_through), end)
    idx = daily.index
    hi = idx.searchsorted(data_through, side="right")
    vals = daily.to_numpy()[:hi]
    keep = ~np.isnan(vals)
    if not keep.any():
        return float("nan")
    last_pos = np.flatnonzero(keep)[-1]
    last_date, last_val = idx[last_pos], vals[last_pos]
    if (data_through - last_date).days > config.MAX_DATA_STALENESS_DAYS:
        return float("nan")
    lo = idx.searchsorted(pd.Timestamp(start), side="left")
    in_window = vals[lo:hi][keep[lo:hi]]
    days_left = len(pd.bdate_range(data_through + pd.Timedelta(days=1), end))
    values = list(in_window) + [last_val] * days_left
    return float(np.mean(values)) if values else float(last_val)


def _window_average_original(daily: pd.Series, start, end, data_through=None) -> float:
    """The original implementation, kept so a test can prove the fast one gives identical results."""
    end = pd.Timestamp(end)
    data_through = end if data_through is None else min(pd.Timestamp(data_through), end)
    known = daily[daily.index <= data_through].dropna()
    if known.empty:
        return float("nan")
    if (data_through - known.index[-1]).days > config.MAX_DATA_STALENESS_DAYS:
        return float("nan")
    in_window = known[known.index >= pd.Timestamp(start)]
    days_left = len(pd.bdate_range(data_through + pd.Timedelta(days=1), end))
    values = list(in_window.values) + [known.iloc[-1]] * days_left
    return float(np.mean(values)) if values else float(known.iloc[-1])


def make_row(release, prev_release, pmms, pmms_prev, daily, t10, days_before_release: int) -> dict:
    """One week of features. `days_before_release` = how many days before release our data runs through
    (1 = data through Wednesday, i.e. a Thursday-morning run; 2 = Wednesday run; 3 = Tuesday run)."""
    rel = actual_release_date(release)
    cutoff = rel - pd.Timedelta(days=days_before_release)
    s, e = survey_window(release)
    sp, ep = survey_window(prev_release)
    row = {
        "release": pd.Timestamp(release),
        "pmms": pmms,
        "pmms_prev": pmms_prev,
        "ob": window_average(daily, s, e, cutoff),
        "ob_prev": window_average(daily, sp, ep),
        "t10": window_average(t10, s, e, cutoff),
        "t10_prev": window_average(t10, sp, ep),
    }
    row["d_pmms"] = row["pmms"] - row["pmms_prev"]
    row["d_ob"] = row["ob"] - row["ob_prev"]
    row["d_t10"] = row["t10"] - row["t10_prev"]
    row["gap_prev"] = row["pmms_prev"] - row["ob_prev"]   # how far PMMS sat from the daily index last week
    return row


FEATURE_COLUMNS = ["pmms", "pmms_prev", "ob", "ob_prev", "t10", "t10_prev", "d_pmms", "d_ob", "d_t10", "gap_prev"]


def first_feature_date() -> pd.Timestamp:
    return pd.Timestamp(config.TRAIN_START) + pd.Timedelta(days=7)


def empty_features() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=float) for c in FEATURE_COLUMNS},
                        index=pd.DatetimeIndex([], name="release"))


def build_features(pmms: pd.Series, daily: pd.Series, t10: pd.Series, days_before_release: int,
                   row_fn=None) -> pd.DataFrame:
    """One row per weekly print from TRAIN_START on. (Rows before TRAIN_START were always
    thrown away, so they're no longer computed; results are identical.) `row_fn` lets the
    backtest supply cached rows; it must return exactly what make_row returns."""
    pmms = pmms.dropna().sort_index()
    first = first_feature_date()
    start = max(1, int(pmms.index.searchsorted(first, side="left")))
    make = row_fn or make_row
    rows = []
    for i in range(start, len(pmms)):
        rel, prev = pmms.index[i], pmms.index[i - 1]
        if (rel - prev).days > 8:   # skip gaps in the weekly series
            continue
        rows.append(make(rel, prev, pmms.iloc[i], pmms.iloc[i - 1], daily, t10, days_before_release))
    if not rows:
        return empty_features()
    df = pd.DataFrame(rows).set_index("release")
    return df[df.index >= first]


# ---------- Models ----------

@dataclass
class Fitted:
    model: "Model"
    coef: np.ndarray
    in_sample_rmse: float

    def predict(self, row) -> float:
        return self.model.predict(row, self.coef)


@dataclass
class Model:
    """Predicts this week's change in PMMS with a small linear regression.
    `spread=True` instead predicts the level: daily index average + typical gap."""
    name: str
    features: list[str] = field(default_factory=list)
    intercept: bool = True
    spread: bool = False

    def _X(self, df) -> np.ndarray:
        cols = [np.ones(len(df))] if self.intercept else []
        cols += [np.asarray(df[f], dtype=float) for f in self.features]
        return np.column_stack(cols) if cols else np.zeros((len(df), 0))

    def fit(self, train: pd.DataFrame) -> Fitted:
        if self.spread:
            gap = float((train["pmms"] - train["ob"]).mean())
            resid = train["pmms"] - (train["ob"] + gap)
            return Fitted(self, np.array([gap]), _rmse(resid))
        X, y = self._X(train), train["d_pmms"].to_numpy(dtype=float)
        coef = np.linalg.lstsq(X, y, rcond=None)[0] if X.shape[1] else np.zeros(0)
        resid = y - (X @ coef if X.shape[1] else 0.0)
        return Fitted(self, coef, _rmse(resid))

    def predict(self, row, coef) -> float:
        if self.spread:
            return float(row["ob"] + coef[0])
        x = self._X(pd.DataFrame([row]))[0]
        return float(row["pmms_prev"] + (x @ coef if len(coef) else 0.0))


MODELS = [
    Model("naive (last week)", intercept=False),
    Model("treasury change", ["d_t10"]),
    Model("daily index + gap", spread=True),
    Model("daily index change", ["d_ob"]),
    Model("daily index ECM", ["d_ob", "gap_prev"]),
    Model("daily + treasury ECM", ["d_ob", "d_t10", "gap_prev"]),
]


def _rmse(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else float("nan")


# ---------- Probabilities ----------

def prob_above(strike: float, estimate: float, sigma: float) -> float:
    """Chance the reported PMMS is above `strike`.
    PMMS is reported to 2 decimals, so 'above 7.30' means a print of 7.31 or higher,
    i.e. the true value is at least 7.305."""
    sigma = max(sigma, config.SIGMA_FLOOR)
    z = (strike + 0.005 - estimate) / sigma
    return 1.0 - 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
