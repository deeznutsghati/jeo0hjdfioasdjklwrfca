"""Weekly gas forecast, the same model as the Dec 4, 2026 backtest.

Predicts the change in retail gas from Monday T-7 to Monday T using only what FRED shows by the
Wednesday before settlement (its wholesale gas series update weekly, with prices through Tuesday):
  dw1    = wholesale change over the latest week (through Tuesday T-6)
  dw2    = wholesale change the week before that
  margin = retail (Monday T-7) minus wholesale (Tuesday T-6)
  dr1    = retail change over the previous week
Wholesale = average of NY Harbor and Gulf Coast spot. Retail = EIA weekly (GASREGW).
Refit every time on all weeks before T. Probability of AAA above a strike uses a normal curve
centred on (last Monday's AAA + predicted change) with the spread of the last 2 years' misses.
"""
from __future__ import annotations

import io
import math
import time

import numpy as np
import pandas as pd
import requests

import gas_config as C

FEATS = ["dw1", "dw2", "margin", "dr1"]
DAY = pd.Timedelta(days=1)


def parse_fred_csv(text: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(text), na_values=".")
    s = pd.Series(pd.to_numeric(df.iloc[:, 1], errors="coerce").values,
                  index=pd.to_datetime(df.iloc[:, 0])).dropna().sort_index()
    if s.empty:
        raise ValueError("FRED file had no values")
    return s


def fetch_fred(series_id: str, timeout: int = 30, sleep=time.sleep) -> pd.Series:
    """Download one FRED series. FRED sometimes refuses GitHub's requests (HTTP 403) for a while: wait and retry."""
    for wait in (*C.FRED_RETRY_WAITS, None):
        try:
            r = requests.get(C.FRED_CSV_URL.format(series_id=series_id), timeout=timeout)
            r.raise_for_status()
            return parse_fred_csv(r.text)
        except requests.RequestException:
            if wait is None:
                raise
            sleep(wait)


def wholesale_from(ny: pd.Series, gc: pd.Series) -> pd.Series:
    return pd.concat([ny, gc], axis=1).mean(axis=1).dropna()


def _asof(s: pd.Series, day) -> float:
    x = s.loc[:day]
    return float(x.iloc[-1]) if len(x) else np.nan


def retail_monday(r: pd.Series, monday) -> float:
    """EIA's value for that Monday. In holiday weeks EIA dates it Tuesday; accept that too."""
    monday = pd.Timestamp(monday)
    for d in (monday, monday + DAY):
        if d in r.index:
            return float(r[d])
    return np.nan


def features(w: pd.Series, r: pd.Series, T, live: bool = False) -> dict:
    T = pd.Timestamp(T)
    tue = T - 6 * DAY
    if live:
        r7, r14 = retail_monday(r, T - 7 * DAY), retail_monday(r, T - 14 * DAY)
    else:   # history: exactly as in the backtest (Monday-dated values only)
        r7, r14 = r.get(T - 7 * DAY, np.nan), r.get(T - 14 * DAY, np.nan)
    w0, w1, w2 = (_asof(w, tue - pd.Timedelta(days=7 * k)) for k in range(3))
    return dict(dw1=w0 - w1, dw2=w1 - w2, margin=r7 - w0, dr1=r7 - r14)


def build_history(w: pd.Series, r: pd.Series, start=C.HISTORY_START) -> pd.DataFrame:
    rows = []
    for T in r.index[(r.index >= start) & (r.index.dayofweek == 0)]:
        f = features(w, r, T)
        f["T"] = T
        f["y"] = r[T] - r.get(T - 7 * DAY, np.nan)
        rows.append(f)
    return pd.DataFrame(rows).set_index("T").dropna()


def fit(hist: pd.DataFrame, T, sd_weeks: int = C.SD_WEEKS):
    tr = hist[hist.index < pd.Timestamp(T) - DAY]
    if len(tr) < 100:
        raise ValueError(f"only {len(tr)} training weeks")
    X = np.column_stack([np.ones(len(tr)), tr[FEATS].values])
    beta, *_ = np.linalg.lstsq(X, tr.y.values, rcond=None)
    resid = tr.y.values - X @ beta
    sd = float(resid[-sd_weeks:].std(ddof=len(FEATS) + 1))
    return beta, sd


def forecast(w: pd.Series, r: pd.Series, T) -> dict:
    """Predicted Monday-to-Monday change for settlement Monday T. Uses wholesale through Tuesday T-6 only,
    even if FRED already shows later days, so it matches the backtest."""
    T = pd.Timestamp(T).normalize()
    tue = T - 6 * DAY
    if w.index.max() < tue:
        raise LookupError(f"FRED wholesale only runs through {w.index.max():%a %b %d}; "
                          f"waiting for Tuesday {tue:%b %d} (FRED updates on Wednesdays)")
    f = features(w, r, T, live=True)
    if any(not math.isfinite(v) for v in f.values()):
        raise LookupError(f"missing FRED data for the model inputs: {f}")
    hist = build_history(w, r)
    beta, sd = fit(hist, T)
    mu = float(np.r_[1, [f[k] for k in FEATS]] @ beta)
    return dict(mu=mu, sd=sd, wholesale_through=str(w.loc[:tue].index[-1].date()), **f)


def prob_above(strike: float, anchor: float, mu: float, sd: float) -> float:
    """P(AAA on Monday T is strictly above the strike)."""
    z = (strike - anchor - mu) / sd
    return 0.5 * math.erfc(z / math.sqrt(2))
