"""Fast, exact estimates for the backtest.

The backtest asks for an estimate at every hourly check, but the data only changes a couple of
times a day, and almost all of each estimate's work repeats earlier work. This module returns
EXACTLY what bot.estimate.current_estimate returns, while skipping repeated work:

  1. Results are cached per data snapshot (including failures, which are re-raised).
  2. Feature rows are cached once FINAL: a week's row is reused only when every daily value it
     depends on (through its data cutoff) was already public at the time. Rows that could still
     change are recomputed from the data visible at that moment. No future data is ever used.
  3. Walk-forward predictions resume from the first week whose features changed, with the exact
     same running state (errors, sigma, bias) the original loop would have.

Only valid when the series passed in are prefixes of the same full history, as in the backtest
(bot.availability.PointInTimeData). The live bot keeps using current_estimate directly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from bot.backtest import NEEDED, _sigma, add_point_in_time_choice, row_brier
from bot.estimate import current_estimate
from bot.model import actual_release_date, build_features, make_row, survey_window


class RowCache:
    """make_row, with rows cached once all the data they read was public."""

    def __init__(self):
        self.rows: dict = {}
        self._need: dict = {}
        self.hits = self.misses = 0

    def _needed_through(self, release, prev_release, k: int) -> pd.Timestamp:
        """Latest date whose daily value this row reads (a pure function of the dates; memoized)."""
        key = (release, prev_release, k)
        if key not in self._need:
            rel = actual_release_date(release)
            _, e = survey_window(release)
            _, ep = survey_window(prev_release)
            self._need[key] = max(min(rel - pd.Timedelta(days=k), e), ep)
        return self._need[key]

    def make(self, release, prev_release, pmms, pmms_prev, daily, t10, k):
        need = self._needed_through(release, prev_release, k)
        final = (len(daily) and daily.index[-1] >= need) and (len(t10) and t10.index[-1] >= need)
        key = (release, prev_release, k, pmms, pmms_prev)
        if final and key in self.rows:
            self.hits += 1
            return self.rows[key]
        self.misses += 1
        row = make_row(release, prev_release, pmms, pmms_prev, daily, t10, k)
        if final:
            self.rows[key] = row
        return row


class IncrementalWalkForward:
    """walk_forward(feats, models) for the trading model, resumed from the first changed week."""

    def __init__(self, fit_weeks=config.FIT_WINDOW_WEEKS, min_train=config.MIN_TRAIN_WEEKS,
                 bias_weeks=config.BIAS_ADJUST_WEEKS):
        self.fit_weeks, self.min_train, self.bias_weeks = fit_weeks, min_train, bias_weeks
        self.state: dict = {}

    def __call__(self, features: pd.DataFrame, models, k: int) -> pd.DataFrame:
        feats = features.dropna(subset=NEEDED)
        key = (k, tuple(m.name for m in models), tuple(feats.columns))
        st = self.state.setdefault(key, {"keys": [], "marks": [], "records": [], "b_raw": [], "b_adj": [],
                                         "raw": {m.name: [] for m in models}, "adj": {m.name: [] for m in models}})
        idx, vals = feats.index, feats.to_numpy()
        j, n = 0, min(len(st["keys"]), len(feats))
        while j < n and st["keys"][j] == (idx[j], vals[j].tobytes()):
            j += 1
        if j < len(st["keys"]):                       # roll back to the state after week j-1
            n_rec, n_err = st["marks"][j - 1] if j > 0 else (0, {m.name: 0 for m in models})
            del st["keys"][j:], st["marks"][j:], st["records"][n_rec:], st["b_raw"][n_rec:], st["b_adj"][n_rec:]
            for m in models:
                del st["raw"][m.name][n_err[m.name]:], st["adj"][m.name][n_err[m.name]:]
        raw_err, adj_err, records = st["raw"], st["adj"], st["records"]
        fit_weeks, min_train, bias_weeks = self.fit_weeks, self.min_train, self.bias_weeks
        for i in range(j, len(feats)):                # same loop body as backtest.walk_forward
            release = idx[i]
            train = feats.iloc[max(0, i - fit_weeks):i]
            if len(train) >= min_train:
                row = feats.loc[release]
                for m in models:
                    fitted = m.fit(train)
                    est = fitted.predict(row)
                    recent = raw_err[m.name][-bias_weeks:] if bias_weeks else []
                    bias = float(np.mean(recent)) if bias_weeks and len(recent) >= bias_weeks else 0.0
                    est_adj = est + bias
                    actual = row["pmms"]
                    rec = {
                        "release": release, "model": m.name, "actual": actual,
                        "estimate": est, "sigma": _sigma(raw_err[m.name][-fit_weeks:], fitted),
                        "error": actual - est,
                        "estimate_adj": est_adj, "sigma_adj": _sigma(adj_err[m.name][-fit_weeks:], fitted),
                        "error_adj": actual - est_adj,
                    }
                    records.append(rec)
                    st["b_raw"].append(row_brier(rec["estimate"], rec["sigma"], rec["actual"]))
                    st["b_adj"].append(row_brier(rec["estimate_adj"], rec["sigma_adj"], rec["actual"]))
                    raw_err[m.name].append(actual - est)
                    adj_err[m.name].append(actual - est_adj)
            st["keys"].append((release, vals[i].tobytes()))
            st["marks"].append((len(records), {m.name: len(raw_err[m.name]) for m in models}))
        df = pd.DataFrame(list(records))
        return add_point_in_time_choice(df, list(st["b_raw"]), list(st["b_adj"]))


class PointInTimeEstimator:
    """Callable like current_estimate(pmms, daily, t10); exact same results, much faster."""

    def __init__(self):
        self.rows = RowCache()
        self.walk = IncrementalWalkForward()
        self.results: dict = {}

    def _features(self, pmms, daily, t10, k):
        return build_features(pmms, daily, t10, k, row_fn=self.rows.make)

    def __call__(self, pmms, daily, t10):
        key = tuple((len(s), s.index[-1] if len(s) else None) for s in (pmms, daily, t10))
        if key in self.results:
            r = self.results[key]
            if isinstance(r, BaseException):
                raise r
            return r
        try:
            r = current_estimate(pmms, daily, t10, features_fn=self._features, walk_fn=self.walk)
        except Exception as exc:
            self.results[key] = exc
            raise
        self.results[key] = r
        return r
