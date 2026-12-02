"""Walk-forward backtest: for each past week, train only on earlier weeks,
predict, then compare to what Freddie Mac actually printed.

Each prediction is stored two ways:
  estimate      the model's raw number
  estimate_adj  the raw number plus the model's average recent miss (bias fix)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from bot.model import MODELS, Model, _rmse, build_features, prob_above

NEEDED = ["pmms", "pmms_prev", "ob", "ob_prev", "t10", "t10_prev"]

RUNS = {  # label -> days before release that data runs through
    "Tue run (data thru Mon)": 3,
    "Wed run (data thru Tue)": 2,
    "Thu run (data thru Wed)": 1,
}


def _sigma(recent_errors, fitted) -> float:
    s = _rmse(recent_errors) if len(recent_errors) >= 13 else fitted.in_sample_rmse * 1.25
    return max(s, config.SIGMA_FLOOR)


def walk_forward(features: pd.DataFrame, models: list[Model] = MODELS,
                 fit_weeks: int = config.FIT_WINDOW_WEEKS,
                 min_train: int = config.MIN_TRAIN_WEEKS,
                 bias_weeks: int = config.BIAS_ADJUST_WEEKS) -> pd.DataFrame:
    feats = features.dropna(subset=NEEDED)
    raw_err = {m.name: [] for m in models}
    adj_err = {m.name: [] for m in models}
    records = []
    for i, release in enumerate(feats.index):
        train = feats.iloc[max(0, i - fit_weeks):i]
        if len(train) < min_train:
            continue
        row = feats.loc[release]
        for m in models:
            fitted = m.fit(train)
            est = fitted.predict(row)
            recent = raw_err[m.name][-bias_weeks:] if bias_weeks else []
            bias = float(np.mean(recent)) if bias_weeks and len(recent) >= bias_weeks else 0.0
            est_adj = est + bias
            actual = row["pmms"]
            records.append({
                "release": release, "model": m.name, "actual": actual,
                "estimate": est, "sigma": _sigma(raw_err[m.name][-fit_weeks:], fitted),
                "error": actual - est,
                "estimate_adj": est_adj, "sigma_adj": _sigma(adj_err[m.name][-fit_weeks:], fitted),
                "error_adj": actual - est_adj,
            })
            raw_err[m.name].append(actual - est)
            adj_err[m.name].append(actual - est_adj)
    df = pd.DataFrame(records)
    return add_point_in_time_choice(df)


def row_brier(est: float, sigma: float, actual: float, half_width: float = 0.15) -> float:
    """Average Brier score over 'Above X' strikes around one estimate (same grid as calibration())."""
    center = round(est, 2)
    total, n = 0.0, 0
    for k in np.arange(-half_width, half_width + 1e-9, 0.01):
        strike = round(center + k, 2)
        p = prob_above(strike, est, sigma)
        y = float(round(actual, 2) - strike > 0.005)
        total += (p - y) ** 2
        n += 1
    return total / n


def add_point_in_time_choice(df: pd.DataFrame, brier_raw=None, brier_adj=None) -> pd.DataFrame:
    """For each week, decide 'bias fix on or off' using ONLY earlier weeks' results,
    by the same rule the live bot uses (lower Brier score wins). Adds *_pit columns.
    brier_raw / brier_adj: per-row scores already computed with row_brier (backtest cache)."""
    if df.empty:
        return df
    df = df.copy()
    df["brier_raw"] = brier_raw if brier_raw is not None else [
        row_brier(e, s, a) for e, s, a in zip(df.estimate, df.sigma, df.actual)]
    df["brier_adj"] = brier_adj if brier_adj is not None else [
        row_brier(e, s, a) for e, s, a in zip(df.estimate_adj, df.sigma_adj, df.actual)]
    df["fix_pit"] = False
    for name, g in df.groupby("model", sort=False):
        prev_raw = g["brier_raw"].shift().expanding().mean()
        prev_adj = g["brier_adj"].shift().expanding().mean()
        enough = g["brier_raw"].shift().expanding().count() >= 13
        df.loc[g.index, "fix_pit"] = (enough & (prev_adj < prev_raw)).fillna(False).astype(bool)
    df["estimate_pit"] = np.where(df.fix_pit, df.estimate_adj, df.estimate)
    df["sigma_pit"] = np.where(df.fix_pit, df.sigma_adj, df.sigma)
    df["error_pit"] = df.actual - df.estimate_pit
    return df


def _cols(adjusted) -> tuple[str, str, str]:
    """adjusted: False = raw, True = always bias fix, "pit" = point-in-time choice."""
    if adjusted == "pit":
        return "error_pit", "estimate_pit", "sigma_pit"
    return ("error_adj", "estimate_adj", "sigma_adj") if adjusted else ("error", "estimate", "sigma")


def summarize(preds: pd.DataFrame, adjusted=False) -> pd.DataFrame:
    err_col, est_col, _ = _cols(adjusted)

    def stats(g):
        bp = g[err_col].abs() * 100
        return pd.Series({
            "weeks": len(g),
            "bias (bp)": g[err_col].mean() * 100,   # + means the model runs low
            "avg miss (bp)": bp.mean(),
            "RMSE (bp)": _rmse(g[err_col]) * 100,
            "within 3bp": (bp <= 3.0001).mean(),
            "within 5bp": (bp <= 5.0001).mean(),
            "exact": (g[est_col].round(2) == g["actual"].round(2)).mean(),
            "worst (bp)": bp.max(),
        })
    order = [m.name for m in MODELS]
    out = preds.groupby("model").apply(stats, include_groups=False)
    return out.reindex([o for o in order if o in out.index])


def strike_outcomes(preds: pd.DataFrame, adjusted=False, half_width: float = 0.15) -> pd.DataFrame:
    """For every week, score 'Above X' strikes around the estimate, like Kalshi lists them."""
    _, est_col, sig_col = _cols(adjusted)
    rows = []
    for r in preds.itertuples():
        est, sig = getattr(r, est_col), getattr(r, sig_col)
        center = round(est, 2)
        for k in np.arange(-half_width, half_width + 1e-9, 0.01):
            strike = round(center + k, 2)
            rows.append({
                "release": r.release, "strike": strike,
                "p_yes": prob_above(strike, est, sig),
                "yes": float(round(r.actual, 2) - strike > 0.005),
            })
    return pd.DataFrame(rows)


def calibration(preds: pd.DataFrame, adjusted=False) -> tuple[float, pd.DataFrame]:
    """Brier score (lower is better; 0.25 = coin flip) and a reliability table:
    when the model says 70%, does it happen about 70% of the time?"""
    so = strike_outcomes(preds, adjusted)
    brier = float(((so["p_yes"] - so["yes"]) ** 2).mean())
    bins = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0001]
    labels = ["0-10%", "10-30%", "30-50%", "50-70%", "70-90%", "90-100%"]
    so["bucket"] = pd.cut(so["p_yes"], bins=bins, labels=labels, right=False)
    table = so.groupby("bucket", observed=False).agg(
        strikes=("yes", "size"), model_said=("p_yes", "mean"), actually_happened=("yes", "mean"))
    return brier, table


def use_bias_fix(preds_one_model: pd.DataFrame) -> bool:
    """Keep the bias fix only if it made the probabilities better (lower Brier) over the
    weeks in `preds_one_model`. Needs at least 13 weeks. The live bot only ever passes
    past weeks, so this is a point-in-time choice."""
    if len(preds_one_model) < 13:
        return False
    if "brier_raw" in preds_one_model:
        return preds_one_model["brier_adj"].mean() < preds_one_model["brier_raw"].mean()
    return calibration(preds_one_model, True)[0] < calibration(preds_one_model, False)[0]


def run_all(pmms, daily, t10, models: list[Model] = MODELS) -> dict:
    results = {}
    for label, k in RUNS.items():
        preds = walk_forward(build_features(pmms, daily, t10, k), models)
        preds.insert(0, "run", label)
        results[label] = preds
    return results
