"""This week's estimate from whatever data is in hand right now."""
from __future__ import annotations

import numpy as np

import config
from bot.backtest import use_bias_fix, walk_forward
from bot.model import MODELS, build_features, make_row, next_release_after


def current_estimate(pmms, daily, t10, features_fn=None, walk_fn=None) -> dict:
    """This week's estimate. `features_fn` / `walk_fn` let the backtest plug in cached versions
    that return exactly what build_features / walk_forward return."""
    features_fn = features_fn or build_features
    walk_fn = walk_fn or (lambda feats, models, k: walk_forward(feats, models))
    model = next(m for m in MODELS if m.name == config.MODEL_NAME)
    last_date, last_pmms = pmms.index[-1], float(pmms.iloc[-1])
    release = next_release_after(last_date)
    data_through = daily.index[-1]   # Treasury data posts a day later; the model fills that gap
    days_before = int((release - data_through).days)
    k = int(np.clip(days_before, 1, 7))

    # Train on history built with the same data timing as right now.
    feats = features_fn(pmms, daily, t10, k)
    preds = walk_fn(feats, [model], k)
    fix = use_bias_fix(preds)
    train = feats.dropna().iloc[-config.FIT_WINDOW_WEEKS:]
    row = make_row(release, last_date, np.nan, last_pmms, daily, t10, k)
    est = model.fit(train).predict(row)
    if fix:
        est += float(preds["error"].iloc[-config.BIAS_ADJUST_WEEKS:].mean())
    sigma = float(preds["sigma_adj" if fix else "sigma"].iloc[-1])
    return {
        "release": release, "data_through": data_through, "days_before_release": days_before,
        "last_date": last_date, "last_pmms": last_pmms,
        "estimate": float(est), "sigma": sigma, "bias_fix": fix,
    }
