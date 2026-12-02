"""Research report on the full backtest. READ-ONLY: it changes nothing.

Usage (in the bot folder):   py research_report.py
Options:  --no-kalshi    skip the Kalshi look-ups (other mortgage series, series details)

What it reads:  data/backtest_*.csv (the saved results of the last full backtest) and data/bot.db
                (opened read-only: the market list, price history and rate data).
What it writes: a new folder data/research/<date-time>/ with report.txt, the tables as CSV files,
                and a copy of the backtest CSVs it used. Nothing else is created or changed.

It also replays the "no pause, conservative fills" run once in memory (same frozen code) to get
the check-by-check log, which the saved CSVs don't include (needed for the 73 error checks and the
forecast-error analysis). It first confirms that replay matches the saved CSVs exactly.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sqlite3
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import config
from bot.data_layer import load_series
from bot.kalshi_client import CANDLE_COLUMNS, parse_market
from bot.market_compare import select_for_backtest, settled_weekly_markets
from bot.model import actual_release_date
from bot.strategy import decide_with_reason, fees_from_series

ET = "America/New_York"
REPLAYS = ["rules", "nopause", "optimistic", "baseline"]
SKIPPED = "skipped: model not eligible yet"
LINES: list[str] = []
TABLES: dict[str, pd.DataFrame] = {}
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 400)


# ---------------------------------------------------------------- output helpers
def say(*parts) -> None:
    line = " ".join(str(p) for p in parts)
    print(line, flush=True)
    LINES.append(line)


def show(df: pd.DataFrame, title: str | None = None, name: str | None = None, digits: int = 3) -> None:
    if title:
        say(title)
    if df is None or len(df) == 0:
        say("  (none)")
        return
    say(df.to_string(float_format=lambda x: f"{x:.{digits}f}"))
    if name:
        TABLES[name] = df


def section(n, title: str) -> None:
    say("")
    say("=" * 100)
    say(f"{n}. {title}")
    say("=" * 100)


def money(x: float) -> str:
    return f"${x:+,.2f}"


# ---------------------------------------------------------------- statistics helpers
def boot(x, n: int = 20000, seed: int = 7) -> dict:
    """Resample whole weeks (each value is one week). Returns 90%/95% ranges for the mean."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return {"lo90": np.nan, "hi90": np.nan, "lo95": np.nan, "hi95": np.nan, "share_le_0": np.nan}
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return {"lo90": np.percentile(m, 5), "hi90": np.percentile(m, 95),
            "lo95": np.percentile(m, 2.5), "hi95": np.percentile(m, 97.5), "share_le_0": float((m <= 0).mean())}


def t_stat(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2 or x.std(ddof=1) == 0:
        return np.nan
    return float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x))))


def sign_test_p(wins: int, n: int) -> float:
    """Two-sided exact binomial test against 50/50."""
    if n == 0:
        return np.nan
    k = min(wins, n - wins)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def norm_cdf(z):
    z = np.asarray(z, dtype=float)
    return 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))


def poisson_binomial_le(ps, k: int) -> float:
    dist = np.array([1.0])
    for p in ps:
        dist = np.convolve(dist, [1 - p, p])
    return float(dist[: k + 1].sum())


# ---------------------------------------------------------------- loading
def et_date(ts: pd.Series) -> pd.Series:
    """Unix seconds -> Eastern time, keeping the input's index (so assignments line up)."""
    return pd.to_datetime(ts.astype("float64"), unit="s", utc=True).dt.tz_convert(ET)


def load_inputs(data_dir: Path, out_dir: Path) -> dict:
    files = [f"backtest_{n}_orders.csv" for n in REPLAYS] + [f"backtest_{n}_weeks.csv" for n in REPLAYS] + \
            ["backtest_nopause_decisions.csv"]
    missing = [f for f in files if not (data_dir / f).exists()]
    if missing:
        raise SystemExit(f"Missing saved backtest files: {missing}. Run the full backtest first.")
    (out_dir / "inputs").mkdir(parents=True, exist_ok=True)
    say("Saved backtest files used (copied unchanged into the research folder):")
    for f in files:
        p = data_dir / f
        shutil.copy2(p, out_dir / "inputs" / f)
        say(f"  {f:34s} {p.stat().st_size / 1e6:7.2f} MB   saved {datetime.fromtimestamp(p.stat().st_mtime):%Y-%m-%d %H:%M}")
    orders = {n: pd.read_csv(data_dir / f"backtest_{n}_orders.csv", dtype={"week_key": str}) for n in REPLAYS}
    weeks = {n: pd.read_csv(data_dir / f"backtest_{n}_weeks.csv", dtype={"week": str}) for n in REPLAYS}
    dec = pd.read_csv(data_dir / "backtest_nopause_decisions.csv")
    return {"orders": orders, "weeks": weeks, "dec": dec}


def open_db_readonly(db_path: Path) -> sqlite3.Connection:
    uri = db_path.resolve().as_uri() + "?mode=ro"
    return sqlite3.connect(uri, uri=True, timeout=30)


def week_key(m: dict) -> str:
    return m["close_time"].tz_convert(ET).date().isoformat()


# ---------------------------------------------------------------- the replay used for check-level detail
def frames_match(a: pd.DataFrame, b: pd.DataFrame, cols: list[str]) -> tuple[bool, int]:
    if len(a) != len(b):
        return False, abs(len(a) - len(b))
    a = a[cols].reset_index(drop=True)
    b = b[cols].reset_index(drop=True)
    bad = np.zeros(len(a), dtype=bool)
    for c in cols:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(dtype=float), y.to_numpy(dtype=float)
            same = np.isclose(xv, yv, rtol=0, atol=1e-9) | (np.isnan(xv) & np.isnan(yv))
        else:
            same = (x.astype(str).fillna("") == y.astype(str).fillna("")).to_numpy() | (x.isna() & y.isna()).to_numpy()
        bad = bad | ~same
    return (not bad.any()), int(bad.sum())


def replay_for_detail(markets, candles, pmms, daily, t10, saved_orders, saved_dec):
    from bot import sim
    fee_info = {s: {"fee_type": "quadratic", "fee_multiplier": 1} for s in {m["series"] for m in markets}}
    t0 = time.time()
    c = sim.run_simulation(markets, candles, pmms, daily, t10, estimate_cache={}, fee_info=fee_info,
                           honor_pause=False)
    secs = time.time() - t0
    checks = pd.read_sql_query("SELECT * FROM checks", c)
    orders = pd.read_sql_query("SELECT * FROM paper_orders ORDER BY id", c)
    dec = pd.read_sql_query("SELECT * FROM decisions", c)
    ok_o, n_o = frames_match(saved_orders.sort_values("id"), orders,
                             ["ticker", "side", "kind", "price", "contracts", "status", "placed_ts", "filled_ts", "pnl"])
    ok_d, n_d = frames_match(saved_dec, dec, ["ts", "ticker", "action", "reason", "side", "kind", "price", "contracts",
                                              "p_model", "bid", "ask"])
    say(f"Replayed 'no pause, conservative fills' in memory in {secs:.1f}s (fees: quadratic, multiplier 1, no maker fee,"
        f" as the backtest printed).")
    say(f"  Orders match the saved CSV: {'YES' if ok_o else f'NO ({n_o} rows differ)'}   "
        f"Decisions match: {'YES' if ok_d else f'NO ({n_d} rows differ)'}")
    if not (ok_o and ok_d):
        say("  NOTE: the replay does not exactly reproduce the saved results (rate data may have been revised since).")
        say("  Profit and fill numbers below still come from the saved CSVs; check-level detail is approximate.")
    return checks, ok_o and ok_d


# ---------------------------------------------------------------- Q1 coverage
def q1_coverage(raw, parsed_all, markets_used, weeks_rules, pmms, client) -> None:
    section(1, "HISTORICAL COVERAGE: why the replay jumps from Feb 2024 to Aug 2026; KXFRM vs KX30YMORTW")
    p = pd.DataFrame(parsed_all)
    p["close_et"] = p.close_time.dt.tz_convert(ET)
    p["open_et"] = p.open_time.dt.tz_convert(ET)
    rows = []
    for s, g in p.groupby("series"):
        ev = g.groupby("event_ticker")
        per_ev = ev.strike.agg(["count", "min", "max"])
        steps = []
        for _, e in ev:
            u = np.sort(e.strike.dropna().unique())
            if len(u) > 1:
                steps.append(np.median(np.diff(u)))
        rows.append({
            "series": s, "markets": len(g), "weekly events": g.event_ticker.nunique(),
            "first close (ET)": g.close_et.min().date(), "last close (ET)": g.close_et.max().date(),
            "settled": int(g.result.isin(["yes", "no"]).sum()),
            "strikes per event (median)": float(per_ev["count"].median()),
            "strike step bp (median)": round(float(np.median(steps)) * 100, 2) if steps else np.nan,
            "strike span bp (median)": round(float((per_ev["max"] - per_ev["min"]).median()) * 100, 1),
            "close time ET (most common)": g.close_et.dt.strftime("%a %H:%M").mode().iat[0],
            "hours open (median)": round(float(((g.close_time - g.open_time).dt.total_seconds() / 3600).median()), 1),
            "volume per market (median)": float(g.volume.median()) if g.volume.notna().any() else np.nan,
            "volume per market (mean)": float(g.volume.mean()) if g.volume.notna().any() else np.nan,
            "strike types": ", ".join(f"{k} {v}" for k, v in g.strike_type.value_counts().items()),
            "from historical endpoint": int(g.historical.sum()),
        })
    show(pd.DataFrame(rows).set_index("series").T, "Market list as saved by the backtest (all markets, by series):",
         "q1_series_summary")

    say("")
    say("Close weekday of each weekly event (ET):")
    ev = p.drop_duplicates("event_ticker")
    show(pd.crosstab(ev.series, ev.close_et.dt.day_name()), name="q1_close_weekdays")

    # Fields Kalshi sends for one series but not the other
    by_series: dict[str, list[dict]] = {}
    for m in raw:
        by_series.setdefault(m.get("_series"), []).append(m)
    keysets = {s: {k for m in ms for k, v in m.items() if v not in (None, "", [], {})} for s, ms in by_series.items()}
    if len(keysets) == 2:
        (s1, k1), (s2, k2) = keysets.items()
        say("")
        say(f"Fields filled in for {s1} only: {sorted(k1 - k2) or 'none'}")
        say(f"Fields filled in for {s2} only: {sorted(k2 - k1) or 'none'}")
    for s, ms in by_series.items():
        last = max(ms, key=lambda m: m.get("close_time") or "")
        for k in ("title", "subtitle", "yes_sub_title", "rules_primary"):
            if last.get(k):
                say(f"  {s} latest market {k}: {str(last[k])[:240]}")

    if client is not None:
        say("")
        say("Series details from Kalshi:")
        for s in by_series:
            try:
                info = client.series(s)
                keep = {k: info.get(k) for k in ("title", "frequency", "category", "tags", "settlement_sources",
                                                 "fee_type", "fee_multiplier", "contract_url") if info.get(k) not in (None, "", [])}
                say(f"  {s}: {json.dumps(keep, default=str)[:600]}")
            except Exception as exc:
                say(f"  {s}: could not read ({exc})")

    # Gaps between weekly events, and Freddie Mac release weeks with no market
    say("")
    sel = pd.DataFrame(markets_used)
    sel["week"] = sel.close_time.dt.tz_convert(ET).dt.date
    weeks_used = sorted(sel.week.unique())
    ser_of_week = sel.groupby("week").series.agg(lambda x: x.mode().iat[0])
    gaps = [(a, b, (b - a).days) for a, b in zip(weeks_used[:-1], weeks_used[1:]) if (b - a).days > 9]
    say(f"Weeks in the backtest: {len(weeks_used)} ({weeks_used[0]} to {weeks_used[-1]}). Gaps longer than 9 days:")
    for a, b, d in gaps:
        say(f"  {a} ({ser_of_week[a]}) -> {b} ({ser_of_week[b]}): {d} days, about {round(d / 7) - 1} missing release weeks")

    releases = sorted({actual_release_date(d).date() for d in pmms.index
                       if weeks_used[0] <= actual_release_date(d).date() <= weeks_used[-1]})
    missing = [r for r in releases if r not in set(weeks_used)]
    big = max(gaps, key=lambda g: g[2]) if gaps else None
    in_big = [r for r in missing if big and big[0] < r < big[1]]
    other = [r for r in missing if r not in in_big]
    say(f"Freddie Mac releases between the first and last backtest week: {len(releases)}; with a backtest market: "
        f"{len(releases) - len(missing)}; without: {len(missing)} ({len(in_big)} inside the largest gap, {len(other)} elsewhere)")

    # For releases outside the big gap: is there a market in the list that the filters dropped?
    allp = p.copy()
    allp["day"] = allp.close_et.dt.date
    why = []
    for r in other:
        near = allp[(allp.day >= r - pd.Timedelta(days=2)) & (allp.day <= r + pd.Timedelta(days=2))]
        if near.empty:
            why.append({"release": r, "weekday": pd.Timestamp(r).day_name(), "in Kalshi list": "no market within 2 days",
                        "detail": ""})
            continue
        settled = near[near.result.isin(["yes", "no"])]
        days = ", ".join(sorted({f"{d} ({pd.Timestamp(d).day_name()[:3]})" for d in near.day}))
        if settled.empty:
            reason = "markets not settled"
        elif not set(settled.day) & {r}:
            reason = "market closes on a different day than the release"
        else:
            reason = "dropped by the strike filter (no strike near the prior print)"
        why.append({"release": r, "weekday": pd.Timestamp(r).day_name(), "in Kalshi list": reason,
                    "detail": f"{near.event_ticker.nunique()} event(s) closing {days}"})
    show(pd.DataFrame(why), "Release weeks with no backtest market (outside the largest gap):", "q1_missing_weeks")

    # Markets whose close date is not a release date (the settlement check skipped these)
    rel_set = {actual_release_date(d).date() for d in pmms.index}
    off = sel[~sel.week.isin(rel_set)].drop_duplicates("event_ticker")
    say(f"Backtest weekly events whose close date is not a Freddie Mac release date: {len(off)} "
        f"({int(sel[~sel.week.isin(rel_set)].shape[0])} strikes; the settlement check skips these)")
    if len(off):
        show(off.assign(weekday=off.close_time.dt.tz_convert(ET).dt.day_name())[["event_ticker", "series", "week", "weekday"]]
             .reset_index(drop=True), name="q1_offday_events")

    w = weeks_rules.copy()
    w["series"] = w.week.map({str(k): v for k, v in ser_of_week.items()})
    w["eligible"] = w.status != SKIPPED
    show(w.groupby("series").agg(weeks=("week", "size"), eligible=("eligible", "sum"),
                                 first=("week", "min"), last=("week", "max"),
                                 traded=("status", lambda s: int((s == "traded").sum()))),
         "Backtest weeks by series (rules replay):", "q1_weeks_by_series")
    first_ok = w[w.eligible].week.min()
    say(f"First week the model could trade: {first_ok}. Earlier weeks are skipped because the model only trains on "
        f"Freddie Mac data from {config.TRAIN_START} (survey method change) and needs {config.MIN_TRAIN_WEEKS} weeks.")

    # Other mortgage series on Kalshi that might fill the gap
    if client is not None and big:
        say("")
        say(f"Looking on Kalshi for other mortgage-rate series that could cover {big[0]} to {big[1]}...")
        found = {}
        for cat in ("Economics", "Financials"):
            try:
                cursor, pages = None, 0
                while pages < 20:
                    params = {"category": cat}
                    if cursor:
                        params["cursor"] = cursor
                    data = client._get("/series", params)
                    for s in data.get("series") or []:
                        found[s.get("ticker")] = s
                    cursor, pages = data.get("cursor"), pages + 1
                    if not cursor:
                        break
            except Exception as exc:
                say(f"  could not list {cat} series ({exc})")
        words = ("mortg", "frm", "pmms", "30yr", "30-year", "30 year", "freddie")
        cand = [s for t, s in found.items() if t and any(w_ in (t + " " + str(s.get("title", ""))).lower() for w_ in words)]
        say(f"  Series listed: {len(found)}; mortgage-related: {len(cand)}")
        rows = []
        for s in sorted(cand, key=lambda s: s.get("ticker"))[:25]:
            t = s.get("ticker")
            try:
                ms = client.all_markets(t)
            except Exception as exc:
                rows.append({"series": t, "title": str(s.get("title"))[:50], "frequency": s.get("frequency"),
                             "markets": f"error: {exc}"})
                continue
            pm = pd.DataFrame([parse_market(m) for m in ms])
            if pm.empty:
                rows.append({"series": t, "title": str(s.get("title"))[:50], "frequency": s.get("frequency"), "markets": 0})
                continue
            d = pm.close_time.dt.tz_convert(ET).dt.date
            evd = sorted(set(d))
            spacing = float(np.median(np.diff([pd.Timestamp(x).value / 864e11 for x in evd]))) if len(evd) > 1 else np.nan
            in_gap = sum(1 for x in evd if big[0] < x < big[1])
            rows.append({"series": t, "title": str(s.get("title"))[:50], "frequency": s.get("frequency"),
                         "markets": len(pm), "close dates": len(evd), "first": min(evd), "last": max(evd),
                         "days between close dates (median)": spacing, "close dates inside gap": in_gap,
                         "used by bot": t in config.KALSHI_SERIES})
        show(pd.DataFrame(rows), "Mortgage-related series on Kalshi:", "q1_kalshi_series")


# ---------------------------------------------------------------- Q2 calibration
def add_trade_columns(o: pd.DataFrame, series_of_week: dict, pmms_by_release: dict) -> pd.DataFrame:
    f = o[(o.status == "filled") & o.pnl.notna()].copy()
    f["series"] = f.week_key.map(series_of_week)
    f["model_said"] = np.where(f.side == "YES", f.p_model, 1 - f.p_model)
    yes = f.result.astype(str).str.lower() == "yes"
    f["won"] = np.where(f.side == "YES", yes, ~yes).astype(int)
    f["actual"] = f.week_key.map(pmms_by_release)
    f["strike_minus_est_bp"] = (f.strike - f.estimate) * 100
    f["sigma_bp"] = f.sigma * 100
    f["band"] = np.where(f.model_said < 0.5, "under 50%", "50% or more")
    f["mid_at_place"] = (f.bid + f.ask) / 2
    f["market_said"] = np.where(f.side == "YES", f.mid_at_place, 1 - f.mid_at_place)
    f["placed_et"] = et_date(f.placed_ts)
    f["day_placed"] = [(pd.Timestamp(wk).date() - t.date()).days for wk, t in zip(f.week_key, f.placed_et)]
    return f


def clustered_win_test(f: pd.DataFrame, n_sim: int = 20000, seed: int = 11) -> dict:
    """If the model's own forecast distribution were right, how often would these trades win this few times?
    All trades in the same week share one surprise (the actual print), so they rise and fall together."""
    if f.empty:
        return {}
    weeks = sorted(f.week_key.unique())
    idx = f.week_key.map({w: i for i, w in enumerate(weeks)}).to_numpy()
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n_sim, len(weeks)))
    sig = np.maximum(f.sigma.to_numpy(dtype=float), config.SIGMA_FLOOR)
    est = f.estimate.to_numpy(dtype=float)
    thr = f.strike.to_numpy(dtype=float) + np.where(f.strike_type == "greater_or_equal", -0.005, 0.005)
    X = est[None, :] + sig[None, :] * Z[:, idx]
    yes = X > thr[None, :]
    win = np.where((f.side == "YES").to_numpy()[None, :], yes, ~yes)
    total = win.sum(axis=1)
    obs = int(f.won.sum())
    return {"trades": len(f), "weeks": len(weeks), "expected wins": float(f.model_said.sum()),
            "simulated mean wins": float(total.mean()), "actual wins": obs,
            "chance of this few wins, weeks linked": float((total <= obs).mean()),
            "chance if trades were independent": poisson_binomial_le(f.model_said.to_numpy(), obs)}


def forecast_errors(checks: pd.DataFrame, pmms_by_release: dict, eligible_weeks: set, series_of_week: dict) -> pd.DataFrame:
    c = checks[checks.estimate.notna() & checks.sigma.notna() & checks.release_date.notna()].copy()
    if c.empty:
        return c
    c["when"] = et_date(c.ts)
    c = c[c.when.dt.hour == config.RUN_HOUR_ET]
    c["day"] = c.when.dt.date
    c = c.sort_values("ts").drop_duplicates(["release_date", "day"])
    c = c[c.release_date.isin(eligible_weeks)]
    c["actual"] = c.release_date.map(pmms_by_release)
    c = c[c.actual.notna()]
    c["sig"] = np.maximum(c.sigma, config.SIGMA_FLOOR)
    c["err_bp"] = (c.actual - c.estimate) * 100
    c["z"] = (c.actual - c.estimate) / c.sig
    c["days_before_release"] = [(pd.Timestamp(r).date() - d).days for r, d in zip(c.release_date, c.day)]
    c["series"] = c.release_date.map(series_of_week)
    c["pit"] = norm_cdf(c.z.to_numpy())
    return c


def summarize_errors(c: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    def agg(g):
        return pd.Series({"weeks": g.release_date.nunique(), "checks": len(g),
                          "mean error bp": g.err_bp.mean(), "RMSE bp": math.sqrt((g.err_bp ** 2).mean()),
                          "model sigma bp (median)": (g.sig * 100).median(),
                          "mean z": g.z.mean(), "sd of z (1.0 = right width)": g.z.std(ddof=1),
                          "|z|<0.5 (expect 38%)": (g.z.abs() < 0.5).mean(), "|z|<1 (expect 68%)": (g.z.abs() < 1).mean(),
                          "|z|<2 (expect 95%)": (g.z.abs() < 2).mean()})
    rows = []
    groups = [("all", c)] if not by else list(c.groupby(by))
    for k, g in groups:
        r = agg(g)
        r.name = k if not isinstance(k, tuple) else " / ".join(map(str, k))
        rows.append(r)
    return pd.DataFrame(rows)


def reliability(d: pd.DataFrame, col: str) -> pd.DataFrame:
    bins = [0, .05, .1, .3, .5, .7, .9, .95, 1.0001]
    labels = ["0-5%", "5-10%", "10-30%", "30-50%", "50-70%", "70-90%", "90-95%", "95-100%"]
    x = d.assign(b=pd.cut(d[col], bins, labels=labels, include_lowest=True))
    return x.groupby("b", observed=True).agg(obs=("outcome", "size"), weeks=("week", "nunique"),
                                             said=(col, "mean"), happened=("outcome", "mean"))


def nine_am_quotes(dec: pd.DataFrame, mk: dict) -> pd.DataFrame:
    """Same rows the backtest's 'Model vs. market odds' table used."""
    d = dec[dec.p_model.notna() & dec.bid.notna() & dec.ask.notna()][["ts", "ticker", "p_model", "bid", "ask"]].copy()
    d["when"] = et_date(d.ts)
    d = d[d.when.dt.hour == config.RUN_HOUR_ET].drop_duplicates(["ticker", "ts"])
    d = d[d.ticker.isin(mk)]
    d["outcome"] = d.ticker.map(lambda t: 1.0 if mk[t]["result"] == "yes" else 0.0)
    d["week"] = d.ticker.map(lambda t: week_key(mk[t]))
    d["series"] = d.ticker.map(lambda t: mk[t]["series"])
    d["days_before_close"] = [(mk[t]["close_time"].tz_convert(ET).date() - w.date()).days for t, w in zip(d.ticker, d.when)]
    d["mid"] = (d.bid + d.ask) / 2
    d["model_sq"] = (d.p_model - d.outcome) ** 2
    d["market_sq"] = (d.mid - d.outcome) ** 2
    return d


def q2_calibration(data, series_of_week, pmms_by_release, checks, nine, eligible) -> None:
    section(2, "CALIBRATION: why trades the model gave under 50% almost never won")
    f = add_trade_columns(data["orders"]["rules"], series_of_week, pmms_by_release)
    TABLES["q2_filled_trades_rules"] = f
    say(f"Filled trades (all rules, conservative fills): {len(f)} in {f.week_key.nunique()} weeks. "
        f"Total profit {money(f.pnl.sum())}.")
    g = f.groupby(["band", "side"]).agg(trades=("won", "size"), weeks=("week_key", "nunique"),
                                        model_said=("model_said", "mean"), market_said=("market_said", "mean"),
                                        price_paid=("price", "mean"), won=("won", "mean"), wins=("won", "sum"),
                                        contracts=("contracts", "sum"), profit=("pnl", "sum"))
    show(g, "By the model's chance for the side bought, and side (YES = bet the rate prints ABOVE the strike):",
         "q2_band_side")

    say("")
    say("Is the long-shot result luck? Each week's trades share one outcome (the actual print), so they are linked.")
    for band in ("under 50%", "50% or more"):
        r = clustered_win_test(f[f.band == band])
        if r:
            say(f"  {band}: {r['trades']} trades in {r['weeks']} weeks. Model expected {r['expected wins']:.1f} wins "
                f"(simulation {r['simulated mean wins']:.1f}); actual {r['actual wins']}. "
                f"Chance of {'this few' if r['actual wins'] <= r['expected wins'] else 'at most this many'} wins if the model were right: "
                f"{r['chance of this few wins, weeks linked']:.3f} with weeks linked, "
                f"{r['chance if trades were independent']:.4f} if independent.")

    ls = f[f.band == "under 50%"]
    if len(ls):
        wk = ls.groupby("week_key").agg(series=("series", "first"), trades=("won", "size"),
                                        yes=("side", lambda s: int((s == "YES").sum())),
                                        no=("side", lambda s: int((s == "NO").sum())),
                                        strikes=("strike", lambda s: f"{s.min():.2f}-{s.max():.2f}"),
                                        estimate=("estimate", "mean"), sigma_bp=("sigma_bp", "mean"),
                                        actual=("actual", "first"), expected_wins=("model_said", "sum"),
                                        wins=("won", "sum"), profit=("pnl", "sum"))
        wk["actual_minus_est_bp"] = (wk.actual - wk.estimate) * 100
        wk["z"] = wk.actual_minus_est_bp / wk.sigma_bp
        show(wk, "Long-shot trades (model under 50%) by settlement week:", "q2_longshots_by_week")
        al = f[f.week_key.isin(ls.week_key.unique())].groupby("week_key").pnl.sum()
        say(f"Those {len(wk)} weeks, all trades included: {money(al.sum())}.")

    if nine is not None and len(nine):
        say("")
        show(reliability(nine, "p_model"), "Model calibration, all strikes near the estimate (9 AM ET checks with quotes):",
             "q2_reliability_model")
        show(reliability(nine, "mid"), "Market (mid-price) calibration on the same strikes and times:",
             "q2_reliability_market")

    if checks is not None:
        say("")
        fe = forecast_errors(checks, pmms_by_release, eligible, series_of_week)
        TABLES["q2_forecast_errors"] = fe
        if len(fe):
            say("How wide the model's forecast is vs. how wrong it actually was (9 AM ET checks, eligible weeks).")
            say("If 'sd of z' is well below 1, the model spreads its odds too wide and overprices unlikely outcomes;")
            say("if well above 1, it is too confident. 'mean error' shows a lean up or down.")
            show(summarize_errors(fe, []), name="q2_err_all")
            show(summarize_errors(fe, ["series"]), name="q2_err_series")
            show(summarize_errors(fe, ["days_before_release"]), name="q2_err_days")
            pit = np.histogram(fe.pit, bins=np.linspace(0, 1, 11))[0]
            say("Where actual prints landed in the model's forecast (10 equal-chance slices, low to high; flat = right):")
            say("  " + "  ".join(str(int(x)) for x in pit))


# ---------------------------------------------------------------- Q3 concentration
def q3_concentration(data, series_of_week) -> None:
    section(3, "PROFIT CONCENTRATION: how much the results depend on single release weeks")
    rows = []
    for name in REPLAYS:
        w = data["weeks"][name]
        w = w[w.status != SKIPPED].copy()
        x = w.profit.to_numpy(dtype=float)
        s = np.sort(x)
        loo = x.sum() - x
        need, tot = 0, x.sum()
        for v in s[::-1]:
            if tot <= 0:
                break
            tot -= v
            need += 1
        rows.append({"replay": name, "eligible weeks": len(x), "weeks with fills": int((w.filled > 0).sum()),
                     "total": x.sum(), "without best week": x.sum() - s[-1], "without best 2": x.sum() - s[-2:].sum(),
                     "without best 3": x.sum() - s[-3:].sum(), "without worst week": x.sum() - s[0],
                     "without worst 2": x.sum() - s[:2].sum(),
                     "leave-one-week-out min": loo.min(), "leave-one-week-out max": loo.max(),
                     "best weeks to remove to reach <= $0": need if x.sum() > 0 else 0,
                     "best 2 weeks as % of total": 100 * s[-2:].sum() / x.sum() if x.sum() > 0 else np.nan,
                     "gross gains": x[x > 0].sum(), "gross losses": x[x < 0].sum()})
    show(pd.DataFrame(rows).set_index("replay").T, "Totals with individual weeks removed (eligible weeks only):",
         "q3_concentration")
    for name in ("rules", "baseline"):
        w = data["weeks"][name]
        w = w[(w.status != SKIPPED) & (w.filled > 0)].copy()
        w["series"] = w.week.map(series_of_week)
        w["share of gross gains %"] = np.where(w.profit > 0, 100 * w.profit / w.profit[w.profit > 0].sum(), np.nan)
        show(w.sort_values("profit", ascending=False)[["week", "series", "filled", "contracts", "profit",
                                                        "profit_if_1c_worse", "share of gross gains %"]].reset_index(drop=True),
             f"Every week with fills, best to worst ({name}):", f"q3_weeks_{name}")


# ---------------------------------------------------------------- Q4 liquidity and errors
def q4_liquidity_errors(data, mk, candles, checks, series_of_week, eligible) -> None:
    section(4, "LIQUIDITY AND ERRORS: strike-checks with no recent quote, and the error checks")
    dec = data["dec"]
    d = dec[dec.action.isin(["place", "keep", "skip"])].copy()
    d["noq"] = d.bid.isna() & d.ask.isna()
    d["when"] = et_date(d.ts)
    d = d[d.ticker.isin(mk)]
    d["week"] = d.ticker.map(lambda t: week_key(mk[t]))
    d["series"] = d.ticker.map(lambda t: mk[t]["series"])
    d["year"] = d.when.dt.year
    d["days_before_close"] = [(mk[t]["close_time"].tz_convert(ET).date() - w.date()).days for t, w in zip(d.ticker, d.when)]
    d["hour_et"] = d.when.dt.hour
    d["p_bucket"] = pd.cut(d.p_model, [0, .1, .3, .7, .9, 1.0001], labels=["<10%", "10-30%", "30-70%", "70-90%", ">90%"],
                           include_lowest=True)
    say(f"Strike-checks (one per strike per hourly check): {len(d)}; with no bid and no ask in the last "
        f"{config.MAX_QUOTE_AGE_MINUTES} min: {int(d.noq.sum())} ({d.noq.mean():.0%}).")

    def rate(by):
        return d.groupby(by, observed=True).agg(strike_checks=("noq", "size"), no_quote=("noq", "sum"),
                                                share=("noq", "mean"), weeks=("week", "nunique"))
    show(rate(["series", "year"]), "By series and year:", "q4_noq_series_year")
    show(rate(["series", "days_before_close"]), "By days before close:", "q4_noq_days")
    show(rate(["series", "p_bucket"]), "By the model's chance for the strike (near 50% = near the estimate):", "q4_noq_p")
    hr = rate(["series", "hour_et"]).reset_index().pivot(index="hour_et", columns="series", values="share")
    show(hr, "Share with no quote, by hour of the day (ET):", "q4_noq_hour")

    # Why there was no quote: no price candle at all for 2+ hours, or candles with an empty book
    cause, age_h, same_after, stale_bid, stale_ask = [], [], [], [], []
    arr = {}
    for t, c in candles.items():
        c = c.sort_values("end_ts")
        b = c.yes_bid.to_numpy(dtype=float)
        a = c.yes_ask.to_numpy(dtype=float)
        valid = ((b > 0) & (b < 1)) | ((a > 0) & (a < 1))
        arr[t] = (c.end_ts.to_numpy(dtype=np.int64), b, a, valid)
    nq = d[d.noq]
    for t, ts in zip(nq.ticker, nq.ts):
        e, b, a, v = arr.get(t, (np.array([], dtype=np.int64),) * 1 + (np.array([]),) * 3)
        i = int(np.searchsorted(e, ts, side="right")) - 1
        if len(e) == 0 or i < 0:
            cause.append("no price history yet (before the market's first candle)")
            age_h.append(np.nan); same_after.append(np.nan); stale_bid.append(np.nan); stale_ask.append(np.nan)
            continue
        if e[i] <= ts - config.MAX_QUOTE_AGE_MINUTES * 60:
            cause.append("no candle in the last 2 hours (no activity recorded)")
        else:
            cause.append("candle present, but no bid and no ask (empty book)")
        j = np.flatnonzero(v[: i + 1])
        if len(j):
            k = j[-1]
            age_h.append((ts - e[k]) / 3600)
            stale_bid.append(b[k] if 0 < b[k] < 1 else np.nan)
            stale_ask.append(a[k] if 0 < a[k] < 1 else np.nan)
            n = np.flatnonzero(v[i + 1:])
            if len(n):
                m = i + 1 + n[0]
                same_after.append(float((np.nan_to_num(b[m]) == np.nan_to_num(b[k])) and (np.nan_to_num(a[m]) == np.nan_to_num(a[k]))))
            else:
                same_after.append(np.nan)
        else:
            age_h.append(np.nan); same_after.append(np.nan); stale_bid.append(np.nan); stale_ask.append(np.nan)
    nq = nq.assign(cause=cause, last_quote_age_h=age_h, next_quote_same=same_after, stale_bid=stale_bid,
                   stale_ask=stale_ask)
    TABLES["q4_no_quote_checks"] = nq
    show(nq.groupby(["series", "cause"]).agg(strike_checks=("cause", "size"), weeks=("week", "nunique"),
                                             median_hours_since_last_quote=("last_quote_age_h", "median"),
                                             next_quote_identical=("next_quote_same", "mean")),
         "Why there was no quote:", "q4_noq_cause")
    say("('next_quote_identical' = share where the next quote after the silence was exactly the last one before it,")
    say(" i.e. the book likely just sat unchanged while no candles were recorded.)")
    allq = d.groupby("week").noq.mean()
    say(f"Weeks where every strike-check lacked a quote: {int((allq == 1).sum())}; weeks with over half lacking: "
        f"{int((allq > .5).sum())} of {len(allq)}.")

    # Would the bot have traded at the last known (stale) quote? Hypothetical, for bias direction only.
    fees = fees_from_series({"fee_type": "quadratic", "fee_multiplier": 1})
    hyp = []
    one = nq[nq.p_model.notna() & (nq.last_quote_age_h <= 24)].sort_values("ts").drop_duplicates(["ticker", "week"])
    for r in one.itertuples():
        o, reason = decide_with_reason(float(r.p_model), None if np.isnan(r.stale_bid) else float(r.stale_bid),
                                       None if np.isnan(r.stale_ask) else float(r.stale_ask), 10, fees)
        if o is None:
            continue
        won = (mk[r.ticker]["result"] == "yes") == (o.side == "YES")
        hyp.append({"ticker": r.ticker, "series": r.series, "week": r.week, "kind": o.kind, "side": o.side,
                    "price": o.price, "model_said": r.p_model if o.side == "YES" else 1 - r.p_model,
                    "won": int(won), "profit_per_contract": (1.0 if won else 0.0) - o.price - o.fee})
    hyp = pd.DataFrame(hyp)
    say("")
    say("HYPOTHETICAL (not used anywhere): if the bot had acted on the last quote seen within 24 h, at the first")
    say("no-quote check per strike per week. 'take' = paid that stale ask; 'post' = ASSUMES the posted order filled.")
    say("Shows only which way the missing quotes could bias the results.")
    if len(hyp):
        show(hyp.groupby(["series", "kind"]).agg(strikes=("won", "size"), weeks=("week", "nunique"),
                                                 model_said=("model_said", "mean"), won=("won", "mean"),
                                                 profit_per_contract=("profit_per_contract", "mean"),
                                                 total_per_contract=("profit_per_contract", "sum")), name="q4_hypothetical")
        TABLES["q4_hypothetical_detail"] = hyp
    else:
        say("  (none: the bot would not have acted on any stale quote)")

    # Errors
    say("")
    say("ERROR CHECKS (from the in-memory replay):")
    if checks is None:
        say("  The replay did not run, so error details are unavailable.")
        return
    err = checks[checks.outcome == "error"].copy()
    say(f"  Checks: {len(checks)}; errors: {len(err)}")
    if err.empty:
        return
    err["when"] = et_date(err.ts)
    closes = sorted({(m["close_time"].value // 10**9, week_key(m)) for m in mk.values()})
    cts = np.array([c[0] for c in closes])
    pos = np.searchsorted(cts, err.ts.to_numpy() - (config.SIM_SETTLE_DELAY_HOURS * 3600 + 120), side="left")
    pos = np.clip(pos, 0, len(cts) - 1)
    err["week"] = [closes[i][1] for i in pos]
    err["minutes_from_close"] = (err.ts.to_numpy() - cts[pos]) / 60
    err["step"] = np.where(err.minutes_from_close > 0, "after close (settlement step)",
                           np.where(err.minutes_from_close > -(config.NO_TRADE_FINAL_MINUTES + config.CANCEL_BUFFER_MINUTES + 1),
                                    "cutoff step", "trading hours"))
    err["eligible week"] = err.week.isin(eligible)
    err["series"] = err.week.map(series_of_week)
    err["msg"] = err.message.astype(str).str.slice(0, 110)
    show(err.groupby(["msg"]).agg(checks=("msg", "size"), weeks=("week", "nunique")).sort_values("checks", ascending=False),
         "  Error messages:", "q4_error_messages")
    show(err.groupby(["series", "step", "eligible week"]).agg(checks=("msg", "size"), weeks=("week", "nunique"),
                                                              first=("when", "min"), last=("when", "max")),
         "  When they happened:", "q4_error_when")
    say("  Weeks with errors: " + ", ".join(f"{k} ({v} checks)" for k, v in err.week.value_counts().sort_index().items()))
    canc = dec[(dec.action == "cancel") & dec.reason.astype(str).str.contains("estimate", case=False)]
    say(f"  Orders cancelled because an estimate failed (saved decisions): {len(canc)}")
    TABLES["q4_error_checks"] = err.drop(columns=["when"])


# ---------------------------------------------------------------- Q5 significance
def q5_significance(data, series_of_week, nine) -> None:
    section(5, "STATISTICAL SIGNIFICANCE: eligible weeks only, one observation per weekly settlement")
    rows = []
    names = list(REPLAYS)
    if data["weeks"]["nopause"].profit.equals(data["weeks"]["rules"].profit):
        names.remove("nopause")
        say("('no pause' is identical to 'all rules' week by week, so it is not repeated.)")
    for name in names:
        w = data["weeks"][name]
        w = w[w.status != SKIPPED].copy()
        w["series"] = w.week.map(series_of_week)
        for label, g in [("all", w)] + [(s, x) for s, x in w.groupby("series")]:
            for subset, h in [("all eligible weeks", g), ("weeks with fills", g[g.filled > 0])]:
                x = h.profit.to_numpy(dtype=float)
                b = boot(x)
                rows.append({"replay": name, "series": label, "weeks": subset, "n": len(x), "total": x.sum(),
                             "mean/week": x.mean() if len(x) else np.nan,
                             "sd/week": x.std(ddof=1) if len(x) > 1 else np.nan, "t": t_stat(x),
                             "90% low": b["lo90"], "90% high": b["hi90"], "95% low": b["lo95"], "95% high": b["hi95"],
                             "resamples <= $0": b["share_le_0"],
                             "total if 1c worse": h.profit_if_1c_worse.sum(), "total if 2c worse": h.profit_if_2c_worse.sum()})
    t = pd.DataFrame(rows)
    show(t.set_index(["replay", "series", "weeks"]), "Weekly profit (ranges resample whole weeks):", "q5_profit_stats")
    say("(The backtest's own printout averaged over all 145 weeks including 94 skipped $0 weeks; this table does not.)")

    if nine is None or not len(nine):
        return
    say("")
    say("Model vs. market accuracy (Brier score, lower = better), paired by week.")
    agg_check = nine.groupby("days_before_close").agg(strikes=("ticker", "size"), model_brier=("model_sq", "mean"),
                                                      market_brier=("market_sq", "mean")).sort_index(ascending=False)
    show(agg_check, "Pooled, as the backtest printed it (check that this matches):", "q5_brier_pooled")
    wk = nine.groupby(["series", "week"]).agg(strikes=("ticker", "size"), model=("model_sq", "mean"),
                                              market=("market_sq", "mean")).reset_index()
    wk["market_minus_model"] = wk.market - wk.model
    TABLES["q5_brier_weekly"] = wk
    rows = []
    for label, g in [("all", wk)] + [(s, x) for s, x in wk.groupby("series")]:
        x = g.market_minus_model.to_numpy()
        b = boot(x)
        better = int((x > 0).sum())
        rows.append({"series": label, "weeks": len(x), "model better weeks": better, "market better weeks": int((x < 0).sum()),
                     "mean improvement": x.mean(), "90% low": b["lo90"], "90% high": b["hi90"],
                     "95% low": b["lo95"], "95% high": b["hi95"], "resamples <= 0": b["share_le_0"], "t": t_stat(x),
                     "sign test p": sign_test_p(better, int((x != 0).sum())),
                     "skill vs market": 1 - g.model.mean() / g.market.mean()})
    show(pd.DataFrame(rows).set_index("series"),
         "Weekly paired: improvement = market Brier - model Brier (positive = model better):", "q5_brier_paired")
    rows = []
    for dbc, g in nine.groupby("days_before_close"):
        w2 = g.groupby("week").agg(model=("model_sq", "mean"), market=("market_sq", "mean"))
        x = (w2.market - w2.model).to_numpy()
        b = boot(x)
        rows.append({"days_before_close": dbc, "weeks": len(x), "model better weeks": int((x > 0).sum()),
                     "mean improvement": x.mean(), "90% low": b["lo90"], "90% high": b["hi90"],
                     "sign test p": sign_test_p(int((x > 0).sum()), int((x != 0).sum()))})
    show(pd.DataFrame(rows).set_index("days_before_close").sort_index(ascending=False), "By days before close:",
         "q5_brier_days")
    say("(Only strikes within 10 bp of the estimate that had both a bid and an ask at the 9 AM check are included.)")


# ---------------------------------------------------------------- Q6 execution
def q6_execution(data, mk, candles, series_of_week) -> None:
    section(6, "EXECUTION: maker (posted) orders by day placed; fill rates; adverse selection")
    o = data["orders"]["nopause"].copy()
    same = data["orders"]["rules"]
    if len(o) == len(same) and (o.pnl.fillna(0).to_numpy() == same.pnl.fillna(0).to_numpy()).all():
        say("Using the 'no pause' replay (its orders are identical to 'all rules', and its decisions were saved).")
    o["series"] = o.week_key.map(series_of_week)
    o["placed_et"] = et_date(o.placed_ts)
    o["day_placed"] = [(pd.Timestamp(wk).date() - t.date()).days for wk, t in zip(o.week_key, o.placed_et)]
    o["day_label"] = o.day_placed.map(lambda x: "close day" if x == 0 else f"{x} day(s) before")
    o["model_said"] = np.where(o.side == "YES", o.p_model, 1 - o.p_model)
    res = o.ticker.map(lambda t: mk[t]["result"] if t in mk else None)
    known = res.isin(["yes", "no"])
    o["side_won"] = np.where(~known, np.nan, np.where(o.side == "YES", res == "yes", res == "no").astype(float))
    o["edge_at_place"] = o.model_said - o.price - o.fee
    o["filled_flag"] = (o.status == "filled").astype(int)
    o["hours_to_fill"] = (o.filled_ts - o.placed_ts) / 3600
    o["hours_open"] = (o.closed_ts.fillna(o.filled_ts) - o.placed_ts) / 3600
    posts = o[o.kind == "post"].copy()
    TABLES["q6_orders"] = o

    def grp(g):
        f = g[g.filled_flag == 1]
        return pd.Series({
            "orders": len(g), "weeks": g.week_key.nunique(), "filled": len(f), "fill rate": g.filled_flag.mean(),
            "contracts ordered": g.contracts.sum(), "contracts filled": f.contracts.sum(),
            "median hours to fill": f.hours_to_fill.median(), "median hours open (unfilled)": g[g.filled_flag == 0].hours_open.median(),
            "model said (filled)": f.model_said.mean(), "price (filled)": f.price.mean(),
            "edge at placement (filled)": f.edge_at_place.mean(), "won (filled)": f.side_won.mean(),
            "won (NOT filled, same orders)": g[g.filled_flag == 0].side_won.mean(),
            "profit": f.pnl.sum(), "profit per contract": f.pnl.sum() / max(f.contracts.sum(), 1),
            "weeks with fills": f.week_key.nunique()})
    show(posts.groupby(["series", "day_label"]).apply(grp, include_groups=False), "Posted orders, by series and day placed:",
         "q6_posts_by_day")
    show(posts.groupby("day_label").apply(grp, include_groups=False), "All series together:", "q6_posts_by_day_all")
    say("('won (NOT filled)' is how often the same side would have won on orders that never filled. If filled orders")
    say(" win less often than unfilled ones, fills are landing on the losing side: adverse selection.)")

    say("")
    say("The bot re-prices resting orders each hour, so one 'order' above is usually one hour of resting. Grouped instead")
    say("by what the bot was trying to do (same week, strike, side and day placed):")
    it = posts.groupby(["week_key", "ticker", "side", "day_label"]).agg(
        series=("series", "first"), orders=("id", "size"), filled=("filled_flag", "max"),
        model_said=("model_said", "mean"), side_won=("side_won", "first"), profit=("pnl", "sum")).reset_index()
    show(it.groupby(["series", "day_label"]).agg(attempts=("filled", "size"), filled=("filled", "sum"),
                                                 fill_rate=("filled", "mean"), orders_per_attempt=("orders", "mean"),
                                                 model_said=("model_said", "mean"),
                                                 won_if_filled=("side_won", lambda x: x[it.loc[x.index, "filled"] == 1].mean()),
                                                 won_if_not_filled=("side_won", lambda x: x[it.loc[x.index, "filled"] == 0].mean()),
                                                 profit=("profit", "sum")),
         name="q6_attempts")
    can = posts[posts.status == "cancelled"].copy()
    can["why"] = can.status_note.astype(str).str.replace("no longer wanted: ", "", regex=False).str.slice(0, 60)
    show(pd.crosstab(can.why, can.day_label), "Why posted orders ended without a fill (count):", "q6_cancel_reasons")

    pw = posts[posts.filled_flag == 1].pivot_table(index="week_key", columns="day_label", values="pnl", aggfunc="sum").fillna(0)
    pw["series"] = pw.index.map(series_of_week)
    show(pw.sort_values(list(pw.columns[:1]), ascending=False), "Posted-order profit by week and day placed:",
         "q6_posts_week_day")

    # Mark-outs: how the market moved after each fill
    arr = {t: (c.end_ts.to_numpy(dtype=np.int64), c.yes_bid.to_numpy(dtype=float), c.yes_ask.to_numpy(dtype=float),
               c.volume.to_numpy(dtype=float)) for t, c in ((t, c.sort_values("end_ts")) for t, c in candles.items())}

    def mid_at(t, ts, close_ts):
        e, b, a, _ = arr.get(t, (np.array([], dtype=np.int64),) + (np.array([]),) * 3)
        ts = min(ts, close_ts)
        i = int(np.searchsorted(e, ts, side="right")) - 1
        while i >= 0:
            if 0 < b[i] < 1 and 0 < a[i] < 1:
                return (b[i] + a[i]) / 2 if e[i] > ts - 6 * 3600 else np.nan
            i -= 1
        return np.nan

    f = o[o.filled_flag == 1].copy()
    rows = []
    for r in f.itertuples():
        close_ts = mk[r.ticker]["close_time"].value // 10**9 if r.ticker in mk else r.filled_ts
        rec = {"id": r.id}
        for h in (0, 1, 3, 6, 24):
            m = mid_at(r.ticker, int(r.filled_ts) + h * 3600, close_ts - 60)
            v = m if r.side == "YES" else 1 - m
            rec[f"+{h}h"] = v - r.price
        m = mid_at(r.ticker, close_ts - 60, close_ts - 60)
        rec["last before close"] = (m if r.side == "YES" else 1 - m) - r.price
        rec["settlement"] = r.side_won - r.price
        e, b, a, vol = arr.get(r.ticker, (np.array([], dtype=np.int64),) + (np.array([]),) * 3)
        i = np.flatnonzero(e == int(r.filled_ts))
        rec["fill_hour_volume"] = float(vol[i[0]]) if len(i) else np.nan
        rows.append(rec)
    mo = f.merge(pd.DataFrame(rows), on="id", how="left")
    TABLES["q6_markouts"] = mo
    cols = ["+0h", "+1h", "+3h", "+6h", "+24h", "last before close", "settlement"]
    show(mo.groupby(["kind", "day_label"])[cols].mean(),
         "Mark-outs: average value of the side bought minus price paid, per contract, after the fill (market mid):",
         "q6_markouts")
    say("(Negative right after the fill and getting worse = the market moved against us once we were filled.)")

    # Model's view at the fill vs at placement (posted orders)
    dec = data["dec"]
    pm = dec[dec.p_model.notna()].drop_duplicates(["check_id", "ticker"])[["check_id", "ticker", "p_model"]]
    fills = dec[(dec.action == "fill") & dec.order_id.notna()][["order_id", "check_id", "ticker"]]
    fills = fills.merge(pm.rename(columns={"p_model": "p_at_fill"}), on=["check_id", "ticker"], how="left")
    m2 = f[f.kind == "post"].merge(fills[["order_id", "p_at_fill"]], left_on="id", right_on="order_id", how="left")
    if len(m2) and m2.p_at_fill.notna().any():
        m2["model_said_at_fill"] = np.where(m2.side == "YES", m2.p_at_fill, 1 - m2.p_at_fill)
        m2["model_change"] = m2.model_said_at_fill - m2.model_said
        show(m2.groupby("day_label").agg(fills=("id", "size"), model_said_placed=("model_said", "mean"),
                                         model_said_at_fill=("model_said_at_fill", "mean"),
                                         change=("model_change", "mean"), won=("side_won", "mean")),
             "Model's chance for our side when placed vs. at the check that recorded the fill:", "q6_model_drift")

    # Not assuming full fills: cap each fill by the volume traded in its fill hour
    say("")
    say("Fill-size sensitivity (posted fills): fills capped at a share of all contracts traded in the fill hour.")
    p = mo[mo.kind == "post"].copy()
    if len(p) and p.fill_hour_volume.notna().any():
        rows = []
        for share in (1.0, 0.5, 0.25, 0.1):
            q = np.minimum(p.contracts, np.floor(share * p.fill_hour_volume.fillna(0)))
            scale = np.where(p.contracts > 0, q / p.contracts, 0)
            for lab, g in [("all", p.assign(sc=scale, q=q))] + [(k, x) for k, x in p.assign(sc=scale, q=q).groupby("day_label")]:
                rows.append({"share of hour's volume we get": share, "placed": lab, "contracts": g.q.sum(),
                             "of full size": g.q.sum() / max(g.contracts.sum(), 1), "profit": (g.pnl * g.sc).sum()})
        show(pd.DataFrame(rows).set_index(["share of hour's volume we get", "placed"]), name="q6_fill_caps")
        say(f"Median fill-hour volume: {p.fill_hour_volume.median():.0f} contracts; our median order: {p.contracts.median():.0f}; "
            f"fills where the hour traded fewer contracts than our order: {int((p.fill_hour_volume < p.contracts).sum())} of {len(p)}.")
    else:
        say("  (no candle volume available)")

    # The extra fills the optimistic replay counted
    a, b = data["orders"]["rules"], data["orders"]["optimistic"]
    key = ["ticker", "side", "kind", "price", "placed_ts"]
    fa = a[a.status == "filled"][key + ["pnl"]]
    fb = b[b.status == "filled"][key + ["pnl", "status_note"]]
    extra = fb.merge(fa[key], on=key, how="left", indicator=True)
    extra = extra[extra._merge == "left_only"]
    lost = fa.merge(fb[key], on=key, how="left", indicator=True)
    lost = lost[lost._merge == "left_only"]
    say("")
    say(f"Optimistic vs conservative: fills only the optimistic replay counted: {len(extra)} (profit {money(extra.pnl.sum())}); "
        f"fills only the conservative replay had: {len(lost)} (profit {money(lost.pnl.sum())}).")
    say("(The two replays diverge after the first different fill, so these sets are not a pure like-for-like swap.)")


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-kalshi", action="store_true")
    ap.add_argument("--data-dir", default=None, help=argparse.SUPPRESS)   # for testing on other copies
    args = ap.parse_args()
    data_dir = Path(args.data_dir) if args.data_dir else config.DATA_DIR
    db_path = data_dir / "bot.db"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = data_dir / "research" / stamp
    out_dir.mkdir(parents=True, exist_ok=False)
    t0 = time.time()

    say(f"RESEARCH REPORT ON THE FULL BACKTEST   {datetime.now():%Y-%m-%d %H:%M}   (read-only; paper mode; nothing changed)")
    data = load_inputs(data_dir, out_dir)
    conn = open_db_readonly(db_path)
    pmms = load_series(conn, config.PMMS_SERIES)
    daily = load_series(conn, config.DAILY_MORTGAGE_SERIES)
    t10 = load_series(conn, config.TREASURY_10Y_SERIES)
    raw = [json.loads(j) for (j,) in conn.execute("SELECT json FROM kalshi_market_list")]
    parsed_all = [parse_market(m) for m in raw]
    wk_csv = set(data["weeks"]["rules"].week)
    markets = [m for m in select_for_backtest(settled_weekly_markets(raw), pmms) if week_key(m) in wk_csv]
    mk = {m["ticker"]: m for m in markets}
    cdf = pd.read_sql_query(f"SELECT ticker, {', '.join(CANDLE_COLUMNS)} FROM kalshi_candles2", conn)
    conn.close()
    cdf = cdf[cdf.ticker.isin(mk)]
    candles = {t: g[CANDLE_COLUMNS].sort_values("end_ts").reset_index(drop=True) for t, g in cdf.groupby("ticker")}
    for t in mk:
        candles.setdefault(t, pd.DataFrame(columns=CANDLE_COLUMNS))
    series_of_week = pd.Series({week_key(m): m["series"] for m in markets}).to_dict()
    pmms_by_release = {actual_release_date(d).date().isoformat(): float(v) for d, v in pmms.items()}
    eligible = set(data["weeks"]["rules"].query("status != @SKIPPED").week)
    say(f"Markets rebuilt from the saved list: {len(markets)} strikes in {len(wk_csv)} weeks "
        f"({len(eligible)} eligible). Rate data: PMMS through {pmms.index[-1].date()}.")

    client = None
    if not args.no_kalshi:
        try:
            from bot.kalshi_client import KalshiClient
            client = KalshiClient()
        except Exception as exc:
            say(f"Kalshi look-ups off ({exc}).")

    checks = None
    try:
        checks, _ = replay_for_detail(markets, candles, pmms, daily, t10, data["orders"]["nopause"], data["dec"])
    except Exception as exc:
        import traceback
        say(f"In-memory replay failed ({type(exc).__name__}: {exc}); check-level sections will be partial.")
        say(traceback.format_exc()[-1200:])

    nine = nine_am_quotes(data["dec"], mk)
    for name, fn in [("1", lambda: q1_coverage(raw, parsed_all, markets, data["weeks"]["rules"], pmms, client)),
                     ("2", lambda: q2_calibration(data, series_of_week, pmms_by_release, checks, nine, eligible)),
                     ("3", lambda: q3_concentration(data, series_of_week)),
                     ("4", lambda: q4_liquidity_errors(data, mk, candles, checks, series_of_week, eligible)),
                     ("5", lambda: q5_significance(data, series_of_week, nine)),
                     ("6", lambda: q6_execution(data, mk, candles, series_of_week))]:
        try:
            fn()
        except Exception as exc:
            import traceback
            say(f"[Section {name} stopped with an error: {type(exc).__name__}: {exc}]")
            say(traceback.format_exc()[-1500:])

    say("")
    say(f"Done in {time.time() - t0:.0f}s. Report and tables saved to {out_dir}")
    (out_dir / "report.txt").write_text("\n".join(LINES), encoding="utf-8")
    for name, df in TABLES.items():
        try:
            df.to_csv(out_dir / f"{name}.csv")
        except Exception:
            pass


if __name__ == "__main__":
    main()
