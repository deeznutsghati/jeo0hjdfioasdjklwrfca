"""Regression tests for the Dec 1 review: what the 10-year Treasury series (DGS10) does and doesn't
change, the three-failed-checks rule with FRED failures, the current post-then-cancel behavior
while failures continue, and fred_check.py's timing verdicts.

These pin the FROZEN bot's current behavior so any change shows up as a failing test. They change
nothing in the bot. Run all tests:  py -m tests.run_all
"""
from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import pandas as pd

import config
import fred_check
from bot import runner as runner_mod
from bot.estimate import current_estimate
from bot.model import MODELS, build_features
from bot.strategy import model_prob
from tests.fakes import at_et, fake_data
from tests.test_safety import count, setup

PMMS, OB, T10 = fake_data()
PM_K, OB_K, T10_K = (s[s.index <= d] for s, d in ((PMMS, "2026-11-12"), (OB, "2026-11-17"), (T10, "2026-11-17")))
FRED_TIMEOUT = "FRED DGS10: Read timed out. (read timeout=30)"


def _est(pm, ob, t10):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return current_estimate(pm, ob, t10)


@contextlib.contextmanager
def fred_result(fn):
    """Stand in for the FRED download step (bot.runner.update_all) during a test."""
    old = runner_mod.update_all
    runner_mod.update_all = fn
    try:
        yield
    finally:
        runner_mod.update_all = old


def _last_check(conn):
    return conn.execute("SELECT id, outcome, api_failures, error, estimate, sigma FROM checks "
                        "ORDER BY id DESC LIMIT 1").fetchone()


# ---------- 1. DGS10 ----------

def test_traded_model_does_not_use_dgs10():
    model = next(m for m in MODELS if m.name == config.MODEL_NAME)
    assert model.features == ["d_ob", "gap_prev"] and not model.spread, \
        "the traded model changed; the DGS10 findings of Dec 1 no longer apply"


def test_dgs10_values_do_not_change_the_estimate():
    base = _est(PM_K, OB_K, T10_K)
    rng = np.random.default_rng(0)
    for alt in (T10_K + 1.0, T10_K * 0 + 3.0, pd.Series(rng.permutation(T10_K.to_numpy()), index=T10_K.index)):
        e = _est(PM_K, OB_K, alt)
        assert (e["estimate"], e["sigma"], e["bias_fix"]) == (base["estimate"], base["sigma"], base["bias_fix"])


def test_dgs10_up_to_a_week_stale_does_not_change_the_estimate():
    base = _est(PM_K, OB_K, T10_K)
    for days in range(1, 8):
        stale = T10_K[T10_K.index <= T10_K.index[-1] - pd.Timedelta(days=days)]
        e = _est(PM_K, OB_K, stale)
        assert (e["estimate"], e["sigma"]) == (base["estimate"], base["sigma"]), days


def test_known_side_effect_a_long_dgs10_gap_drops_training_weeks():
    """Documented, not endorsed: weeks without Treasury data are left out of training, so a DGS10
    outage of about two weeks or more would quietly change the estimate. Nothing in the bot
    checks DGS10's age."""
    full = build_features(PM_K, OB_K, T10_K, 2).dropna()
    gap = build_features(PM_K, OB_K, T10_K[T10_K.index <= "2026-10-16"], 2).dropna()
    assert len(gap) < len(full)


def test_dgs10_timeout_counts_as_a_failure_but_orders_match_a_clean_check():
    """The Dec 1 situation: DGS10 times out, the bot uses saved data. Its orders are identical to
    a check where every download worked."""
    runs = {}
    for name, result in (("timeout", [FRED_TIMEOUT]), ("clean", [])):
        tmp, conn, fake, r, _ = setup()
        r.fetch_data = True
        with fred_result(lambda c, res=result: list(res)):
            outcome = r.check(at_et("2026-11-17 10:22"))
        orders = pd.read_sql_query("SELECT * FROM paper_orders ORDER BY id", conn)
        runs[name] = (outcome, orders, _last_check(conn), r.consecutive_errors,
                      r.next_wake(int(at_et("2026-11-17 10:23").timestamp())), tmp)
    (o1, ord1, c1, n1, w1, _), (o2, ord2, c2, n2, w2, _) = runs["timeout"], runs["clean"]
    assert o1 == o2 == "traded" and len(ord1) > 0
    pd.testing.assert_frame_equal(ord1, ord2)
    assert (c1[4], c1[5]) == (c2[4], c2[5])                         # same estimate and typical miss
    assert (c1[2], n1) == (1, 1) and (c2[2], n2) == (0, 0) and "FRED DGS10" in c1[3]
    assert w1 - int(at_et("2026-11-17 10:23").timestamp()) <= config.ERROR_RETRY_MINUTES * 60
    assert w2 == int(at_et("2026-11-17 10:30").timestamp())


# ---------- 2. three failed checks in a row ----------

def test_three_fred_failures_cancel_open_orders_and_a_clean_check_resets():
    tmp, conn, fake, r, _ = setup()
    r.fetch_data = True
    fail = {"on": False}
    with fred_result(lambda c: [FRED_TIMEOUT] if fail["on"] else []):
        r.check(at_et("2026-11-17 09:00"))
        n_open, n_takes = count(conn, "status='open'"), count(conn, "status='filled' AND kind='take'")
        assert n_open > 0 and r.consecutive_errors == 0
        fail["on"] = True
        for i, hm in enumerate(["09:30", "09:35"], 1):
            t = at_et(f"2026-11-17 {hm}")
            r.check(t)
            assert r.consecutive_errors == i and count(conn, "status='open'") == n_open        # orders kept
            assert r.next_wake(int(t.timestamp())) <= int(t.timestamp()) + config.ERROR_RETRY_MINUTES * 60
        r.check(at_et("2026-11-17 09:40"))                                                  # third in a row
        cid = _last_check(conn)[0]
        assert r.consecutive_errors == 3 and count(conn, "status='open'") == 0
        rule = conn.execute("SELECT COUNT(*) FROM decisions WHERE check_id = ? AND action = 'cancel' "
                            "AND reason = '3 checks in a row had failed calls'", (cid,)).fetchone()[0]
        assert rule == n_open
        assert count(conn, "status='filled' AND kind='take'") == n_takes                 # fills aren't undone
        fail["on"] = False
        t = at_et("2026-11-17 09:50")
        r.check(t)
        assert r.consecutive_errors == 0 and count(conn, "status='open'") > 0             # recovered, trading again
        assert r.next_wake(int(t.timestamp())) == int(at_et("2026-11-17 10:00").timestamp())


def test_while_failures_continue_posts_are_placed_then_cancelled_in_the_same_check():
    """Documents current (frozen) behavior, found Dec 1: once the rule has fired, each retry still
    runs the whole check, so new limit orders are posted and then cancelled when the check ends.
    They can never fill (no paper profit or loss). A purchase at the ask in such a check stays
    filled. Matters only for a future real-money version."""
    tmp, conn, fake, r, _ = setup()
    r.fetch_data = True
    with fred_result(lambda c: [FRED_TIMEOUT]):
        r.check(at_et("2026-11-17 09:00"))
        for hm in ("09:05", "09:10"):
            r.check(at_et(f"2026-11-17 {hm}"))
        assert r.consecutive_errors == 3 and count(conn, "status='open'") == 0

        # 4th failed check: a strike with no position gets a cheap, tight ask (a purchase the bot wants)
        cid0, _, _, _, est, sigma = _last_check(conn)
        held = {t for (t,) in conn.execute("SELECT DISTINCT ticker FROM paper_orders")}
        near = sorted(t for t in fake.books if abs(float(t.split("-T")[1]) - est) <= config.STRIKE_RANGE)
        target = next(t for t in near if t not in held)
        p = model_prob(float(target.split("-T")[1]), "greater", est, sigma)
        ask = round(p - 0.13, 2)
        assert 0.05 < ask < 0.95
        fake.set_book(target, ask - 0.02, ask)
        t4 = at_et("2026-11-17 09:15")
        r.check(t4)
    cid = _last_check(conn)[0]
    assert r.consecutive_errors == 4
    posts = pd.read_sql_query("SELECT * FROM paper_orders WHERE check_id = ? AND kind = 'post'", conn, params=(cid,))
    assert len(posts) > 0
    assert (posts.status == "cancelled").all() and (posts.closed_ts == posts.placed_ts).all()
    assert posts.filled_ts.isna().all() and posts.pnl.isna().all()
    assert (posts.status_note == "4 checks in a row had failed calls").all()
    take = pd.read_sql_query("SELECT * FROM paper_orders WHERE check_id = ? AND kind = 'take'", conn, params=(cid,))
    assert target in set(take.ticker) and (take.status == "filled").all()
    assert count(conn, "status='open'") == 0


# ---------- 3. fred_check.py timing verdicts ----------

def test_fred_check_separates_proven_ok_unclear_and_mismatch():
    tmp, conn, fake, r, _ = setup(daily_thru="2026-11-13")     # Monday's daily rate not saved yet
    old = "2026-11-01T00:00:00+00:00"
    conn.execute("UPDATE observations SET first_seen = ?, last_seen = ?", (old, old))
    conn.commit()
    r.fetch_data = True
    plan = {}

    def download(c):
        """Saves what `plan` says, stamped `delay` seconds after the check started; reports failures."""
        fails = []
        for s, (fail, rows) in plan.items():
            for d, v, delay in rows:
                stamp = (plan_clock["t"] + pd.Timedelta(seconds=delay)).isoformat(timespec="seconds")
                c.execute("INSERT OR IGNORE INTO observations VALUES (?, ?, ?, ?, ?)", (s, d, v, stamp, stamp))
            if fail:
                fails.append(f"FRED {s}: Read timed out. (read timeout=30)")
        c.commit()
        return fails
    plan_clock = {}

    def run(hm, p):
        plan.clear()
        plan.update(p)
        plan_clock["t"] = at_et(f"2026-11-17 {hm}").tz_convert("UTC")
        r.check(at_et(f"2026-11-17 {hm}"))

    ob, dgs = config.DAILY_MORTGAGE_SERIES, config.TREASURY_10Y_SERIES
    with fred_result(download):
        # 10:00 this check downloads Monday's daily rate (saved 4s in) and DGS10 times out
        run("10:00", {ob: (False, [("2026-11-16", float(OB.loc["2026-11-16"]), 4)]), dgs: (True, [])})
        # 10:05 retry: nothing new
        run("10:05", {})
        # 10:30: nothing new; then another script saves DGS10 2 minutes later (not used by this check)
        run("10:30", {dgs: (False, [("2026-11-16", float(T10.loc["2026-11-16"]), 120)])})
        # 11:00: the daily-rate download FAILS, yet a value appears 20s in (another script):
        #        the check used it, but it can't be credited to this check's own download
        run("11:00", {ob: (True, [("2026-11-17", float(OB.loc["2026-11-17"]), 20)])})
    # later: FRED corrects Monday's value (logged in revisions); earlier checks must still rebuild
    conn.execute("UPDATE observations SET value = value + 0.05, last_seen = '2026-11-20T00:00:00+00:00' "
                 "WHERE series_id = ? AND obs_date = '2026-11-16'", (ob,))
    conn.commit()
    db = tmp.name + "/t.db"
    with contextlib.redirect_stdout(io.StringIO()) as out:
        rows = fred_check.main(["2026-11-17", db])["rows"]
    res = [x["result"].split(":")[0] for x in rows]
    assert res == ["OK", "PROVEN", "PROVEN", "UNCLEAR"], [x["result"] for x in rows]
    assert rows[0]["FRED failed"] == dgs and "+4s" in rows[0]["saved during check"]
    assert "+120s" in rows[2]["saved during check"]          # seen, but strict rebuild already proves it
    assert all(x["newest DGS10 changes it"] == "no" for x in rows)
    assert "Limits:" in out.getvalue()

    # a check whose record doesn't match the data: MISMATCH, never PROVEN or OK
    conn.execute("UPDATE checks SET estimate = estimate + 0.001 WHERE id = (SELECT MIN(id) FROM checks "
                 "WHERE ts = ?)", (int(at_et("2026-11-17 10:05").timestamp()),))
    conn.commit()
    with contextlib.redirect_stdout(io.StringIO()):
        rows = fred_check.main(["2026-11-17", db])["rows"]
    assert rows[1]["result"].startswith("MISMATCH")


def test_fred_check_is_read_only():
    import inspect
    src = inspect.getsource(fred_check)
    assert "mode=ro" in src
    for bad in ("INSERT", "UPDATE ", "DELETE", "DROP", ".commit("):
        assert bad not in src, bad
