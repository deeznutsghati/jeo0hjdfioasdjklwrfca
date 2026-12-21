"""Tests for the gas paper bot (gas/, gas_check.py, ci/*gas_db.sh). Fake data only, no network."""
from __future__ import annotations

import math
import os
import sqlite3
import subprocess
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import requests

import gas_config as C
import gas_check
from gas import aaa, model as M
from gas.runner import GasRunner, event_ticker_for, fee, settle_day, window
from gas.store import balance, connect, save_fred

ROOT = Path(__file__).resolve().parent.parent
T = pd.Timestamp("2026-12-07")                    # a settlement Monday
EVENT = "KXAAAGASW-26DEC07"
PREV = "KXAAAGASW-26NOV30"


def central(s):
    return pd.Timestamp(s).tz_localize("America/Chicago").tz_convert("UTC")


# ---------- fake data ----------
def fake_fred(through="2026-12-01", trend=0.0):
    """Wholesale and retail since 2000 with a known weekly relationship and noise."""
    rng = np.random.default_rng(1)
    days = pd.bdate_range("1999-06-01", through)
    w = pd.Series(2.0 + np.cumsum(rng.normal(0, 0.02, len(days))) + trend, index=days)
    mondays = pd.date_range("1999-06-07", through, freq="W-MON")
    r = pd.Series(index=mondays, dtype=float)
    r.iloc[0] = 3.0
    for i in range(1, len(mondays)):
        tue = mondays[i] - pd.Timedelta(days=6)
        d1 = M._asof(w, tue) - M._asof(w, tue - pd.Timedelta(days=7))
        r.iloc[i] = r.iloc[i - 1] + 0.3 * d1 + rng.normal(0, 0.01)
    series = {"DGASNYH": w, "DGASUSGULF": w + 0.10, "GASREGW": r}
    return lambda sid: series[sid]


def market(strike, bid, ask, bid_size=500, ask_size=500, result="", status="active", value=""):
    return {"ticker": f"{EVENT}-{strike:.4f}", "event_ticker": EVENT, "floor_strike": strike, "status": status,
            "close_time": "2026-12-07T04:59:00Z", "yes_bid_dollars": f"{bid:.4f}", "yes_ask_dollars": f"{ask:.4f}",
            "yes_bid_size_fp": f"{bid_size:.2f}", "yes_ask_size_fp": f"{ask_size:.2f}", "result": result,
            "last_price_dollars": "0.5000", "volume_fp": "1000.00", "expiration_value": value}


class FakeClient:
    def __init__(self, markets, prev_value="3.5000", events=(EVENT,)):
        self.markets = {m["ticker"]: m for m in markets}
        self.prev_value = prev_value
        self.events = list(events)
        self.calls = []

    def _get(self, path, params=None):
        self.calls.append((path, dict(params or {})))
        if path == "/events":
            return {"events": [{"event_ticker": e} for e in self.events]}
        if path == "/markets" and params.get("event_ticker") == EVENT:
            return {"markets": list(self.markets.values())}
        if path == "/markets" and params.get("event_ticker") == PREV and self.prev_value is not None:
            return {"markets": [{"ticker": PREV + "-3.5000", "expiration_value": self.prev_value, "result": "no"}]}
        return {"markets": []}

    def markets_by_tickers(self, tickers):
        return [self.markets[t] for t in tickers if t in self.markets]


AAA_HTML = """<html><body><script>var x = "$9.999";</script>
<div><p>Today's AAA National Average</p><p class="numb">$3.412</p><p>Price as of 12/9/26</p></div>
<table class="table-mob"><thead><tr><th></th><th>Regular</th><th>Mid-Grade</th><th>Premium</th><th>Diesel</th></tr></thead>
<tbody><tr><td>Current Avg.</td><td>$3.412</td><td>$3.901</td><td>$4.255</td><td>$3.811</td></tr>
<tr><td>Yesterday Avg.</td><td>$3.420</td><td>$3.909</td><td>$4.262</td><td>$3.815</td></tr>
<tr><td>Week Ago Avg.</td><td>$3.490</td><td>$3.95</td><td>$4.30</td><td>$3.84</td></tr></tbody></table></body></html>"""


def fake_aaa(price=3.412, as_of="2026-12-09", yesterday=3.420):
    calls = []

    def fn():
        calls.append(1)
        return {"regular": price, "yesterday": yesterday, "week_ago": None, "as_of": as_of}, 1000
    fn.calls = calls
    return fn


def runner(conn, client, fred=None, aaa_fn=None, stop=None):
    return GasRunner(conn, client, fred_fn=fred or fake_fred(), aaa_fn=aaa_fn or fake_aaa(),
                     stop_file=stop or Path(tempfile.mkdtemp()) / "STOP_GAS")


def db():
    return connect(Path(tempfile.mkdtemp()) / "gas.db")


# ---------- model ----------
def test_gas_model_learns_a_known_relationship_and_uses_only_data_through_tuesday():
    fred = fake_fred(through="2026-12-04")
    w = M.wholesale_from(fred("DGASNYH"), fred("DGASUSGULF"))
    r = fred("GASREGW")
    hist = M.build_history(w, r)
    beta, sd = M.fit(hist, T)
    assert abs(beta[1] - 0.3) < 0.05, beta          # dw1 coefficient recovered
    assert 0.005 < sd < 0.02, sd
    f = M.forecast(w, r, T)
    assert f["wholesale_through"] == "2026-12-01"     # Tuesday T-6, though data runs to Dec 4
    w_later = w.copy()
    w_later.loc[pd.Timestamp("2026-12-02"):] += 1.0     # a huge move after Tuesday must not change the forecast
    assert math.isclose(M.forecast(w_later, r, T)["mu"], f["mu"])


def test_gas_model_waits_for_fred_wednesday_update():
    fred = fake_fred(through="2026-11-27")             # FRED hasn't posted Tuesday Dec 1 yet
    w = M.wholesale_from(fred("DGASNYH"), fred("DGASUSGULF"))
    try:
        M.forecast(w, fred("GASREGW"), T)
        raise AssertionError("should wait for FRED")
    except LookupError as exc:
        assert "waiting" in str(exc)


def test_gas_prob_above_and_fee():
    assert math.isclose(M.prob_above(3.50, 3.50, 0.0, 0.05), 0.5)
    assert M.prob_above(3.40, 3.50, 0.0, 0.05) > 0.97
    assert M.prob_above(3.60, 3.50, 0.0, 0.05) < 0.03
    assert fee(0.50, 100) == 1.75                    # 0.07 x 100 x 0.5 x 0.5
    assert fee(0.20, 1) == 0.02                      # 0.0112 rounds up to 2 cents


# ---------- AAA reader ----------
def test_gas_aaa_parser_reads_the_table_and_date():
    d = aaa.parse(AAA_HTML)
    assert d == {"regular": 3.412, "yesterday": 3.420, "week_ago": 3.490, "as_of": "2026-12-09"}


def test_gas_aaa_parser_refuses_bad_pages():
    for bad in ["<html>Sorry, access denied</html>",
                AAA_HTML.replace('class="numb">$3.412', 'class="numb">$3.512'),    # page disagrees with itself
                AAA_HTML.replace("$3.412", "$9.412")]:                                # out of range
        try:
            aaa.parse(bad)
            raise AssertionError("should refuse: " + bad[:60])
        except ValueError:
            pass
    only_table = AAA_HTML.replace("National Average", "Average")
    assert aaa.parse(only_table)["regular"] == 3.412


# ---------- trading ----------
def test_gas_buys_at_the_ask_only_with_10c_edge_capped_by_size_and_once_per_strike():
    fred = fake_fred()
    f = M.forecast(M.wholesale_from(fred("DGASNYH"), fred("DGASUSGULF")), fred("GASREGW"), T)
    mid = round(3.50 + f["mu"], 4)                       # model's centre: last Monday's AAA (3.50) + change
    mk = [market(3.30, 0.80, 0.82),                      # model ~100% yes: buy YES at 82c (edge >10c)
          market(3.70, 0.30, 0.33, bid_size=40),         # model ~0% yes: buy NO at 70c, only 40 offered
          market(mid, 0.45, 0.55),                       # model 50%: no edge
          market(3.20, 0.98, 0.995)]                     # ask above 99c: never bought
    conn, cl = db(), FakeClient(mk)
    now = central("2026-12-02 15:00")                    # Wednesday 3 PM, inside the window
    assert runner(conn, cl).check(now) == "ok", conn.execute("SELECT message FROM checks").fetchone()[0]
    pos = {r["ticker"]: dict(r) for r in conn.execute("SELECT * FROM positions")}
    assert set(pos) == {mk[0]["ticker"], mk[1]["ticker"]}, pos.keys()
    y, n = pos[mk[0]["ticker"]], pos[mk[1]["ticker"]]
    assert (y["side"], y["price"], y["contracts"]) == ("yes", 0.82, int(250 // 0.82))
    assert (n["side"], n["price"], n["contracts"]) == ("no", 0.70, 40)
    assert y["fee"] == fee(0.82, y["contracts"])
    spent = y["price"] * y["contracts"] + y["fee"] + n["price"] * n["contracts"] + n["fee"]
    assert math.isclose(balance(conn, C.BANKROLL), round(C.BANKROLL - spent, 2))
    f = conn.execute("SELECT anchor, anchor_source FROM forecasts").fetchone()
    assert (f[0], f[1]) == (3.5, "kalshi settlement")
    runner(conn, cl).check(now + pd.Timedelta(minutes=30))             # second check: no repeat buys
    assert conn.execute("SELECT COUNT(*) FROM positions").fetchone()[0] == 2
    assert conn.execute("SELECT COUNT(DISTINCT ts) FROM market_snapshots").fetchone()[0] == 2


def test_gas_trades_only_inside_the_window():
    start, end = window(T)
    assert start == pd.Timestamp("2026-12-02 14:00", tz="America/Chicago")
    assert end == pd.Timestamp("2026-12-05 00:00", tz="America/Chicago")
    for when in ["2026-12-02 13:30", "2026-12-05 09:00", "2026-12-06 18:00", "2026-11-30 10:00"]:
        conn, cl = db(), FakeClient([market(3.30, 0.80, 0.82)])
        runner(conn, cl).check(central(when))
        assert conn.execute("SELECT COUNT(*) FROM positions").fetchone()[0] == 0, when
        assert conn.execute("SELECT COUNT(*) FROM market_snapshots").fetchone()[0] == 1, when  # logger still runs
    conn, cl = db(), FakeClient([market(3.30, 0.80, 0.82)])
    runner(conn, cl).check(central("2026-12-04 23:52"))                 # Friday night: still trades
    assert conn.execute("SELECT COUNT(*) FROM positions").fetchone()[0] == 1


def test_gas_settles_and_pays_winners_only():
    mk = [market(3.30, 0.80, 0.82), market(3.70, 0.30, 0.33)]
    conn, cl = db(), FakeClient(mk)
    runner(conn, cl).check(central("2026-12-02 15:00"))
    cl.markets[mk[0]["ticker"]]["result"] = "yes"          # YES bought at 82c wins
    cl.markets[mk[1]["ticker"]]["result"] = "yes"          # NO bought at 70c loses
    runner(conn, cl).check(central("2026-12-07 09:00"))
    rows = {r["ticker"]: dict(r) for r in conn.execute("SELECT * FROM positions")}
    y, n = rows[mk[0]["ticker"]], rows[mk[1]["ticker"]]
    assert y["status"] == n["status"] == "settled"
    assert y["payout"] == y["contracts"] and n["payout"] == 0
    expect = C.BANKROLL + y["contracts"] * (1 - 0.82) - y["fee"] - n["contracts"] * 0.70 - n["fee"]
    assert math.isclose(balance(conn, C.BANKROLL), round(expect, 2))


def test_gas_stop_file_and_empty_bankroll_block_buys():
    stop = Path(tempfile.mkdtemp()) / "STOP_GAS"
    stop.write_text("")
    conn, cl = db(), FakeClient([market(3.30, 0.80, 0.82)])
    runner(conn, cl, stop=stop).check(central("2026-12-02 15:00"))
    assert conn.execute("SELECT COUNT(*) FROM positions").fetchone()[0] == 0
    conn, cl = db(), FakeClient([market(3.30, 0.80, 0.82), market(3.29, 0.80, 0.82)])
    conn.execute("INSERT INTO positions (ts, event, ticker, strike, side, price, contracts, fee, p_model) "
                 "VALUES ('x', 'OLD', 'OLD-1', 1, 'yes', 0.5, 9900, 50, 0.5)")   # spends 5,000 of 5,000
    conn.commit()
    runner(conn, cl).check(central("2026-12-02 15:00"))
    assert conn.execute("SELECT COUNT(*) FROM positions").fetchone()[0] == 1
    assert balance(conn, C.BANKROLL) == 0.0


def test_gas_spends_only_what_is_left():
    conn, cl = db(), FakeClient([market(3.30, 0.80, 0.82)])
    conn.execute("INSERT INTO positions (ts, event, ticker, strike, side, price, contracts, fee, p_model) "
                 "VALUES ('x', 'OLD', 'OLD-1', 1, 'yes', 0.5, 9800, 0, 0.5)")    # $100 left
    conn.commit()
    runner(conn, cl).check(central("2026-12-02 15:00"))
    n = conn.execute("SELECT contracts FROM positions WHERE event = ?", (EVENT,)).fetchone()[0]
    assert 120 * 0.82 + fee(0.82, 120) <= 100 < 121 * 0.82 + fee(0.82, 121)
    assert n == 120 and balance(conn, C.BANKROLL) >= 0             # the most that fits in the $100 left


def test_gas_no_trade_when_fred_is_late_or_close_date_is_wrong():
    conn, cl = db(), FakeClient([market(3.30, 0.80, 0.82)])
    assert runner(conn, cl, fred=fake_fred(through="2026-11-27")).check(central("2026-12-02 15:00")) == "failed"
    assert conn.execute("SELECT COUNT(*) FROM positions").fetchone()[0] == 0
    assert "waiting" in conn.execute("SELECT message FROM checks").fetchone()[0]
    bad = market(3.30, 0.80, 0.82)
    bad["close_time"] = "2026-12-14T04:59:00Z"
    conn, cl = db(), FakeClient([bad])
    assert runner(conn, cl).check(central("2026-12-02 15:00")) == "failed"
    assert conn.execute("SELECT COUNT(*) FROM positions").fetchone()[0] == 0


def refusing(fred, *bad):
    def fn(sid):
        if sid in bad:
            raise requests.HTTPError("403 Client Error: Forbidden")
        return fred(sid)
    return fn


ALL_FRED = ("DGASNYH", "DGASUSGULF", "GASREGW")


def test_gas_uses_saved_fred_copy_when_refused_with_identical_forecast_and_buys():
    def run(second_fred):
        conn = db()
        far, near = market(3.30, 0.98, 0.99), market(3.30, 0.80, 0.82)     # nothing to buy, then something
        runner(conn, FakeClient([far])).check(central("2026-12-02 15:00"))
        out = runner(conn, FakeClient([near]), fred=second_fred).check(central("2026-12-02 15:30"))
        f = conn.execute("SELECT anchor, mu, sd, wholesale_through, dw1, dw2, margin, dr1 FROM forecasts ORDER BY ts DESC").fetchone()
        p = conn.execute("SELECT ticker, side, price, contracts, p_model FROM positions").fetchall()
        return out, tuple(f), [tuple(x) for x in p], conn.execute("SELECT message FROM checks ORDER BY id DESC").fetchone()[0]
    good, one, every = run(fake_fred()), run(refusing(fake_fred(), "DGASNYH")), run(refusing(fake_fred(), *ALL_FRED))
    assert good[2] and good[:3] == one[:3] == every[:3]
    assert "used the copy saved" not in good[3] and one[3].count("used the copy saved") == 1
    assert every[3].count("used the copy saved") == 3


def test_gas_old_or_missing_fred_copy_is_never_traded_on():
    conn, cl = db(), FakeClient([market(3.30, 0.80, 0.82)])
    assert runner(conn, cl, fred=refusing(fake_fred(), "DGASNYH")).check(central("2026-12-02 15:00")) == "failed"   # no copy yet
    for sid in ALL_FRED:                                                    # copies from before this week's data
        save_fred(conn, sid, fake_fred(through="2026-11-27")(sid), "2026-11-28 00:00")
    for bad in (*[(s,) for s in ALL_FRED], ALL_FRED):
        assert runner(conn, cl, fred=refusing(fake_fred(), *bad)).check(central("2026-12-02 15:30")) == "failed", bad
        for sid in ALL_FRED:
            save_fred(conn, sid, fake_fred(through="2026-11-27")(sid), "2026-11-28 00:00")
    assert conn.execute("SELECT COUNT(*) FROM positions").fetchone()[0] == 0


def test_gas_fred_download_retries_then_gives_up():
    class R:
        def __init__(self, code):
            self.code, self.text = code, "DATE,X\n2026-12-01,2.5\n"

        def raise_for_status(self):
            if self.code != 200:
                raise requests.HTTPError(f"{self.code} Client Error")
    for codes, ok in (([200], True), ([403, 200], True), ([403, 403, 200], True), ([403, 403, 403], False)):
        left, waits = list(codes), []
        with mock.patch.object(M.requests, "get", lambda *a, **k: R(left.pop(0))):
            try:
                assert M.fetch_fred("X", sleep=waits.append).iloc[0] == 2.5 and ok
            except requests.HTTPError:
                assert not ok
        assert left == [] and waits == list(C.FRED_RETRY_WAITS)[:len(codes) - 1]


def test_gas_anchor_falls_back_to_aaa_log_then_eia():
    conn, cl = db(), FakeClient([market(3.30, 0.80, 0.82)], prev_value=None)
    conn.execute("INSERT INTO aaa_daily VALUES ('2026-11-30', 3.555, NULL, NULL, 'current', 'x')")
    r = runner(conn, cl)
    assert r.anchor(T) == (3.555, "aaa log")
    conn.execute("DELETE FROM aaa_daily")
    v, src = r.anchor(T)
    assert src == "eia + offset" and math.isclose(v, fake_fred()("GASREGW")[T - pd.Timedelta(days=7)] + 0.015)


def test_gas_aaa_logged_once_a_day_after_230am_and_failure_does_not_stop_trading():
    conn, cl = db(), FakeClient([market(3.30, 0.80, 0.82)])
    fn = fake_aaa(as_of="2026-12-02")
    runner(conn, cl, aaa_fn=fn).check(central("2026-12-02 01:00"))      # too early
    assert fn.calls == []
    runner(conn, cl, aaa_fn=fn).check(central("2026-12-02 15:00"))
    runner(conn, cl, aaa_fn=fn).check(central("2026-12-02 15:30"))
    assert len(fn.calls) == 1
    rows = conn.execute("SELECT as_of, regular, source FROM aaa_daily ORDER BY as_of").fetchall()
    assert [tuple(r) for r in rows] == [("2026-12-01", 3.42, "yesterday"), ("2026-12-02", 3.412, "current")]

    def broken():
        raise ValueError("AAA returned HTTP 403")
    conn, cl = db(), FakeClient([market(3.30, 0.80, 0.82)])
    assert runner(conn, cl, aaa_fn=broken).check(central("2026-12-02 15:00")) == "failed"
    assert conn.execute("SELECT COUNT(*) FROM positions").fetchone()[0] == 1   # trading still happened
    assert "403" in conn.execute("SELECT message FROM checks").fetchone()[0]


def test_gas_check_entry_point_and_paper_only():
    path = Path(tempfile.mkdtemp()) / "gas.db"
    out = gas_check.main(["--db", str(path)], now=central("2026-12-02 15:00"),
                         client=FakeClient([market(3.30, 0.80, 0.82)]), fred_fn=fake_fred(), aaa_fn=fake_aaa(),
                         stop_file=Path(tempfile.mkdtemp()) / "STOP_GAS")
    assert out == "ok"
    src = "".join(p.read_text() for p in [ROOT / "gas_check.py", *(ROOT / "gas").glob("*.py")])
    for banned in ("requests.post", ".post(", "portfolio", "/orders", "api_key", "private_key"):
        assert banned not in src, banned                   # no way to send an order
    assert settle_day(EVENT) == T and event_ticker_for(T - pd.Timedelta(days=7)) == PREV


def test_gas_db_save_and_restore_use_their_own_branch():
    tmp = Path(tempfile.mkdtemp())
    remote = tmp / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    work = tmp / "work"
    (work / "data").mkdir(parents=True)
    conn = connect(work / "data" / "gas.db")
    conn.execute("INSERT INTO checks (ts, outcome) VALUES ('t', 'ok')")
    conn.commit()
    conn.close()
    env = dict(os.environ, GITHUB_OUTPUT=str(tmp / "out"))
    subprocess.run(["bash", str(ROOT / "ci/save_gas_db.sh"), str(remote), "0"], cwd=work, check=True, env=env)
    heads = subprocess.run(["git", "ls-remote", "--heads", str(remote)], capture_output=True, text=True).stdout
    assert "refs/heads/gas-data" in heads and "refs/heads/data" not in heads
    r = subprocess.run(["bash", str(ROOT / "ci/save_gas_db.sh"), str(remote), "5"], cwd=work, env=env,
                       capture_output=True, text=True)
    assert r.returncode != 0 and "fewer" not in r.stdout and "Not saving" in (r.stdout + r.stderr)
    (work / "data" / "gas.db").unlink()
    subprocess.run(["git", "init", "-q"], cwd=work, check=True)
    subprocess.run(["git", "remote", "add", "origin", str(remote)], cwd=work, check=True)
    subprocess.run(["bash", str(ROOT / "ci/restore_gas_db.sh"), "origin"], cwd=work, check=True, env=env)
    assert sqlite3.connect(work / "data" / "gas.db").execute("SELECT COUNT(*) FROM checks").fetchone()[0] == 1
    assert "checks_before=1" in (tmp / "out").read_text()
