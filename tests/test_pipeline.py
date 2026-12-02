"""Model and data checks on fake data where we know the right answer.
Run all tests:  py -m tests.run_all"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from bot import data_layer
from bot.backtest import calibration, run_all, summarize
from bot.model import actual_release_date, next_release_after, prob_above, survey_window, window_average
from tests.fakes import fake_data


def test_calendar():
    assert actual_release_date("2026-11-26") == pd.Timestamp("2026-11-25")  # Thanksgiving -> Wed
    assert actual_release_date("2026-12-03") == pd.Timestamp("2026-12-03")
    assert survey_window("2026-12-03") == (pd.Timestamp("2026-11-26"), pd.Timestamp("2026-12-02"))
    assert survey_window("2026-11-26") == (pd.Timestamp("2026-11-19"), pd.Timestamp("2026-11-24"))
    assert next_release_after("2026-11-19") == pd.Timestamp("2026-11-25")
    assert next_release_after("2026-11-25") == pd.Timestamp("2026-12-03")


def test_window_average_fills_unknown_days():
    s = pd.Series([7.0, 7.2], index=pd.to_datetime(["2026-11-27", "2026-11-30"]))
    # window Thu 11/26 - Wed 12/02 (bdays 26,27,30,1,2); know thru Mon 11/30 -> [7.0, 7.2, 7.2, 7.2]
    # 11/26 holiday has no data, so it's skipped
    avg = window_average(s, "2026-11-26", "2026-12-02", "2026-11-30")
    assert abs(avg - np.mean([7.0, 7.2, 7.2, 7.2])) < 1e-9


def test_prob_above():
    assert abs(prob_above(7.295, 7.30, 0.05) - 0.5) < 1e-9
    assert prob_above(7.20, 7.30, 0.05) > 0.95
    assert prob_above(7.40, 7.30, 0.05) < 0.05


def test_backtest_finds_signal():
    pmms, ob, t10 = fake_data()
    results = run_all(pmms, ob, t10)
    for label, preds in results.items():
        table = summarize(preds)
        naive = table.loc["naive (last week)", "RMSE (bp)"]
        best = table["RMSE (bp)"].min()
        print(f"{label}: naive {naive:.1f} bp, best {best:.1f} bp ({table['RMSE (bp)'].idxmin()})")
        assert best < naive * 0.7, "daily-index models should clearly beat naive on fake data"
    thu = results["Thu run (data thru Wed)"]
    brier, _ = calibration(thu[thu.model == "daily index + gap"])
    print(f"Thu-run Brier (daily index + gap): {brier:.3f}")
    assert brier < 0.12


def test_data_layer_roundtrip_and_revisions():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        conn = data_layer.connect(Path(tmp) / "t.db")
        csv = "observation_date,MORTGAGE30US\n2026-11-19,6.10\n2026-11-12,.\n"
        data_layer.save_observations(conn, "MORTGAGE30US", data_layer.parse_fred_csv(csv))
        s = data_layer.load_series(conn, "MORTGAGE30US")
        assert len(s) == 1 and s.iloc[0] == 6.10
        csv2 = "DATE,MORTGAGE30US\n2026-11-19,6.12\n2026-11-12,6.05\n"   # old FRED header style
        data_layer.save_observations(conn, "MORTGAGE30US", data_layer.parse_fred_csv(csv2))
        revs = conn.execute("SELECT old_value, new_value FROM revisions").fetchall()
        assert revs == [(6.10, 6.12)], revs   # NULL -> value is not counted as a revision
        conn.close()


def test_fee():
    from bot.strategy import maker_fee, taker_fee
    assert abs(taker_fee(0.50) - 0.018) < 1e-9   # 0.07*10*0.25 = 0.175 -> $0.18 / 10 contracts
    assert taker_fee(0.99) == 0.001               # 0.00693 -> $0.01 / 10
    assert maker_fee(0.50) == 0.005               # 0.0175*10*0.25 = 0.044 -> $0.05 / 10


def test_fee_uses_actual_order_size():
    from bot.strategy import order_fee_total
    assert order_fee_total(0.50, 1, "take") == 0.02      # 0.0175 -> rounded up to 2 cents
    assert order_fee_total(0.50, 10, "take") == 0.18     # 0.175 -> 18 cents
    assert order_fee_total(0.50, 10, "post") == 0.05     # maker rate 0.0175 -> 0.04375 -> 5 cents
    assert order_fee_total(0.50, 0, "take") == 0.0


def test_window_average_fast_equals_original():
    from bot.model import _window_average_original
    pmms, ob, t10 = fake_data()
    ob2 = ob.copy()
    ob2.iloc[100:105] = np.nan
    ob2 = ob2.drop(ob2.index[200:230])
    rng = np.random.default_rng(0)
    for s in (ob, ob2, t10):
        for _ in range(1500):
            d = s.index[rng.integers(5, len(s) - 5)]
            d = d + pd.Timedelta(days=(3 - d.weekday()) % 7)
            st, en = survey_window(d)
            cut = en - pd.Timedelta(days=int(rng.integers(0, 12)))
            a, b = window_average(s, st, en, cut), _window_average_original(s, st, en, cut)
            assert (np.isnan(a) and np.isnan(b)) or a == b, (d, cut, a, b)


def test_bias_fix_choice_is_point_in_time():
    """Each week's on/off choice must equal what the live rule decides from EARLIER weeks only."""
    from bot.backtest import use_bias_fix
    from bot.model import MODELS
    import config
    pmms, ob, t10 = fake_data()
    m = [x for x in MODELS if x.name == config.MODEL_NAME]
    w = run_all(pmms, ob, t10, m)["Wed run (data thru Tue)"]
    for i in range(len(w)):
        assert bool(w.fix_pit.iloc[i]) == use_bias_fix(w.iloc[:i])


def test_missing_value_never_erases_saved_value():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        conn = data_layer.connect(Path(tmp) / "t.db")
        data_layer.save_observations(conn, "X", data_layer.parse_fred_csv("observation_date,X\n2026-11-19,6.10\n"))
        data_layer.save_observations(conn, "X", data_layer.parse_fred_csv("observation_date,X\n2026-11-19,.\n"))
        assert data_layer.load_series(conn, "X").iloc[0] == 6.10
        conn.close()


def test_strategy_rules():
    from bot.strategy import decide, posted_order_fills
    assert decide(0.50, 0.48, 0.52) is None                       # no edge
    assert decide(0.95, 0.40, 0.45) is None                       # disagrees by > 20c: skip
    o = decide(0.70, 0.52, 0.55)                                  # 15c edge at ask, tight spread: take
    assert o.side == "YES" and o.kind == "take" and o.price == 0.55
    o = decide(0.62, 0.45, 0.60)                                  # wide spread: post at bid + 1c
    assert o.side == "YES" and o.kind == "post" and o.price == 0.46
    o = decide(0.40, 0.42, 0.58)                                  # NO side: NO bid = 0.42 -> post NO at 0.43
    assert o.side == "NO" and o.kind == "post" and o.price == 0.43
    o = decide(0.56, 0.48, 0.60)                                  # max price 0.50: joins/beats the 0.48 bid
    assert o.kind == "post" and 0.48 <= o.price <= 0.50 and 0.56 - o.price - o.fee >= 0.05 - 1e-9
    assert decide(0.55, 0.50, 0.60) is None                       # both sides would sit below the best bid: skip
    # conservative (default): only a TRADE strictly through our price counts
    assert not posted_order_fills("YES", 0.46, 0.45, None, None, None)          # quote moved, no trade
    assert posted_order_fills("YES", 0.46, None, None, 0.45, None)              # trade below our bid
    assert not posted_order_fills("YES", 0.46, None, None, 0.46, None)          # trade AT our price: not counted
    assert posted_order_fills("NO", 0.43, None, None, None, 0.58)               # YES traded above 0.57
    assert not posted_order_fills("NO", 0.43, None, 0.58, None, None)           # only the quote moved
    # optimistic: a quote moving through our price also counts
    assert posted_order_fills("YES", 0.46, 0.45, None, None, None, "optimistic")
    assert posted_order_fills("NO", 0.43, None, 0.58, None, None, "optimistic")
    assert not posted_order_fills("YES", 0.46, 0.46, None, None, None, "optimistic")   # touch only


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
