"""Most tests check the rules with the $100 pilot settings (v6) they were written for, so they
keep meaning the same thing. They are pinned here, before any test module loads. Tests of the v7
settings ($500 bankroll, trading hours, volume-capped fills) turn those on explicitly, and
tests/test_v7.py checks that config.py itself ships the v7 values."""
import config

PILOT = dict(BANKROLL=100.00, MAX_WEEKLY_RISK=20.00, MAX_PER_STRIKE=5.00, MAX_CONTRACTS_PER_ORDER=50,
             PAUSE_BELOW_BALANCE=60.00, TRADING_HOURS=None, FILL_VOLUME_CAP=False)
for _k, _v in PILOT.items():
    setattr(config, _k, _v)
