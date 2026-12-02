"""All settings in one place. Change numbers here, not inside the code."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "bot.db"

# --- Data sources (all free, from FRED) ---
PMMS_SERIES = "MORTGAGE30US"         # Freddie Mac weekly 30Y rate. This is what Kalshi settles on.
DAILY_MORTGAGE_SERIES = "OBMMIC30YF" # Optimal Blue daily 30Y conforming rate (actual rate locks)
TREASURY_10Y_SERIES = "DGS10"        # 10-year Treasury yield, daily
SERIES = [PMMS_SERIES, DAILY_MORTGAGE_SERIES, TREASURY_10Y_SERIES]

# Freddie Mac changed how PMMS is calculated on Nov 17, 2022.
# Only train on data after that so the model learns the current method.
TRAIN_START = "2022-11-17"

# --- Model / backtest ---
FIT_WINDOW_WEEKS = 52   # train on the most recent year of weeks
MIN_TRAIN_WEEKS = 26    # need at least this many weeks before making a prediction
SIGMA_FLOOR = 0.015     # never assume the model is more accurate than 1.5 basis points
MAX_DATA_STALENESS_DAYS = 7  # ignore daily data older than this
BIAS_ADJUST_WEEKS = 13  # bias fix: add the model's average miss over the last 13 weeks
MODEL_NAME = "daily index ECM"   # model the bot trades with (best in the Nov 2026 backtest)

# --- Kalshi (public market data; no login needed for this part) ---
KALSHI_BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"
KALSHI_SERIES = ["KX30YMORTW", "KXFRM"]   # weekly "30-year mortgage rate this week" markets
RUN_HOUR_ET = 9          # backtest assumes checks at 9:00 AM Eastern (daily data posts ~8 AM ET)
TAKER_FEE_RATE = 0.07    # FALLBACK taker rate, used only if Kalshi's series fee info can't be read
MAKER_FEE_RATE = 0.0175  # FALLBACK maker rate (conservative). Normally the bot reads the series' fee type
                         # from Kalshi: KX30YMORTW is "quadratic" = no maker fee (checked Nov 23, 2026).
ORDER_CONTRACTS = 10     # first-pass order size for the fee estimate; the bot re-checks with the actual size

# --- Strategy ---
MIN_EDGE_CENTS = 5       # only trade if the model's value beats our price + fee by at least this
TAKE_EDGE_CENTS = 10     # only pay the ask (instead of posting a limit order) if the edge is this big
MAX_SPREAD_CENTS = 6     # only pay the ask when the bid/ask spread is this tight or tighter
MAX_EDGE_CENTS = 20      # skip if model and market disagree by more than this; the market may know something
STRIKE_RANGE = 0.10      # only look at strikes within 10 bp of the estimate

# --- Risk rules ---
# v7 (Dec 1, 2026): $500 pretend bankroll, up to half committed per week. The $100 pilot used
# 100 / 20 / 5 / 50 / 60. Per-strike is still 1/4 of the weekly limit; per-order contracts scaled 5x.
BANKROLL = 500.00
MAX_WEEKLY_RISK = 250.00       # total dollars committed per week (fills + open orders); max weekly loss
MAX_PER_STRIKE = 62.50
MAX_CONTRACTS_PER_ORDER = 250
PAUSE_BELOW_BALANCE = 300.00   # bot stops trading if the balance falls below this
NO_TRADE_FINAL_MINUTES = 15    # every order expires this many minutes before the market closes
CANCEL_BUFFER_MINUTES = 3      # the bot wakes up this much earlier than that cutoff to cancel, as a margin
TRADE_DAYS_BEFORE_CLOSE = 3    # start trading a week's market this many days before it closes
MAX_DATA_AGE_DAYS = 4          # don't trade if the daily rate data is older than this
POST_ON_CLOSE_DAY = False      # no resting limit orders on the day the market closes (ET, from Kalshi's close time)
STOP_FILE = ROOT / "STOP"      # kill switch: if a file named STOP is in the bot folder, it cancels everything and stops

# --- Trading hours (v7) ---
TRADING_TIMEZONE = "America/Chicago"
TRADING_TIMEZONE_NAME = "Central"
TRADING_HOURS = ("08:00", "06:30")   # trade around the clock EXCEPT 6:30-8 AM Central. Every order expires
                               # at 6:30 AM (or the market's cutoff if earlier), before FRED posts the new daily
                               # rate (seen at 7:02 AM Central on Dec 1, 2026); new orders resume at 8 AM.
                               # (Dec 1, 2026 first version: (8, 20) = 8 AM-8 PM.)

# --- Safety checks (not trading thresholds) ---
MAX_ESTIMATE_JUMP = 0.50       # refuse to trade if the estimate is >50 bp from last week's print (likely a data error)
MAX_CONSECUTIVE_ERRORS = 3     # after this many failed checks in a row, cancel all open orders
ERROR_RETRY_MINUTES = 5        # after a failed check, try again this soon
MAX_QUOTE_AGE_MINUTES = 120    # backtest: ignore historical quotes older than this
DB_BACKUPS_TO_KEEP = 20

# --- Runner ---
PAPER_MODE = True              # True = pretend trades only. Live trading is not built yet.
FILL_MODEL = "conservative"    # paper fills: "conservative" = a trade must print through our price;
                               # "optimistic" = a quote moving through our price also counts
FILL_VOLUME_CAP = True         # v7: a posted order fills at most the contracts Kalshi reports traded in each
                               # hour that shows a fill (so big orders can fill in parts)
CHECK_EVERY_MINUTES = 30

# --- Backtest data-timing assumptions (when each number was public). Not verified against vintage data. ---
PMMS_RELEASE_HOUR_ET = 12      # Freddie Mac publishes at noon ET
DAILY_INDEX_LAG_HOUR_ET = 9    # Optimal Blue value for day D assumed available the next weekday by 9 AM ET
TREASURY_LAG_HOUR_ET = 18      # 10-year Treasury value for day D assumed available the next weekday by 6 PM ET
SIM_ASSUMED_DEPTH = 10         # backtest: contracts assumed available at the quoted price (history has no sizes)
SIM_SETTLE_DELAY_HOURS = 2     # backtest: market result known this long after close
# backtest: download every strike the bot could possibly pick. The bot refuses to trade if its estimate is more
# than MAX_ESTIMATE_JUMP from last week's print, and only looks STRIKE_RANGE around the estimate.
SIM_CANDLE_BAND = MAX_ESTIMATE_JUMP + STRIKE_RANGE + 0.01
