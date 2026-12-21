"""Settings for the gas paper bot (KXAAAGASW, Kalshi's weekly US gas price market).
Separate from config.py, which belongs to the mortgage bot. Change numbers here, not in the code.

Paper trading only: this bot has no order-sending code at all.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "gas.db"
STOP_FILE = ROOT / "STOP_GAS"          # emergency stop for the gas bot only (STOP still only stops the mortgage bot)
PAPER_MODE = True

# --- Data ---
KALSHI_BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"
SERIES = "KXAAAGASW"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
WHOLESALE_SERIES = ["DGASNYH", "DGASUSGULF"]   # NY Harbor + Gulf Coast gasoline spot, averaged
FRED_RETRY_WAITS = (5, 15)                     # seconds to wait before each retry when FRED refuses a download
RETAIL_SERIES = "GASREGW"                      # EIA weekly US regular retail (Monday)
AAA_URL = "https://gasprices.aaa.com/"
AAA_FETCH_AFTER = "02:30"   # AAA updates the national average about 3 AM Eastern (2 AM Central)
AAA_MIN, AAA_MAX = 1.50, 8.00   # refuse to record a "price" outside this range (parsing error)

# --- Model (same as the Dec 4, 2026 backtest) ---
HISTORY_START = "2000-01-01"
SD_WEEKS = 104                 # spread of the forecast = model misses over the last 2 years
AAA_EIA_OFFSET = 0.015         # AAA Monday runs ~1.5 cents above EIA Monday (144 weeks, 2023-26); fallback only

# --- Trading rule (as backtested: taker at the ask, 10-cent edge before fees, no 20-cent skip rule) ---
EDGE = 0.10
MIN_PRICE, MAX_PRICE = 0.01, 0.99
# Trading window, counted back from the settlement Monday, in Central time:
TRADE_START = (5, "14:00")      # Wednesday 2 PM (just after FRED's Wednesday update)
TRADE_END = (2, "00:00")        # Saturday 12:00 AM = end of Friday; no weekend trading
ONE_BUY_PER_STRIKE = True       # at most one buy per strike per week

# --- Money (pretend) ---
BANKROLL = 5000.00
STAKE_PER_STRIKE = 250.00       # dollars spent on one buy (price x contracts), before fees
# No weekly cap and no stop-loss (Cooper, Dec 6, 2026): it trades until the money runs out.
# Realism: a buy takes at most the contracts Kalshi shows offered at that price.
TAKER_FEE_RATE = 0.07           # Kalshi quadratic fee: ceil(0.07 x C x P x (1-P)) per order

# --- Schedule ---
TIMEZONE = "America/Chicago"
TIMEZONE_NAME = "Central"
