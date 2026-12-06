# Kalshi Mortgage Bot

Estimates Freddie Mac's weekly 30-year rate, the number Kalshi settles on, and paper trades
Kalshi's weekly "30-year mortgage rate this week" markets.
**Paper mode only:** no real money, no API key, and no order ever leaves your computer. Live trading is not built.

## Running on GitHub (v7, Dec 2026) — your computer can stay off

The bot runs on GitHub's servers: one check every 30 minutes, around the clock from Monday 10 AM to
Thursday 8:30 PM Central, except a pause from 6:30 to 8 AM: every order is cancelled at 6:30 AM,
before FRED posts the new daily mortgage rate (about 7 AM Central), and trading resumes at 8 AM.
Pretend money only: $500 bankroll, up to $250 committed per week, pauses below $300.

| What | How (on github.com, in the kalshi-mortgage-bot repository) |
|---|---|
| See each check | **Actions** tab → **Paper bot** → click a run → the summary shows the estimate, orders and balance. |
| Run a check now | **Actions** → **Paper bot** → **Run workflow** → **Run workflow**. Tick "force" outside the schedule. |
| Emergency stop | **Code** tab → **Add file** → **Create new file** → name it `STOP` → **Commit changes**. Delete that file to resume. |
| Resume after a halt | **Actions** → **Paper bot** → **Run workflow** → tick **resume** → **Run workflow** (only after reviewing why). |
| Get the database | **Code** tab → switch branch to **data** → click `bot.db` → download. Daily copies are kept 30 days under each 8 AM run's **Artifacts**. |
| Stop it completely | **Actions** → **Paper bot** → **...** → **Disable workflow**. |

## Gas paper bot (Dec 2026) — separate from the mortgage bot

Paper-trades Kalshi's weekly US gas price market (KXAAAGASW) and logs AAA's daily national average.
$5,000 pretend money, $250 per buy, no stop. Buys only Wednesday 2 PM to Friday night Central.
Its Dec 4, 2026 backtest lost to the market, so expect losses; it runs to collect live results and data.

| What | How (on github.com) |
|---|---|
| See each check | **Actions** → **Gas paper bot** → click a run → the summary shows the forecast, buys and balance. |
| Run a check now | **Actions** → **Gas paper bot** → **Run workflow** → **Run workflow**. |
| Emergency stop | **Code** → **Add file** → **Create new file** → name it `STOP_GAS` → **Commit changes**. Delete it to resume. |
| Get the database | **Code** → switch branch to **gas-data** → click `gas.db` → download. |
| Stop it completely | **Actions** → **Gas paper bot** → **...** → **Disable workflow**. |

## Everyday use (old way: on your own computer)

| What | How |
|---|---|
| Start paper trading | Double-click **start_bot.bat**. Leave the window open. |
| Stop it | Close that window. Safe at any time. |
| Emergency stop (kill switch) | PowerShell: `New-Item STOP` inside the bot folder (undo: `Remove-Item STOP`) |
| See results | PowerShell in the bot folder: `py paper_report.py` (also saves Excel files to `data\exports`) |

Keep the laptop plugged in with sleep set to **Never**.

## Commands (PowerShell, inside your kalshi-mortgage-bot folder)

| Command | What it does |
|---|---|
| `py -m tests.run_all` | Runs all automated tests on fake data. Should end with "0 failed". |
| `py run_backtest.py` | Forecast accuracy vs. past Freddie Mac numbers. |
| `py run_trading_backtest.py --no-update --weeks 8` | Quick benchmark: the 8 most recent weeks, all 4 replays, with timing. Run this first. |
| `py run_trading_backtest.py --no-update` | Full week-by-week trading replay on Kalshi's price history, using the bot's own code and limits. Runs 4 versions (conservative and optimistic fills, with and without the pause, plus a pay-the-ask baseline). Each week prints as it finishes. Saved price history is reused. Add `--offline` to use only saved data. |
| `py nowcast.py` | This week's estimate and strike probabilities. |

## Safeguards

- **15-minute cutoff:** every order expires 15 minutes before the market's close (Kalshi's actual close time). The bot wakes up 3 minutes before each cutoff to cancel, regardless of the 30-minute schedule. Fills after the cutoff never count.
- **Crashes, restarts, sleep:** on startup and at the start of every check, the bot closes any order past its cutoff, using only the local database. After the laptop wakes up, it checks right away.
- **Outages:** any failed call to Kalshi or FRED marks the check as failed, even if the rest worked. A failed check retries in 5 minutes. After 3 failed checks in a row, it cancels all open orders. If one strike's order book can't be read, it also cancels the order on that strike right away.
- **Bad data:** it won't trade if data is stale, the estimate jumps more than 50 bp from last week, an order book is crossed or out of range, or Kalshi's close date doesn't match the release date.
- **Limits:** $20 per release week (fills + open orders, across all events), $5 per strike, 50 contracts per order, and a pause below $60. Limits are re-checked after every check; any breach cancels everything and halts trading until restart.
- **No duplicates:** only one copy of the bot can run (lock file). The database allows only one open order per strike. Every order has a unique ID.
- **No limit orders on close day:** taking the ask is still allowed if the edge is 10¢+.
- **Backups:** each start copies `data\bot.db` to `data\backups\` (keeps the newest 20).
- **Fills (paper):** `FILL_MODEL = "conservative"` in config.py: a resting order counts as filled only if a real trade printed through its price. `"optimistic"` also counts quote moves.
- **Fees:** read from Kalshi's series info (KX30YMORTW: no maker fee; taker 0.07 x C x P x (1-P)). Every order is re-checked with the fee for its actual size. If Kalshi can't be reached, a conservative fallback is used.
- **Logging:** every check, the full order book for every strike looked at, and every decision (place, keep, cancel, fill, skip, expire) with its reason are saved.

## Strategy (unchanged)

Strikes within 10 bp of the estimate. Skip if model and market disagree by more than 20¢. Pay the ask only with
10¢+ edge and a spread of 6¢ or less. Otherwise post 1¢ above the best bid (never below it), keeping 5¢ of edge
after estimated fees. Trade only in the 3 days before close.

## What's tested, assumed, and unknown

See CHANGES.md.
