# Changes: gas bot keeps working when FRED refuses a download (Dec 21, 2026)

Gas bot only. The model, edge, money and trading window are unchanged; so is the mortgage bot.
FRED refused the gas bot's download (HTTP 403) on two checks on Fri Dec 18, so those checks couldn't trade.

1. A refused download is retried after 5 and then 15 seconds (gas_config.FRED_RETRY_WAITS).
2. Every good download is saved in gas.db (new table fred_cache, one copy per series). If the retries fail, the check
   uses that copy, only if it already holds this week's inputs. An older copy is never traded on.
3. The check's message says when a saved copy was used. Tests: three new ones in tests/test_gas.py.

# Changes: gas paper bot + AAA logger (Dec 6, 2026)

A second, separate paper bot for Kalshi's weekly US gas price market (KXAAAGASW). Paper mode only:
it has no order-sending code. The mortgage bot's code, settings, model, thresholds, rules, workflow,
database and "data" branch are not changed (the only shared file edited is tests/run_all.py, to add
tests/test_gas.py).

1. Files: gas_config.py (settings), gas/ (model, AAA reader, database, check), gas_check.py (one check),
   ci/restore_gas_db.sh + ci/save_gas_db.sh, .github/workflows/gas-bot.yml, tests/test_gas.py.
2. Model: identical to the Dec 4, 2026 backtest (same numbers on real FRED data for 5 test weeks).
   Uses FRED wholesale gas through the Tuesday before settlement only. That backtest LOST to the market;
   Cooper chose to paper-trade it anyway (Dec 6, 2026) to see live results.
3. Rule as backtested: buy at the ask (taker fee) when the model's edge is over 10 cents before fees;
   one buy per strike per week; only from Wednesday 2 PM to the end of Friday, Central.
4. Money: $5,000 pretend bankroll, $250 per buy, no weekly cap and no stop-loss: it trades until the
   money runs out. A buy takes at most the contracts Kalshi shows offered at that price.
5. Logger: every run saves every strike's bid/ask/size; once a day after 2:30 AM Central it records AAA's
   national average from gasprices.aaa.com (and the page's "yesterday" value, to fill a missed day).
   The AAA reader could not be tried against AAA's real page before release; the first GitHub run is the test.
6. GitHub: gas-bot.yml runs every 30 minutes, every day (:22 and :52). Database: data/gas.db on its own
   "gas-data" branch. Emergency stop: a file named STOP_GAS (the mortgage bot's STOP doesn't affect it).

# Changes: v7 — $500 pretend bankroll, trading hours, runs on GitHub (Dec 1, 2026)

Paper mode only. The prediction model and the edge/spread thresholds are unchanged.

1. Money (config.py): $500 bankroll, up to $250 committed per week, $62.50 per strike (still 1/4 of
   the weekly limit), 250 contracts per order, pause below $300. The $100 pilot used 100/20/5/50/60.
2. Trading hours: new orders only 8 AM-8 PM Central (config.TRADING_HOURS). Every order also expires
   at 8 PM Central, or at the market's own cutoff if that's earlier, so nothing rests overnight.
   Fills after an order's expiry never count. Settlement still runs outside hours.
3. Fills capped at traded volume (config.FILL_VOLUME_CAP): an hour that shows a trade through a
   posted order's price fills at most the contracts Kalshi reports traded that hour. Big orders can
   fill in parts; each part is its own filled row (parent_id). Price, fees and committed money are
   conserved exactly. Still optimistic: our place in line isn't known, and the hour's volume includes
   trades at other prices.
4. Scheduled runs: scheduled_check.py does one check and exits. Because each run is a new process,
   it first restores the failed-checks-in-a-row count and any halt from the database. A halt now
   stays until resumed (scheduled_check.py --resume, or the workflow's resume box).
5. GitHub: .github/workflows/paper-bot.yml runs every 30 minutes, 8 AM-8 PM Central, Mon-Thu.
   The database is kept on the "data" branch (one commit, replaced each run; never saved if it's
   damaged or has fewer checks than it started with). A daily copy is kept 30 days.
7. Same day, later: trading around the clock instead of 8 AM-8 PM (config.TRADING_HOURS =
   ("08:00", "06:30")). Every order expires at 6:30 AM Central, before FRED posts the new daily rate
   (seen at 7:02 AM Central on Dec 1), and no new orders are placed until 8 AM. GitHub runs every 30
   minutes from Monday 10 AM to Thursday 8:30 PM Central, skipping 7-8 AM.
6. Not changed: the backtest still simulates checks around the clock with no volume cap (history
   has no volume data), so its results are the same as before. Older tests run with the $100 pilot
   settings pinned in tests/__init__.py; tests/test_v7.py covers the new settings.

# Changes: backtest speed (Nov 24, 2026)

Same model, thresholds and rules; paper mode only. The backtest gives exactly the same decisions,
fills, fees and P&L as before (proved below). It's just much faster.

## Why it was slow (profiled)
- 97% of the time was the estimate. Each estimate rebuilt features for every Freddie Mac week since
  1971 (about 2,900), then threw away everything before Nov 2022.
- When the model couldn't estimate yet (before mid-2023), every hourly check repeated that full
  calculation just to fail again. Failures weren't cached, so each early week cost about 60-70 seconds
  per replay while producing nothing.

## What changed
1. Features are built only for weeks from TRAIN_START on, the only rows ever used. Identical output.
   This also speeds up the live bot and nowcast.
2. Backtest estimates are cached per data snapshot (failures too) and shared by all 4 replays.
3. Finished feature rows are reused. A row is only reused once every daily value it reads (through its
   cutoff) was already public at that moment, so there's no lookahead. Rows that could still change are
   recomputed.
4. The walk-forward resumes from the first week whose features changed, with the same running
   errors, sigma and bias.
5. A week is skipped only if the model couldn't produce a valid estimate at ANY of its check times.
   In those weeks the bot couldn't trade, so skipping changes nothing (tested).
6. Historical order books and candles use binary search on arrays instead of filtering tables. Same
   values, including the 4-decimal rounding.
7. Each week's result prints as soon as it finishes; each replay's summary prints right after the replay.
8. `--weeks N` (quick benchmark with timing), `--from DATE`, and `--offline` (saved data only).
9. Saved Kalshi price history is reused (it always was; the script now says how many are reused), and
   the market list is saved too.

## Proof it's identical
- 8 scenarios on a realistic-size synthetic dataset (Freddie Mac since 1971, 936 markets in 234 weeks),
  old engine vs. new, compared row by row: every decision, order, fill, fee and P&L, plus every check in
  replayed weeks. They covered all 4 replay types, the weeks where the model becomes eligible, a holiday
  week, and 8 recent weeks. All IDENTICAL.
- The checks the new engine skips were all failed estimates in the old engine (no trading possible).
- A permanent test (tests/golden) compares the new engine with reference output saved from the old
  engine on a 10-week dataset, in 3 replay types.
- The cached estimator equals the original estimate at 60 random moments (identical results, or the
  same failure).

## Measured speed (on Claude's test computer; your laptop ran the test suite about 3-4x slower)
- Old vs. new, same 8 recent weeks, one replay: 75.9 s -> 3.1 s.
- Old vs. new, 10 weeks where the model becomes eligible, one replay: about 605 s -> 1 s.
- `--weeks 8`, all 4 replays: 5.1 s.
- Full synthetic history, 234 weeks x 4 replays: 114 s.
These are on synthetic data at the real data's size, not your actual Kalshi history.

## Tests
66 passing: the 59 from before plus 7 speed and equivalence tests.

---

# Changes: review fixes (Nov 23, 2026)

Paper mode only. The regression, the probability formula, and every trading threshold are unchanged.
With the old fee assumptions and a 10-contract order, the decision code gives field-by-field identical
results to the previous version (checked on 20,000 random cases).

## 1. Fill evidence: trades vs. quotes
- `FILL_MODEL` in config.py, default `"conservative"`: a resting order counts as filled only if a completed
  TRADE printed strictly through its price. `"optimistic"`: a quote moving through the price also counts.
- The rule that "the live book crossed our price at a check" now counts as a fill only in optimistic mode.
  In conservative mode it's logged as a note.
- Every fill records its evidence ("a trade printed through our price" or "the quote moved...").
- The backtest now runs both: conservative and optimistic, side by side.

## 2. Backtest coverage
- The backtest downloads every strike within 61 bp of the prior week's print. That's the bot's 50 bp
  estimate limit plus its 10 bp strike range, so it covers every strike the bot could legally pick.
  (Before: 30 bp, which could miss some.)
- New coverage report: how many strike-checks had prices, how many weren't downloaded (should be 0),
  and how many had no quote in the last 2 hours.
- New settlement check: Kalshi's recorded result vs. Freddie Mac's published rate for every past market.

## 3. Fees
- The bot reads the series' fee type from Kalshi. KX30YMORTW is "quadratic" with multiplier 1, which means
  no maker fee (Kalshi fee schedule effective July 7, 2026: maker fees apply only to listed series; this series
  isn't listed). Taker fee = 0.07 x C x P x (1-P), rounded up per order.
- If Kalshi's series info can't be read, the bot uses the conservative fallback (0.07 taker, 0.0175 maker)
  and counts the failure.
- After sizing an order, the decision is re-checked with the fee for THAT number of contracts. If the
  edge no longer clears the threshold, the bot changes or skips the order.

## 4. Error handling
- Every call to Kalshi (market list, order books, fill checks, settlement, series info) and every FRED
  download goes through one place. ANY failure marks that check as failed, even if the rest worked.
- 3 failed checks in a row cancel all open orders. One clean check resets the count. Each check
  records how many calls failed and why.

## 5. Windows test cleanup
Test temp folders no longer print long PermissionError messages on Windows.

## Tests
59 automated tests, all passing: the 44 from before plus 15 for these fixes.
- Conservative vs. optimistic fills, in the paper bot and the backtest.
- The crossed-book rule in each mode.
- Download band covers the extreme estimate; the coverage report catches missing history.
- Fee type parsing; order-size re-check (a take that clears 10c at 10 contracts but not at 1).
- Placed orders use the series fee type; fallback on failure.
- One failing strike for 3 checks cancels everything; a clean check resets; fill-check, settlement,
  market-list, and FRED failures all count.

---

# Changes: safety fixes and week-by-week backtest (Nov 22, 2026)

Paper mode only. The model, the probability formula, and every trading threshold are unchanged.
New rule: no limit orders on the day the market closes. Speed changes were checked to give identical results.

## 1. Cancellation before close
- Every order stores `expires_ts` = Kalshi close time - 15 min. Fills after that time never count.
- The loop wakes up 3 minutes before every known cutoff, not just on the 30-minute schedule.
- Startup and every check first close overdue orders, using only the local database. Before closing,
  it looks for fills that happened before the cutoff. If Kalshi can't be reached, it closes the order anyway
  and says so in the note.
- Sleep: the loop sleeps in 1-minute steps, so after the laptop wakes it checks immediately.
- Errors: retry in 5 minutes; after 3 failed checks in a row, cancel all open orders.

## 2. Logging
New tables: `checks` (one row per check), `book_snapshots` (full depth for every strike looked at),
and `decisions` (every place, keep, cancel, fill, skip, or expire, with its reason, model probability,
bid/ask, edge, and fee estimate). Orders now store the actual fee for their size, a unique ID, their cutoff,
and their release week. Kalshi's series fee type is recorded at each check. `paper_report.py` exports
everything to `data\exports\*.csv`.

## 3. Release-day limit orders off
"Close day" = the ET date of Kalshi's actual close time, so holiday weeks follow Kalshi's schedule.
The bot also refuses to trade a week if Kalshi's close date doesn't match its own release date.

## 4. Lookahead fixes
- Bias fix: chosen each week from earlier weeks only, in the forecast backtest and in the trading backtest.
  The old report chose it using all weeks.
- Trading backtest: rate data is filtered by when it was public (see "Assumed" below). Quotes must be from
  the last 2 hours (was 24). Markets show results only after settlement, and candles only after the hour
  has ended.
- Strike selection for the backtest uses the prior week's published rate, not the model's Wednesday estimate.

## 5. Safety checks
Weekly cap counted per release week across all events. Limits re-checked after every check; a breach halts
trading. Single-instance lock. Database rule allowing one open order per strike. Fees on the actual order size.
Sanity checks for stale data, estimate jumps, crossed or out-of-range books, and missing data. A FRED blank no
longer erases a saved value.

## 6. Backups
Your previous version's files are in the folder you copied before updating. The database is backed up
automatically to `data\backups\` at every start.

## 7. Week-by-week trading backtest (`run_trading_backtest.py`)
It replays Kalshi's hourly price history through the same `Runner` class the paper bot uses, so positions,
limits, balance, pause, cutoff, close-day rule, and fees all match. It runs three replays:
1. All rules, including the pause.
2. No pause (to measure the edge over every week).
3. Pay-the-ask-only baseline.

The report shows weekly profit, a 90% bootstrap range (resampling whole weeks), first vs. second half,
1-3¢ worse execution, results by order type and day, model vs. market odds, and filled-trade calibration
(an adverse-selection check).

## Tested (automated, fake data)
44 tests, all passing:
- Cutoff and wake timing; restart after crash (offline); fills before vs. after cutoff; sleep/wake.
- Outages and error escalation; one bad book; crossed books; stale data; estimate jump; missing data;
  calendar mismatch.
- Close-day rule, including Thanksgiving week.
- Risk caps under random books, shared weekly cap, invariant halt, pause, kill switch.
- Duplicate protection on restart; database uniqueness; single-instance lock (Mac/Linux path).
- Logging completeness; upgrading an old database; backups.
- Point-in-time data timing; the historical exchange hides the future; backtest accounting and rules.
- No lookahead: data after moment X was changed and every decision before X stayed identical.
- The fast window average equals the original on 9,000 random cases.
- The bias-fix choice equals the live rule applied to earlier weeks only.

## Assumed (cannot be checked from history)
- When data became public: Optimal Blue next business day by 9 AM ET, Treasury by 6 PM ET, PMMS at noon ET.
- FRED values are today's values, not first prints. Kalshi settles on the first print. Past settlement checks
  matched Freddie's numbers for every row, but daily-index revisions are unknown.
- Posted orders fill only if a later full hour traded strictly through our price. Queue position and size
  are unknown.
- Takes fill at the quoted price for up to 10 contracts (history has no sizes).
- Fees use 0.07 (taker) and 0.0175 (maker). The bot now logs Kalshi's real fee type for the series.
- The backtest checks hourly; the paper bot checks every 30 minutes.

## Not verified yet
- The Windows path of the single-instance lock (first real start on Windows tests it).
- Real fills, queue position, partial fills, and actual fees: these need real orders.
- Live trading: not built. Exchange-side expirations, post-only orders, and fill tracking come with that step.
