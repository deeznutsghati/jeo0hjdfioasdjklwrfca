"""Strategy: given the model's probability and the market's best bid/ask on one strike,
decide what order (if any) to place. Used by both the backtest and the live/paper bot.

Rules:
  1. If the model and the market disagree by more than MAX_EDGE_CENTS, skip.
     (Big disagreements didn't pay in the backtest; the market may know something.)
  2. Pay the ask right away only if the edge is big (TAKE_EDGE_CENTS) and the spread is tight.
  3. Otherwise post a limit order 1 cent better than the current best bid (or join the best
     bid), but never at a price that leaves less than MIN_EDGE_CENTS after fees.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import config
from bot.model import prob_above


@dataclass
class Order:
    side: str     # "YES" or "NO"
    price: float  # dollars per contract for that side
    kind: str     # "take" = trade now at the ask; "post" = rest a limit order
    edge: float   # model value - price - fee, per contract
    fee: float    # estimated fee per contract


# ---------- fees ----------
# Kalshi fee schedule (effective July 7, 2026):
#   taker fee = round up(M x 0.07   x C x P x (1-P))
#   maker fee = round up(M x 0.0175 x C x P x (1-P)), only for series with maker fees (default: none)
# The series' fee_type and fee_multiplier (M) come from Kalshi's API (GET /series/{ticker}).
# We round up to the whole cent per order. Kalshi rounds to a hundredth of a cent, so ours is a
# little higher (conservative).

@dataclass(frozen=True)
class FeeSchedule:
    taker_rate: float
    maker_rate: float
    source: str

    def total(self, price: float, contracts: int, kind: str) -> float:
        """Fee in dollars for one order of `contracts` at `price`."""
        if contracts <= 0:
            return 0.0
        rate = self.taker_rate if kind == "take" else self.maker_rate
        return math.ceil(rate * contracts * price * (1 - price) * 100 - 1e-9) / 100

    def per_contract(self, price: float, contracts: int, kind: str) -> float:
        return self.total(price, contracts, kind) / contracts if contracts > 0 else 0.0


FALLBACK_FEES = FeeSchedule(config.TAKER_FEE_RATE, config.MAKER_FEE_RATE,
                            "fallback: taker 0.07, maker 0.0175 (Kalshi fee type unknown)")


def fees_from_series(info: dict | None) -> FeeSchedule:
    """Fee schedule from Kalshi's series info. Unknown or unusual fee types use the
    conservative fallback (which charges a maker fee)."""
    info = info or {}
    ft, m = info.get("fee_type"), info.get("fee_multiplier")
    try:
        m = float(m)
    except (TypeError, ValueError):
        return FALLBACK_FEES
    if ft == "quadratic":
        return FeeSchedule(0.07 * m, 0.0, f"Kalshi: quadratic, multiplier {m:g}, no maker fee")
    if ft == "quadratic_with_maker_fees":
        return FeeSchedule(0.07 * m, 0.0175 * m, f"Kalshi: quadratic with maker fees, multiplier {m:g}")
    if ft == "quadratic_with_combo_maker_fees":
        return FeeSchedule(0.07 * m, 0.035 * m, f"Kalshi: quadratic with combo maker fees, multiplier {m:g}")
    return FeeSchedule(FALLBACK_FEES.taker_rate, FALLBACK_FEES.maker_rate,
                       f"fallback: Kalshi fee type '{ft}' not modeled")


def fee_per_contract(price: float, rate: float = config.TAKER_FEE_RATE,
                     contracts: int = config.ORDER_CONTRACTS) -> float:
    """rate x contracts x price x (1 - price), rounded up to the cent per order, per contract."""
    fee = math.ceil(rate * contracts * price * (1 - price) * 100 - 1e-9) / 100
    return fee / contracts


def taker_fee(price: float, contracts: int = config.ORDER_CONTRACTS, fees: FeeSchedule = FALLBACK_FEES) -> float:
    return fees.per_contract(price, contracts, "take")


def maker_fee(price: float, contracts: int = config.ORDER_CONTRACTS, fees: FeeSchedule = FALLBACK_FEES) -> float:
    return fees.per_contract(price, contracts, "post")


def order_fee_total(price: float, contracts: int, kind: str, fees: FeeSchedule = FALLBACK_FEES) -> float:
    """Fee in dollars for a whole order (taker rate for 'take', maker rate for 'post')."""
    return fees.total(price, contracts, kind)


def model_prob(strike: float, strike_type: str, est: float, sigma: float) -> float:
    """Chance the market settles YES."""
    if strike_type == "greater_or_equal":       # "at least X"
        return prob_above(strike - 0.01, est, sigma)
    return prob_above(strike, est, sigma)       # "above X"


def settles_yes(actual: float, strike: float, strike_type: str) -> bool:
    if strike_type == "greater_or_equal":
        return actual - strike > -0.005
    return actual - strike > 0.005


# ---------- the decision ----------

def _valid(x) -> bool:
    return x is not None and 0 < x < 1


def _post_price(fair: float, best_bid, best_ask, contracts: int = config.ORDER_CONTRACTS,
                fees: FeeSchedule = FALLBACK_FEES):
    """Price for a resting buy order on one side, or None if no price leaves enough edge
    (fees counted for an order of `contracts`)."""
    min_edge = config.MIN_EDGE_CENTS / 100
    if _valid(best_bid):
        target = best_bid + 0.01
    elif _valid(best_ask):
        target = best_ask - 0.01
    else:
        return None
    if _valid(best_ask):
        target = min(target, best_ask - 0.01)        # never cross the spread with a posted order
    price = math.floor(min(target, fair - min_edge) * 100 + 1e-9) / 100
    while price >= 0.01 and fair - price - maker_fee(price, contracts, fees) < min_edge - 1e-9:
        price = round(price - 0.01, 2)
    if price < 0.01:
        return None
    # Never rest below the best bid: those orders only fill when the market moves against us.
    if _valid(best_bid) and price < best_bid - 1e-9:
        return None
    return round(price, 2)


def decide_with_reason(p: float, bid, ask, contracts: int = config.ORDER_CONTRACTS,
                       fees: FeeSchedule = FALLBACK_FEES) -> tuple[Order | None, str]:
    """Same rules as before; also says why when it returns no order (for the decision log).
    Fees are counted for an order of `contracts` using the fee schedule `fees`; the runner
    re-checks with the actual order size before placing anything."""
    has_bid, has_ask = _valid(bid), _valid(ask)
    if not (has_bid or has_ask):
        return None, "no usable quotes"
    ref = (bid + ask) / 2 if (has_bid and has_ask) else (bid if has_bid else ask)
    if abs(p - ref) > config.MAX_EDGE_CENTS / 100:
        return None, f"model and market disagree by more than {config.MAX_EDGE_CENTS}c"

    # 1) Take now: only with a big edge and a tight spread.
    if has_bid and has_ask and ask - bid <= config.MAX_SPREAD_CENTS / 100 + 1e-9:
        take_edge = config.TAKE_EDGE_CENTS / 100
        f_yes = taker_fee(ask, contracts, fees)
        e_yes = p - ask - f_yes
        no_price = round(1 - bid, 4)
        f_no = taker_fee(no_price, contracts, fees)
        e_no = (1 - p) - no_price - f_no
        if e_yes >= take_edge and e_yes >= e_no:
            return Order("YES", ask, "take", e_yes, f_yes), "take: edge at the ask"
        if e_no >= take_edge:
            return Order("NO", no_price, "take", e_no, f_no), "take: edge at the ask"

    # 2) Post a limit order on whichever side has the bigger edge.
    options = []
    yes_px = _post_price(p, bid if has_bid else None, ask if has_ask else None, contracts, fees)
    if yes_px is not None:
        f = maker_fee(yes_px, contracts, fees)
        options.append(Order("YES", yes_px, "post", p - yes_px - f, f))
    no_bid = round(1 - ask, 4) if has_ask else None
    no_ask = round(1 - bid, 4) if has_bid else None
    no_px = _post_price(1 - p, no_bid, no_ask, contracts, fees)
    if no_px is not None:
        f = maker_fee(no_px, contracts, fees)
        options.append(Order("NO", no_px, "post", (1 - p) - no_px - f, f))
    if not options:
        return None, f"no price at or above the best bid leaves {config.MIN_EDGE_CENTS}c of edge"
    return max(options, key=lambda o: o.edge), "post: edge at or above the best bid"


def decide(p: float, bid, ask) -> Order | None:
    """p = model's chance of YES; bid/ask = best YES bid/ask in dollars (None if that side is empty)."""
    return decide_with_reason(p, bid, ask)[0]


def posted_order_fills(order_side: str, price: float, yes_ask_low, yes_bid_high, trade_low, trade_high,
                       model: str = "conservative") -> bool:
    """Would a resting order have filled during a period?

    conservative: only if a completed TRADE printed strictly through our price.
    optimistic:   also if the best QUOTE moved strictly through our price (no trade needed).
    Neither knows our place in line or how many contracts traded, so both assume a full fill."""
    return fill_evidence(order_side, price, yes_ask_low, yes_bid_high, trade_low, trade_high, model) is not None


def fill_evidence(order_side: str, price: float, yes_ask_low, yes_bid_high, trade_low, trade_high,
                  model: str = "conservative") -> str | None:
    """'trade' or 'quote' if the period shows a fill under `model`, else None."""
    def lt(a, b):
        return a is not None and not (isinstance(a, float) and math.isnan(a)) and a < b - 1e-9

    def gt(a, b):
        return a is not None and not (isinstance(a, float) and math.isnan(a)) and a > b + 1e-9

    if order_side == "YES":     # we bid `price` for YES: someone sold YES below it
        if lt(trade_low, price):
            return "trade"
        if model == "optimistic" and lt(yes_ask_low, price):
            return "quote"
        return None
    yes_equiv = 1 - price       # buying NO at q == selling YES at 1 - q: someone bought YES above it
    if gt(trade_high, yes_equiv):
        return "trade"
    if model == "optimistic" and gt(yes_bid_high, yes_equiv):
        return "quote"
    return None
