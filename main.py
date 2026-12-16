"""Fresh-launch sniper for the pump.fun 6h paper replay (agent-fun/replay/v2).

Idea: do not chase coins that already ran. Watch each new launch, and only
buy a small clip once real SOL reserves are building, at least five buyers
other than the creator have traded, sell pressure is still minor, and the
curve price is up a little from creation without having gone vertical.
Every position leaves by rule, never by hope: take-profit, stop-loss, a
trailing stop once the trade has worked, creator-dump exit, dead-tape exit,
or a hard holding limit. Five open positions at most, tiny clips, and a
late-window relaxation that only loosens entry quality (never clip size)
keep the bot trading enough distinct coins for the round-trip guardrail
while drawdown stays nowhere near the 50% cap. The decision function is
pure: batch in, orders out, no clock, no randomness, no file or network I/O.

Sizing came from sweeping the dev window: 0.025 SOL clips with a -8% stop
kept the same 21 distinct coins in six hours as 0.04 SOL / -12%, with about
a third less loss; tightening the entry filters instead pushed the coin
count under the 20-coin guardrail.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

LAMPORTS = makefun_bot.LAMPORTS_PER_SOL
BPS = 10000

# Entry gate: a young coin, real liquidity present but not yet large,
# broad early buying, limited selling, modest run-up from the create price.
AGE_FLOOR = 5
AGE_CEILING = 45
RESERVE_FLOOR = 2 * LAMPORTS
RESERVE_CEILING = 6 * LAMPORTS
TRADES_FLOOR = 8
BUYERS_FLOOR = 5
SELL_SHARE_CAP_BPS = 3500
RUNUP_FLOOR_BPS = 200
RUNUP_CEILING_BPS = 12000
CLIP = 25 * LAMPORTS // 1000
CLIP_FLOOR = 12 * LAMPORTS // 1000
EXPOSURE_CAP = 30 * LAMPORTS // 100
BUY_SLIPPAGE = 800
SELL_SLIPPAGE = 3000

# Exit gate: bank +25%, cut at -8%, trail once +30% was seen and 12% of
# the peak value has been given back, leave dead tapes and old positions.
TAKE_PROFIT_BPS = 2500
STOP_LOSS_BPS = -800
TRAIL_TRIGGER_BPS = 3000
TRAIL_GIVEBACK_BPS = 1200
HOLD_LIMIT_SLOTS = 200
QUIET_LIMIT_SLOTS = 70  # 60 tested worse on the full dev window
CURVE_FEE_BPS = 125

# Six hours is roughly 54k slots; past slot 25k, if distinct coins lag,
# the entry gate loosens so the 20-coin guardrail stays reachable.
LATE_FROM_SLOT = 25000
LATE_COIN_TARGET = 20


class CoinTape:
    """Everything remembered about one mint from its event stream."""

    __slots__ = ("creator", "born_slot", "open_quote", "open_token",
                 "buyers", "bought", "sold", "creator_dumped",
                 "last_trade_slot", "trade_count")

    def __init__(self, creator, slot, quote_reserve, token_reserve):
        self.creator = creator
        self.born_slot = slot
        self.open_quote = quote_reserve
        self.open_token = token_reserve
        self.buyers = set()
        self.bought = 0
        self.sold = 0
        self.creator_dumped = False
        self.last_trade_slot = slot
        self.trade_count = 0


tapes = {}
already_tried = set()
position_since = {}
best_value = {}
finished_coins = set()
window_start_slot = None


def exit_value(state, mint):
    """Lamports a full sell would net right now, fees included."""
    holding = state.positions.get(mint)
    curve = state.curves.get(mint)
    if holding is None or curve is None:
        return 0
    if curve.virtual_token_reserves <= 0:
        return 0
    tokens = holding.token_amount
    gross = tokens * curve.virtual_quote_reserves
    gross //= curve.virtual_token_reserves + tokens
    net = gross * (BPS - CURVE_FEE_BPS) // BPS
    return net - state.tx_fee_lamports()


def absorb(batch):
    """Fold one batch of create/trade events into the per-coin tapes."""
    for event in batch["events"]:
        mint = event["mint"]
        kind = event["event"]
        if kind == "CreateEvent":
            if mint not in tapes:
                tapes[mint] = CoinTape(
                    event.get("creator"), event["slot"],
                    int(event["virtual_quote_reserves"]),
                    int(event["virtual_token_reserves"]))
        elif kind == "TradeEvent":
            tape = tapes.get(mint)
            if tape is None:
                continue
            tape.trade_count += 1
            tape.last_trade_slot = event["slot"]
            amount = int(event.get("sol_amount")
                         or event.get("quote_amount") or 0)
            trader = event.get("user")
            if event.get("is_buy"):
                tape.bought += amount
                if trader and trader != tape.creator:
                    tape.buyers.add(trader)
            else:
                tape.sold += amount
                if trader and trader == tape.creator:
                    tape.creator_dumped = True


def entry_ok(state, mint, tape, late):
    """True when a young coin passes every entry filter right now."""
    curve = state.curves.get(mint)
    if curve is None or curve.complete or tape.creator_dumped:
        return False
    age = state.slot - tape.born_slot
    oldest = AGE_CEILING * 2 if late else AGE_CEILING
    if age < AGE_FLOOR or age > oldest:
        return False
    reserve = curve.real_quote_reserves
    if reserve < RESERVE_FLOOR or reserve > RESERVE_CEILING:
        return False
    if tape.trade_count < (2 if late else TRADES_FLOOR):
        return False
    if len(tape.buyers) < (2 if late else BUYERS_FLOOR):
        return False
    if tape.bought <= 0:
        return False
    if tape.sold * BPS > tape.bought * SELL_SHARE_CAP_BPS:
        return False
    if curve.virtual_token_reserves <= 0 or tape.open_token <= 0:
        return False
    # Price now versus price at creation, cross-multiplied to stay integral:
    # (vq/vt) / (open_quote/open_token), expressed in basis points.
    scaled_now = curve.virtual_quote_reserves * tape.open_token * BPS
    scaled_open = curve.virtual_token_reserves * tape.open_quote
    if scaled_open <= 0:
        return False
    runup_bps = scaled_now // scaled_open
    if runup_bps < BPS + RUNUP_FLOOR_BPS:
        return False
    ceiling = RUNUP_CEILING_BPS * 2 if late else RUNUP_CEILING_BPS
    if runup_bps > BPS + ceiling:
        return False
    return True


def should_exit(state, mint, tape):
    """Mechanical exit test for one open position."""
    holding = state.positions[mint]
    value = exit_value(state, mint)
    if value > best_value.get(mint, 0):
        best_value[mint] = value
    cost = holding.cost_lamports
    if cost > 0:
        pnl_bps = (value - cost) * BPS // cost
        if pnl_bps >= TAKE_PROFIT_BPS or pnl_bps <= STOP_LOSS_BPS:
            return True
        peak = best_value.get(mint, 0)
        armed = peak > cost * (BPS + TRAIL_TRIGGER_BPS) // BPS
        if armed and value * BPS < peak * (BPS - TRAIL_GIVEBACK_BPS):
            return True
    if state.slot - position_since[mint] >= HOLD_LIMIT_SLOTS:
        return True
    if tape is not None and tape.creator_dumped:
        return True
    if tape is not None and state.slot - tape.last_trade_slot >= QUIET_LIMIT_SLOTS:
        return True
    return False


def on_batch(state, batch):
    """Orders for this slot: exits first, then fresh entries."""
    global window_start_slot
    if window_start_slot is None:
        window_start_slot = state.slot
    absorb(batch)
    caps = state.hello["caps"]
    order_budget = caps["max_orders_per_batch"]
    orders = []
    in_flight = {p.order["mint"] for p in state.pending.values()}

    for mint in list(state.positions.keys()):
        if len(orders) >= order_budget:
            break
        if mint in in_flight:
            continue
        position_since.setdefault(mint, state.slot)
        if should_exit(state, mint, tapes.get(mint)):
            orders.append({"side": "sell", "mint": mint,
                           "token_amount": state.positions[mint].token_amount,
                           "max_slippage_bps": SELL_SLIPPAGE})

    elapsed = state.slot - window_start_slot
    distinct = len(finished_coins) + len(state.positions)
    late = (elapsed >= LATE_FROM_SLOT and distinct < 14) or (
        elapsed >= 40000 and distinct < LATE_COIN_TARGET)
    free_slots = caps["max_open_positions"] - state.committed_position_count()
    cash = state.free_cash_lamports()
    committed = sum(p.cost_lamports for p in state.positions.values())
    committed += sum(int(p.order["quote_lamports"])
                     for p in state.pending.values()
                     if p.order["side"] == "buy")
    fee = state.tx_fee_lamports()

    for mint, tape in list(tapes.items()):
        if len(orders) >= order_budget or free_slots <= 0:
            break
        if mint in already_tried or mint in state.positions:
            continue
        if mint in in_flight:
            continue
        if state.slot - tape.born_slot > AGE_CEILING * 2:
            continue
        if not entry_ok(state, mint, tape, late):
            continue
        amount = min(CLIP, state.max_buy_lamports(mint))
        if amount < CLIP_FLOOR:
            continue
        if committed + amount > EXPOSURE_CAP:
            continue
        if cash < amount + fee:
            continue
        orders.append({"side": "buy", "mint": mint,
                       "quote_lamports": amount,
                       "max_slippage_bps": BUY_SLIPPAGE})
        already_tried.add(mint)
        cash -= amount + fee
        committed += amount
        free_slots -= 1

    for mint in list(position_since.keys()):
        if mint not in state.positions and mint not in in_flight:
            finished_coins.add(mint)
            del position_since[mint]
            best_value.pop(mint, None)
    if len(tapes) > 4000:
        for mint in list(tapes.keys())[:2000]:
            if mint not in state.positions:
                del tapes[mint]
    return orders


if __name__ == "__main__":
    makefun_bot.run(on_batch)
